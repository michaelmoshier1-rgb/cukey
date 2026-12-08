"""Who matters and who's out.

Player value comes from our own stored box scores (no paid feeds):
  basketball  average minutes over the team's last 10 games, as a share of a starter's load (36 NBA / 32 college) -> 0..1
  football    the team's primary QB (most pass attempts in its last 3 games) = 1.0; other listed players by position
  hockey      the team's primary goalie (most recent starts) = 1.0; skaters by ice time
Injury reports (ESPN, every run) turn into an "impact" per team: sum of value x chance they sit
(Out/Suspended 1.0, Doubtful .75, Questionable .35, Day-to-day .3, Probable .05).
Every change is time-stamped on the game, so the model can learn how lines react to news breaking after the open."""
from concurrent.futures import ThreadPoolExecutor

from . import config as C, espn
from .util import parse_t

STATUS_W = [("out", 1.0), ("suspend", 1.0), ("injured reserve", 1.0), ("ir", 1.0), ("doubt", 0.75), ("question", 0.35),
            ("day-to-day", 0.3), ("day to day", 0.3), ("gtd", 0.35), ("probable", 0.05)]
FULL_MIN = {"nba": 36.0, "ncaab": 32.0, "ncaaw": 32.0}
FB_POS = {"QB": 0.0, "RB": 0.12, "WR": 0.15, "TE": 0.1, "OT": 0.08, "T": 0.08, "G": 0.06, "C": 0.08, "OL": 0.07,
          "DE": 0.08, "DT": 0.07, "LB": 0.07, "CB": 0.1, "S": 0.07, "EDGE": 0.09, "K": 0.03, "P": 0.01}


def status_w(s):
    s = (s or "").lower()
    for k, w in STATUS_W:
        if k in s:
            return w
    return 0.0


def team_values(games, sport):
    """{team_id: {"v": {aid: value}, "key": aid or None}} from each team's recent box scores (most recent first)."""
    hist = {}
    for g in sorted((g for g in games if g.get("box")), key=lambda g: g["start"], reverse=True):
        for side in ("home", "away"):
            tid = g[side]["id"]
            b = g["box"].get(tid)
            if b is not None:
                hist.setdefault(tid, []).append(b)
    out = {}
    for tid, bs in hist.items():
        v, key = {}, None
        if sport in ("nba", "ncaab", "ncaaw"):
            recent = bs[:10]
            tot = {}
            for b in recent:
                for aid, m in (b.get("players") or {}).items():
                    tot[aid] = tot.get(aid, 0) + (m or 0)
            v = {aid: round(min(1.0, t / len(recent) / FULL_MIN[sport]), 3) for aid, t in tot.items() if t > 0}
        elif sport in ("nfl", "ncaaf"):
            att = {}
            for b in bs[:3]:
                for aid, a in (b.get("players") or {}).items():
                    att[aid] = att.get(aid, 0) + (a or 0)
            key = max(att, key=att.get) if att else None
        elif sport == "nhl":
            starts = {}
            for b in bs[:10]:
                if b.get("goalie"):
                    starts[b["goalie"]] = starts.get(b["goalie"], 0) + 1
            key = max(starts, key=starts.get) if starts else None
            toi = {}
            for b in bs[:10]:
                for aid, m in (b.get("players") or {}).items():
                    toi[aid] = toi.get(aid, 0) + (m or 0)
            n = min(len(bs), 10)
            v = {aid: round(min(1.0, t / n / 22.0), 3) for aid, t in toi.items() if t > 0}
        out[tid] = {"v": v, "key": key}
    return out


def impact(sport, report, tv):
    """(impact, key_out, top names) for one team's injury report."""
    imp, key, names = 0.0, 0.0, []
    v, k = (tv or {}).get("v", {}), (tv or {}).get("key")
    for p in report or []:
        w = status_w(p["status"])
        if not w:
            continue
        if k and p["id"] == k:
            key = max(key, w)
            val = 1.0
        elif sport in ("nfl", "ncaaf"):
            val = FB_POS.get((p.get("pos") or "").upper(), 0.05)
        else:
            val = v.get(p["id"], 0.0)
        imp += val * w
        if val >= 0.15 or (k and p["id"] == k):
            names.append([p["name"], p.get("pos") or "", p["status"], round(val, 2)])
    names.sort(key=lambda x: -x[3])
    return round(imp, 3), round(key, 2), names[:5]


def realized(sport, g, tv):
    """For a finished game: who actually sat (regulars with no minutes / starting QB or goalie not used), per side."""
    out = {}
    for side in ("home", "away"):
        tid = g[side]["id"]
        b = (g.get("box") or {}).get(tid)
        t = tv.get(tid) or {}
        if not b:
            out[side] = None
            continue
        played = b.get("players") or {}
        if sport in ("nfl", "ncaaf"):
            out[side] = (0.0, 1.0 if t.get("key") and t["key"] not in played else 0.0)
        elif sport == "nhl":
            out[side] = (round(sum(val for aid, val in t.get("v", {}).items() if val >= 0.3 and not played.get(aid)), 3),
                         1.0 if t.get("key") and b.get("goalie") and b["goalie"] != t["key"] else 0.0)
        else:
            out[side] = (round(sum(val for aid, val in t.get("v", {}).items() if val >= 0.25 and not played.get(aid)), 3), 0.0)
    return out


def update(store, sport, games, now, max_summaries=60):
    """Every run: refresh injury reports (and football weather) for games in the next 36h; time-stamp any change."""
    if C.SPORTS[sport].get("tennis"):
        return 0                                    # no injury feed for tennis
    stamp = now.isoformat(timespec="minutes")
    soon = [g for g in games if g.get("state") == "pre" and 0 < (parse_t(g["start"]) - now).total_seconds() < 36 * 3600]
    if not soon:
        return 0
    league = espn.league_injuries(sport)
    need = []
    for g in soon:
        last = g.get("inj_checked")
        stale = not last or (now - parse_t(last)).total_seconds() >= 3600
        if stale and (league is None or sport in ("nfl", "ncaaf")) and (parse_t(g["start"]) - now).total_seconds() < 30 * 3600:
            need.append(g)
    need = need[:max_summaries]
    with ThreadPoolExecutor(8) as ex:
        sums = dict(zip([g["id"] for g in need], ex.map(lambda g: espn.summary(sport, g["id"]), need)))
    tv = team_values(games, sport)
    changed = 0
    for g in soon:
        sm = sums.get(g["id"])
        rep = dict(league or {})
        if sm:
            g["inj_checked"] = stamp
            for tid, lst in espn.injuries_from_summary(sm).items():
                rep.setdefault(tid, lst)
            w = espn.weather(sm)
            if w:
                g["weather"] = w
        if not rep and not sm:
            continue
        h = impact(sport, rep.get(g["home"]["id"]), tv.get(g["home"]["id"]))
        a = impact(sport, rep.get(g["away"]["id"]), tv.get(g["away"]["id"]))
        row = [stamp, h[0], a[0], h[1], a[1]]
        tl = g.setdefault("inj", [])
        if not tl or tl[-1][1:] != row[1:]:
            tl.append(row)
            changed += 1
        g["inj_list"] = {"home": h[2], "away": a[2]}
        store.put(sport, g)
    return changed


def inj_at(g, t_iso=None):
    """[h_imp, a_imp, h_key, a_key] as of a time (latest if None); zeros if nothing known then."""
    best = None
    for r in g.get("inj") or []:
        if t_iso is None or r[0] <= t_iso:
            best = r
    return best[1:] if best else [0.0, 0.0, 0.0, 0.0]


def inj_first(g):
    tl = g.get("inj") or []
    return tl[0][1:] if tl else None
