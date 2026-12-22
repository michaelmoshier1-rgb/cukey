"""Does a player's drought (games since last hit, vs his own usual gap) predict tonight's prop? One-off test.
NHL boxscores (api-web.nhle.com), regular seasons 2023-24 to now. Markets: goal (1+), point (1+), shots 2+ (o1.5), shots 3+ (o2.5).
Output: tables to stdout and the job summary."""
import json, os, urllib.request, urllib.error, concurrent.futures as cf
from collections import defaultdict
from datetime import date

API = "https://api-web.nhle.com/v1/gamecenter/{}/boxscore"


def get(gid):
    for _ in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(API.format(gid), headers={"User-Agent": "Mozilla/5.0"}), timeout=20) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
        except Exception:
            pass
    return None


def toi(s):
    try:
        m, x = s.split(":"); return int(m) + int(x) / 60
    except Exception:
        return None


def games():
    ids = [f"{y}02{n:04d}" for y in (2023, 2024, 2025, 2026) for n in range(1, 1313)]
    rows = []
    with cf.ThreadPoolExecutor(8) as ex:
        for b in ex.map(get, ids):
            if not b or b.get("gameState") not in ("OFF", "FINAL"):
                continue
            season, d = str(b.get("season")), b.get("gameDate")
            pg = b.get("playerByGameStats") or {}
            for side in ("awayTeam", "homeTeam"):
                for grp in ("forwards", "defense"):
                    for p in (pg.get(side) or {}).get(grp) or []:
                        sog = p.get("sog", p.get("shots"))
                        if sog is None:
                            continue
                        rows.append((p["playerId"], d, season, int(p.get("goals") or 0), int(p.get("points") or 0), int(sog), toi(p.get("toi", "")), grp))
    return rows


MK = {"Goal 1+": lambda r: r[3] >= 1, "Point 1+": lambda r: r[4] >= 1, "Shots 2+": lambda r: r[5] >= 2, "Shots 3+": lambda r: r[5] >= 3}
BUCKETS = [(-1, 0, "hit last game"), (0, 0.5, "drought < 0.5x usual gap"), (0.5, 1, "0.5-1x"), (1, 1.5, "1-1.5x"),
           (1.5, 2, "1.5-2x"), (2, 3, "2-3x"), (3, 99, "3x+ (very overdue)")]


def analyse(rows):
    byp = defaultdict(list)
    for r in rows:
        byp[r[0]].append(r)
    out = {}
    for mk, hit in MK.items():
        agg = {b[2]: dict(n=0, h=0, pp=0.0, ps=0.0, t=0.0, tn=0) for b in BUCKETS}
        lng = dict(n=0, h=0, pp=0.0, ps=0.0)
        for pid, g in byp.items():
            g.sort(key=lambda r: r[1])
            ss = defaultdict(lambda: [0, 0])
            st = defaultdict(lambda: [0.0, 0])
            for r in g:
                ss[r[2]][0] += hit(r); ss[r[2]][1] += 1
                if r[6] is not None:
                    st[r[2]][0] += r[6]; st[r[2]][1] += 1
            hs = n = 0; k = 0; longest = 0; recent = []
            for r in g:
                h = hit(r)
                if n >= 20 and hs > 0:
                    p = hs / n                                # what a bettor sees: his hit rate in all prior games
                    S = ss[r[2]]
                    if S[1] - 1 >= 15:
                        ps = (S[0] - h) / (S[1] - 1)          # same-season rate without this game (no estimation bias)
                        x = k * p                             # drought / usual gap (usual gap = 1/p)
                        lab = next(b[2] for b in BUCKETS if (x == 0 and b[0] == -1) or (x > 0 and b[0] >= 0 and b[0] < x <= b[1]))
                        a = agg[lab]; a["n"] += 1; a["h"] += h; a["pp"] += p; a["ps"] += ps
                        if r[6] is not None and st[r[2]][1] and len(recent) >= 3:
                            a["t"] += sum(recent[-5:]) / len(recent[-5:]) - st[r[2]][0] / st[r[2]][1]; a["tn"] += 1
                        if longest >= 3 and k >= longest:
                            lng["n"] += 1; lng["h"] += h; lng["pp"] += p; lng["ps"] += ps
                n += 1; hs += h
                if h:
                    k = 0
                else:
                    k += 1; longest = max(longest, k)
                if r[6] is not None:
                    recent.append(r[6])
        out[mk] = (agg, lng)
    return out


def shuffled(rows, seed=7):
    """Same games, but each player's games in a season in random order: what the table looks like if droughts mean nothing."""
    import random
    rnd = random.Random(seed); grp = defaultdict(list)
    for r in rows:
        grp[(r[0], r[2])].append(r)
    out = []
    for g in grp.values():
        ds = sorted(r[1] for r in g); g = g[:]; rnd.shuffle(g)
        out += [(r[0], d) + r[2:] for r, d in zip(g, ds)]
    return out


def table(out, nrows, null=None):
    L = [f"# Drought test: {nrows:,} player-games, NHL regular seasons 2023-24 to {date.today()}", "",
         "Baseline A = player's hit rate in all prior games (what a bettor sees). Baseline B = same-season rate excluding this game.",
         "Δ if random = the same numbers with each player's games shuffled (droughts carry no information). Real effect = Δ vs A minus Δ if random.",
         "If 'overdue' works, Real effect should turn positive as the drought grows. TOI Δ = last-5-game ice time minus season average (min).", ""]
    for mk, (agg, lng) in out.items():
        L += [f"## {mk}", "", "| Drought vs usual gap | Games | Actual | Baseline A | Δ vs A | Δ if random | Real effect | Δ vs B | TOI Δ |", "|---|---|---|---|---|---|---|---|---|"]
        for b in BUCKETS:
            a = agg[b[2]]
            if not a["n"]:
                continue
            act, pa, pb = a["h"] / a["n"], a["pp"] / a["n"], a["ps"] / a["n"]
            td = f"{a['t'] / a['tn']:+.2f}" if a["tn"] else "–"
            z = (null or {}).get(mk, (None,))[0]
            nz = z[b[2]] if z else None
            nd = (nz["h"] - nz["pp"]) / nz["n"] if nz and nz["n"] else None
            ndt = f"{nd:+.1%}" if nd is not None else "–"
            re_ = f"**{act - pa - nd:+.1%}**" if nd is not None else "–"
            L.append(f"| {b[2]} | {a['n']:,} | {act:.1%} | {pa:.1%} | {act - pa:+.1%} | {ndt} | {re_} | {act - pb:+.1%} | {td} |")
        if lng["n"]:
            act = lng["h"] / lng["n"]
            zl = (null or {}).get(mk, (None, None))[1]
            nd = (zl["h"] - zl["pp"]) / zl["n"] if zl and zl["n"] else None
            pa = lng['pp'] / lng['n']
            L.append(f"| at/past his longest drought | {lng['n']:,} | {act:.1%} | {pa:.1%} | {act - pa:+.1%} | {'–' if nd is None else f'{nd:+.1%}'} | {'–' if nd is None else f'**{act - pa - nd:+.1%}**'} | {act - lng['ps'] / lng['n']:+.1%} | – |")
        L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    rows = games()
    print(len(rows), "player-games")
    t = table(analyse(rows), len(rows), analyse(shuffled(rows)))
    print(t)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        open(os.environ["GITHUB_STEP_SUMMARY"], "a").write(t)
