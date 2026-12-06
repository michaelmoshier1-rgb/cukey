"""Tennis player ratings: surface Elo, walked forward match by match so no match sees its own result.

Each player has an overall Elo and one per surface (hard / clay / grass). A match's win probability blends the
two (the surface rating counts more as a player's surface record grows). K shrinks as a player plays more
(FiveThirtyEight-style), so new players move fast and established ones steadily. Surface comes from the date:
clay April to early June, grass June to mid-July, hard the rest of the year (the main tour calendar).
pre[match] = {p: first-listed player's win %, games: fewer matches of the two, elo_line, surface}."""
import math

from .util import parse_t


def surface(start):
    t = parse_t(start)
    md = t.month * 100 + t.day
    if 401 <= md <= 607:
        return "clay"
    if 608 <= md <= 715:
        return "grass"
    return "hard"


def _k(n):
    return 250.0 / (n + 5) ** 0.4


def _p(ra, rb):
    return 1 / (1 + 10 ** ((rb - ra) / 400))


def build(games, sport, with_table=False, known_before=None):
    E, ES, N, NS, names = {}, {}, {}, {}, {}
    pre = {}
    for g in sorted(games, key=lambda g: g["start"]):
        a, b = g["home"]["id"], g["away"]["id"]
        names[a], names[b] = g["home"], g["away"]
        sf = surface(g["start"])
        ea, eb = E.get(a, 1500.0), E.get(b, 1500.0)
        sa, sb = ES.get((a, sf), ea), ES.get((b, sf), eb)
        wa = min(NS.get((a, sf), 0), 20) / 40       # up to half weight on the surface rating
        wb = min(NS.get((b, sf), 0), 20) / 40
        ra, rb = (1 - wa) * ea + wa * sa, (1 - wb) * eb + wb * sb
        p = _p(ra, rb)
        pre[g["id"]] = dict(p=round(p, 4), games=min(N.get(a, 0), N.get(b, 0)), surface=sf,
                            elo_line=round(-(ra - rb) / 25, 2))
        r = g.get("result") or {}
        if r.get("hs") is None:
            continue
        if known_before is not None and (parse_t(g["start"]) - known_before).total_seconds() > -4 * 3600:
            continue                                # result not known yet at that moment
        out = 1.0 if r["hs"] > r["as"] else 0.0
        da, db = _k(N.get(a, 0)) * (out - _p(ea, eb)), _k(N.get(b, 0)) * ((1 - out) - _p(eb, ea))
        E[a], E[b] = ea + da, eb + db
        dsa = _k(NS.get((a, sf), 0)) * (out - _p(sa, sb))
        dsb = _k(NS.get((b, sf), 0)) * ((1 - out) - _p(sb, sa))
        ES[(a, sf)], ES[(b, sf)] = sa + dsa, sb + dsb
        for pl in (a, b):
            N[pl] = N.get(pl, 0) + 1
            NS[(pl, sf)] = NS.get((pl, sf), 0) + 1
    if not with_table:
        return pre
    table = []
    for pid, n in N.items():
        t = names.get(pid) or {}
        table.append(dict(id=pid, abbr=t.get("abbr"), name=t.get("name") or t.get("short"), logo=None, games=n,
                          elo=round(E.get(pid, 1500.0)), hard=round(ES.get((pid, "hard"), E.get(pid, 1500.0))),
                          clay=round(ES.get((pid, "clay"), E.get(pid, 1500.0))), grass=round(ES.get((pid, "grass"), E.get(pid, 1500.0)))))
    table.sort(key=lambda r: -r["elo"])
    return pre, table
