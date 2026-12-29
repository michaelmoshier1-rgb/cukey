"""Spreads listed for the wrong team. ESPN sometimes has a college game's two teams swapped, nearly always on neutral
courts, until it corrects itself (often on game day): Utah State +8.5 / +9.5 all afternoon, then -9.5 just before tip
(Dec 21 2026). At the opener that looks like a huge edge, and the correction looks like a huge line move our way, so it
fakes both bets and CLV. Used by Bet Slip (NCAAB and NCAAW spreads); Bet Slip's +Early tab has the same rules."""
from .model import norm


def reversed_open(g):
    """True once we can see the opening spread was the other team's: the line flipped to the same size on the other side.
    The close is the corrected one. Real line moves don't do this."""
    o, c = norm("spread", (g.get("espn_open") or {}).get("spread")), norm("spread", (g.get("close") or {}).get("spread"))
    if o and c and None not in (o[0], c[0]) and o[0] * c[0] >= 0:
        return False                                             # closed on the side it opened: the opener was right
    S = [x for x in g.get("snaps") or [] if x[1] is not None]
    for a, b in zip(S, S[1:]):                                   # the moment it flipped: same number, other team
        if a[1] * b[1] < 0 and abs(a[1] + b[1]) <= 1:
            swapped = a[2] == b[3] and a[3] == b[2] and a[2] != a[3]             # small lines: only if the prices swapped as well
            if abs(a[1]) >= (2.5 if g.get("neutral") else 4) or (g.get("neutral") and swapped):
                return True
    if not o or not c or o[0] is None or c[0] is None or o[0] * c[0] >= 0:
        return False
    gap, off = abs(o[0] - c[0]), abs(o[0] + c[0])
    return off <= gap / 2.5 and gap >= (3 if g.get("neutral") else 7)


def untrusted(g, r, line):
    """Why we can't be sure which team a new spread belongs to (None = fine). line: the points home is getting."""
    if g.get("neutral"):
        return "neutral court: ESPN often lists these spreads for the wrong team"
    m = (r or {}).get("kp_margin")
    if m is None or line is None:
        return None
    m += r.get("hca") or 0.0
    if r.get("mkt"):
        m = (m + r["mkt"][0] + 3.0) / 2
    if m * -line < 0 and abs(m + line) >= 6:
        return "our ratings have the other team favored by a wide margin: the line may be listed for the wrong team"
    return None
