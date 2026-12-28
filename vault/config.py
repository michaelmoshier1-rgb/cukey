"""Cukey settings."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
DOCS = os.path.join(ROOT, "docs")
EXPORTS = os.path.join(ROOT, "exports")

ESPN_SB = "https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard"
ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/{path}/summary?event={eid}"
BOOK_PREF = ["draft"]            # DraftKings via ESPN (ESPN's free odds feed)

# sport: ESPN path, extra query, how many days ahead lines can open, season start (for the one-time backfill),
# outcome SD (points/goals) used to turn line moves into win probability, and whether spreads are modeled.
SPORTS = {
    "nfl":   dict(label="NFL",   path="football/nfl",                       q={},                               ahead=8, season="2026-09-09", sd=13.5, sd_tot=13.5, spread=True,  k=0.10, hfa=1.5),
    "ncaaf": dict(label="NCAAF", path="football/college-football",          q={"groups": "80", "limit": "1000"}, ahead=8, season="2026-08-29", sd=15.5, sd_tot=16.0, spread=True,  k=0.10, hfa=2.5),
    "nba":   dict(label="NBA",   path="basketball/nba",                     q={"limit": "200"},                 ahead=7, season="2026-10-20", sd=12.0, sd_tot=18.0, spread=True,  k=0.06, hfa=2.4),
    "ncaab": dict(label="NCAAB", path="basketball/mens-college-basketball", q={"groups": "50", "limit": "1000"}, ahead=7, chunk=2, season="2026-11-02", sd=10.5, sd_tot=15.0, spread=True,  k=0.06, hfa=3.0),
    # women's college basketball: backfilled for a Bet Slip test only (not in ORDER: not recorded live, rated or bet yet)
    "ncaaw": dict(label="NCAAW", path="basketball/womens-college-basketball", q={"groups": "50", "limit": "1000"}, ahead=7, chunk=2, season="2026-11-03", sd=11.0, sd_tot=14.0, spread=True,  k=0.06, hfa=3.0),
    "nhl":   dict(label="NHL",   path="hockey/nhl",                         q={"limit": "200"},                 ahead=7, season="2026-10-06", sd=2.3,  sd_tot=2.2,  spread=False, k=0.05, hfa=0.2),
    # tennis: match winner only, priced from Kalshi (see kalshi.py), rated with surface Elo (see tennis.py)
    "atp":   dict(label="ATP",   path=None, q={}, ahead=3, season=None, sd=1.0, sd_tot=1.0, spread=False, tennis=True),
    "wta":   dict(label="WTA",   path=None, q={}, ahead=3, season=None, sd=1.0, sd_tot=1.0, spread=False, tennis=True),
    # ATP Challenger and WTA 125: same Kalshi match-winner markets one level down (no ESPN coverage, see kalshi.trim_starts)
    "atpc":  dict(label="Challenger", path=None, q={}, ahead=3, season=None, sd=1.0, sd_tot=1.0, spread=False, tennis=True, tour="atp"),
    "wtac":  dict(label="WTA 125",    path=None, q={}, ahead=3, season=None, sd=1.0, sd_tot=1.0, spread=False, tennis=True, tour="wta"),
    # Premier League: 3-way moneyline (home / draw / away; Cukey bets home or away, the draw is priced in) and totals
    "epl":   dict(label="EPL",   path="soccer/eng.1", q={"limit": "200"}, ahead=7, season="2026-08-15", sd=1.65, sd_tot=1.6, spread=False,
                  k=0.05, hfa=0.3, soccer=True),
}
ORDER = ["nfl", "ncaaf", "nba", "ncaab", "nhl", "epl", "atp", "wta", "atpc", "wtac"]
TENNIS = {s for s, v in SPORTS.items() if v.get("tennis")}

# last season, backfilled once so every model trains on a full year before it's tested on this one
PREV_SEASON = {"nfl": ("2025-09-01", "2026-02-15"), "ncaaf": ("2025-08-20", "2026-01-25"), "nba": ("2025-10-15", "2026-06-30"),
               "ncaab": ("2025-11-01", "2026-04-10"), "ncaaw": ("2025-11-01", "2026-04-10"), "nhl": ("2025-10-01", "2026-06-30"),
               "epl": ("2025-08-15", "2026-05-25")}
# sports that never bet (still recorded, rated and tested) until lifted here
# Only these (sport, market) pairs may lock bets; every other model keeps training and scoring but never bets.
# None = no restriction (each model's own status decides).
BET_ONLY = {("nhl", "total")}
CUKEY_ALERTS = False          # Dec 27: NHL Totals lock alerts now come from SplashMikey's combined +All alert
BETSLIP_ALERTS = False        # Dec 24: Bet Slip ntfy alerts off (bets still lock and show on the page); NHL totals alerts stay on
HOLD_SPORTS = {"ncaaf": "Its backtest edge came entirely from a few games with huge open-to-close moves, which looks like ESPN "
                         "lookahead openers. Held until openers Cukey watches itself prove an edge.",
               "nfl": "ESPN's NFL openers are early lookahead lines, not the Sunday-night opener you could actually bet. "
                      "Held until Cukey's own recorded NFL lines prove an edge.",
               "atp": "Kalshi's scheduled tennis times are estimates; matches often start earlier, so some 'closing' prices "
                      "were in-play. Held until it's re-tested against real start times and proves an edge.",
               "wta": "Kalshi's scheduled tennis times are estimates; matches often start earlier, so some 'closing' prices "
                      "were in-play. Held until it's re-tested against real start times and proves an edge."}
# sports whose ESPN 'opening' line can't be trusted: the model learns openers only from lines Cukey watched open itself
NO_ESPN_OPEN = {"nfl", "ncaaf"}   # openers learned only from lines Cukey watched go up (ESPN's may be lookahead lines)
# two more seasons for every sport (ESPN scores + box scores; lines from ESPN's every-book odds feed when the game
# summary has no DraftKings line; NCAAF gaps after that from CollegeFootballData.com if a key is set)
OLDER_SEASONS = {"nfl": [("2023-09-01", "2024-02-15"), ("2024-09-01", "2025-02-15")],
                 "ncaaf": [("2023-08-26", "2024-01-15"), ("2024-08-24", "2025-01-25")],
                 "nba": [("2023-10-20", "2024-06-25"), ("2024-10-20", "2025-06-25")],
                 "ncaab": [("2023-11-01", "2024-04-10"), ("2024-11-01", "2025-04-10")],
                 "ncaaw": [("2023-11-01", "2024-04-10"), ("2024-11-01", "2025-04-10")],
                 "nhl": [("2023-10-05", "2024-06-30"), ("2024-10-01", "2025-06-30")],
                 "epl": [("2023-08-10", "2024-05-20"), ("2024-08-15", "2025-05-26")]}
CFBD_YEARS = [2023, 2024, 2025, 2026]
# walk-forward test window (days with games): long enough to cover ~2+ seasons, so an edge has to hold up across years
EVAL_DAYS_SPORT = {"nfl": 120, "ncaaf": 130, "nba": 330, "ncaab": 280, "nhl": 330, "epl": 200, "atp": 300, "wta": 300, "atpc": 300, "wtac": 300}
# share of each team's rating kept over the offseason (the rest regresses to average): rosters turn over
CARRYOVER = {"nfl": 0.67, "ncaaf": 0.5, "nba": 0.75, "ncaab": 0.5, "ncaaw": 0.5, "nhl": 0.65, "epl": 0.75}

# ---- model ----
POST_OPEN = [1, 2, 3, 4, 6]   # hours after a market's lines open: candidate lock times between the open and the next day
CHECKPOINTS = ["open"] + [f"o{h}" for h in POST_OPEN] + [72, 48, 36, 24, 18, 12, 9, 6, 3, 2, 1]
# when the model looks at a line: at open, N hours after lines open (oN, only games Cukey watched open), then N hours before tip
SWEET_MIN_CALLS = 30          # test calls a lock time needs before it can be picked
SMALL_SAMPLE_MIN = 75         # test bets a model needs to go active early (else 100) ...
SMALL_SAMPLE_CONF = 0.95      # ... and only with 95%+ confidence its edge is real; it goes active as Medium
MIN_TRAIN_GAMES = 150         # per sport/market before the model makes calls
RIDGE = 8.0                   # shrinkage: higher = more cautious weights
SIGNAL_MIN = {"spread": 0.5, "total": 0.5, "ml": 1.5}   # predicted move needed to act (points; moneyline in win-% points)
SIGNAL_MIN_NHL_TOTAL = 0.1
SIGNAL_MIN_NHL_TOTAL_PRICE = 0.05   # NHL totals measured with price folded in move in smaller, steadier steps
SIGNAL_MIN_EXP_CLV = 0.005   # and an expected CLV (after vig) of at least +0.5%
# "too good to be true" guard, kept loose on purpose: volume and edge are the point, so it only catches outliers
# (a market far off our number sometimes knows something we don't: late scratch, weather, bad data)
HARD_MAX_EXP_CLV = 0.15       # always skip above this: almost always bad data
DEFAULT_MAX_EXP_CLV = 0.10    # until a market's own cap is measured
DEFAULT_GAP_SD = 0.5          # until measured: skip if our fair line is more than half a game's scoring SD off the market
DEFAULT_GAP_ML = 20.0         # moneylines: win-% points
CAP_MIN_CALLS = 150           # test calls needed before a market's cap is measured from its own results
CAP_MAX_CUT = 0.10            # a measured cap never cuts more than the top 10% of gaps
STEAM_WINDOW_MIN = 30         # hold a bet if the line jumped this recently with no injury news we can see
STEAM_MOVE = {"spread": 2.5, "total": 3.0, "ml": 6.0}   # points (moneyline: win-% points)
STEAM_MOVE_NHL_TOTAL = 0.5
EVAL_DAYS = 45
DEFAULT_LOCK_CP = 6           # until a sport's sweet spot is measured, bets lock 6 hours before tip

# ---- when bets lock: any 15-minute scan where the edge clears the bar (no fixed lock times) ----
EDGE_MIN_EXP_CLV = 0.0025     # expected CLV after vig needed to lock a Cukey market (NHL totals, Challenger, WTA 125).
                              # NHL totals walk-forward, scanning all day: 0.25%+ = 418 bets at +1.26% CLV (0.5%+: 312 at +1.56%; 1%+: 181 at +1.69%)
NO_LOCK_HOURS = (0, 8)        # ET: nothing locks from midnight to 8am; any other time is fine
TENNIS_CUTOFF_H = 2.0         # tennis: no locks inside 2h of Kalshi's scheduled start (real starts often run early)
# Bet Slip markets bet live now, whatever their backtest says; their stats come only from the bets they lock
ALWAYS_LIVE = {("nhl", "total")}   # Challenger and WTA 125 no longer forced live (Dec 8: no edge)
MIN_ODDS_CLV = 0.0            # min odds shown on each play = the worst price that still keeps expected CLV >= 0

# ---- tennis guards ----
TENNIS_MIN_PROB = 0.20        # never bet a tennis side the market gives under 20% (+400 or longer): on Kalshi those lost
                              # 21-31% at open and 5-27% at close across every tour backtested
LATE_LOCK_SPORTS = {}         # (retired: bets lock whenever the edge is there, so no sport waits for a late lock time)
EARLY_LOCK_MIN_CALLS = 300
# Strict activation (Challenger / WTA 125): 300+ walk-forward calls and CLV > 0 at 95% confidence after the
# big-move robustness check.
STRICT_SPORTS = {"atpc", "wtac"}
STRICT_MIN_CALLS = 300
UNIT = 1.0
OPEN_PRICE_TOL = 0.02         # a bet locks only on the opening line: same number, and our side's price no more than
                              # this much worse in win probability (about 10 cents near even) than it opened at
DAY_RESET_HOUR = 4            # before 4am ET the page still shows yesterday's betting day                # walk-forward test window (days)
RETRAIN_HOUR = 5              # retrain once a day, first run after 5am ET
EXPORT_HOUR = 5
FINAL_AFTER_H = 2.0           # grade at least 2h after tip
