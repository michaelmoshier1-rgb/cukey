"""Barttorvik (T-Rank) NCAAB ratings: adjusted offense / defense (points per 100 possessions) and tempo.

  today:    barttorvik.com/<year>_team_results.csv
  past day: barttorvik.com/timemachine/team_results/YYYYMMDD_team_results.json.gz (ratings as of that morning)

Ratings are matched to ESPN team ids and cached in data/slip/torvik/<season>.json as {date: {team_id: [O, D, T]}},
so each day is only ever downloaded once."""
import csv
import gzip
import io
import json
import os
import time
import unicodedata
import urllib.request

from . import config as C

DIR = os.path.join(C.DATA, "slip", "torvik")
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}

ALIASES = {
    "Connecticut": "UConn", "Miami FL": "Miami", "Miami OH": "Miami (OH)", "N.C. State": "NC State",
    "Mississippi": "Ole Miss", "Louisiana Lafayette": "Louisiana", "Louisiana Monroe": "UL Monroe",
    "Texas A&M Corpus Chris": "Texas A&M-Corpus Christi", "Nebraska Omaha": "Omaha",
    "Illinois Chicago": "UIC", "Cal St. Northridge": "CSUN", "Cal St. Bakersfield": "Cal State Bakersfield",
    "Cal St. Fullerton": "Cal State Fullerton", "Arkansas Pine Bluff": "Arkansas-Pine Bluff",
    "Bethune Cookman": "Bethune-Cookman", "Gardner Webb": "Gardner-Webb", "LIU": "Long Island University",
    "USC Upstate": "South Carolina Upstate", "Tennessee Martin": "UT Martin", "Penn": "Pennsylvania",
    "UMKC": "Kansas City", "Sam Houston St.": "Sam Houston", "Southeastern Louisiana": "SE Louisiana",
    "St. Thomas": "St. Thomas-Minnesota", "FIU": "Florida International", "Grambling St.": "Grambling",
    "McNeese St.": "McNeese", "Nicholls St.": "Nicholls", "Detroit": "Detroit Mercy", "Seattle": "Seattle U",
    "Albany": "UAlbany", "Hawaii": "Hawai'i", "Queens": "Queens University", "Massachusetts": "UMass",
    "Saint Mary's": "Saint Mary's", "Mississippi Valley St.": "Mississippi Valley State", "SIU Edwardsville": "SIUE",
    "Texas A&M Commerce": "East Texas A&M", "Purdue Fort Wayne": "Purdue Fort Wayne", "IU Indy": "IU Indianapolis",
    "UT Rio Grande Valley": "UT Rio Grande Valley", "Southern Miss": "Southern Miss", "Loyola MD": "Loyola Maryland",
    "Loyola Chicago": "Loyola Chicago", "Cal Baptist": "California Baptist", "Charleston": "Charleston",
    "College of Charleston": "Charleston", "Kansas St.": "Kansas State", "UNC Greensboro": "UNC Greensboro",
}


def norm(name):
    """'Michigan St.' == 'Michigan State', 'Saint Mary's' == 'St. Mary's'."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    for a, b in (("&", " and "), ("-", " "), ("'", ""), (".", " "), ("(", " "), (")", " ")):
        s = s.replace(a, b)
    return " ".join("st" if w in ("state", "st", "saint") else w for w in s.split())


def team_index(games):
    """normalized school name -> ESPN team id, from the teams in Cukey's own NCAAB games with betting lines
    (Division I). ESPN's short names come first; 'name minus mascot' only fills names nothing else claims."""
    tiers = [{}, {}]
    dups = [set(), set()]
    for g in games:
        if not g.get("espn_open") and not g.get("close"):
            continue
        for s in ("home", "away"):
            t = g[s]
            nm = (t.get("name") or "").split()
            keys = [{norm(t.get("short")), norm(t.get("name"))},
                    {norm(" ".join(nm[:-k])) for k in (1, 2) if len(nm) > k}]
            for i in (0, 1):
                for k in keys[i]:
                    if not k:
                        continue
                    if k in tiers[i] and tiers[i][k] != t["id"]:
                        dups[i].add(k)
                    else:
                        tiers[i][k] = t["id"]
    idx = {k: v for k, v in tiers[1].items() if k not in dups[1]}
    idx.update({k: v for k, v in tiers[0].items() if k not in dups[0]})
    return idx


def match(idx, name):
    for n in (ALIASES.get(name, name), name):
        k = norm(n)
        if k in idx:
            return idx[k]
    return None


LAST_ERR = {}


def _get(url, tries=2):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.read()
        except Exception as e:
            LAST_ERR["e"] = f"{type(e).__name__}: {str(e)[:120]}"
            time.sleep(1.0)
    return None


def _rows_json(raw):
    """Time-machine rows have no header: team at [1], AdjOE at [4], AdjDE at [6], AdjT = last column in tempo range."""
    out = {}
    for row in json.loads(raw):
        try:
            name, o, d = row[1], float(row[4]), float(row[6])
        except (IndexError, TypeError, ValueError):
            continue
        t = None
        for v in reversed(row):
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if 55 <= fv <= 85:
                t = fv
                break
        if 70 <= o <= 140 and 70 <= d <= 140 and t:
            out[name] = (o, d, t)
    return out


def _rows_csv(text):
    rows = list(csv.reader(io.StringIO(text)))
    head = [h.strip().lower() for h in rows[0]]
    it, io_, id_, iat = head.index("team"), head.index("adjoe"), head.index("adjde"), head.index("adjt")
    out = {}
    for row in rows[1:]:
        try:
            out[row[it].strip()] = (float(row[io_]), float(row[id_]), float(row[iat]))
        except (IndexError, ValueError):
            continue
    return out


def day(d):
    """{torvik team name: (O, D, T)} as of the morning of date d (YYYY-MM-DD), or None."""
    ymd = d.replace("-", "")
    raw = _get(f"https://barttorvik.com/timemachine/team_results/{ymd}_team_results.json.gz")
    if raw:
        try:
            return _rows_json(gzip.decompress(raw)) or None
        except (OSError, ValueError):
            try:
                return _rows_json(raw) or None
            except ValueError:
                return None
    return None


def current(season_year):
    raw = _get(f"https://barttorvik.com/{season_year}_team_results.csv")
    if not raw:
        return None
    text = raw.decode("utf-8", "ignore")
    return _rows_csv(text) if "adjoe" in text[:800].lower() else None


def season_of(d):
    y, m = int(d[:4]), int(d[5:7])
    return y + 1 if m >= 8 else y           # Torvik's year: the 2026-27 season is 2027


def load_cache(season):
    try:
        with open(os.path.join(DIR, f"{season}.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save_cache(season, c):
    os.makedirs(DIR, exist_ok=True)
    with open(os.path.join(DIR, f"{season}.json"), "w") as f:
        json.dump(c, f, separators=(",", ":"))


def ensure(dates, games, log=print, max_new=10**6):
    """Download (once) and cache the snapshots for these dates. -> {date: {team_id: [O, D, T]}}"""
    idx = team_index(games)
    out, caches, new, unmatched, misses = {}, {}, 0, set(), 0
    for d in sorted(set(dates)):
        s = season_of(d)
        c = caches.setdefault(s, load_cache(s))
        if d not in c and new < max_new:
            rows = day(d)
            new += 1
            misses = 0 if rows else misses + 1
            if misses >= 8 and len(out) == 0:
                log(f"torvik: first {misses} days all failed ({LAST_ERR.get('e', 'no data')}): Barttorvik isn't answering, stopping")
                break
            if rows:
                snap = {}
                for name, v in rows.items():
                    tid = match(idx, name)
                    if tid:
                        snap[tid] = [round(v[0], 2), round(v[1], 2), round(v[2], 2)]
                    else:
                        unmatched.add(name)
                c[d] = snap
            else:
                c[d] = None                  # no file that day (kept so it isn't retried every run)
            time.sleep(0.25)
            if new % 25 == 0:
                log(f"torvik: {new} days downloaded")
                save_cache(s, c)
        if c.get(d):
            out[d] = c[d]
    for s, c in caches.items():
        save_cache(s, c)
    if unmatched:
        log(f"torvik: {len(unmatched)} names not matched to ESPN teams, e.g. {sorted(unmatched)[:15]}")
    return out


def lines(snap, h, a, neutral, hca):
    """Fair home margin and total from a snapshot (league averages from the snapshot itself)."""
    if not snap or h not in snap or a not in snap:
        return None
    lg = sum(v[0] for v in snap.values()) / len(snap)
    lgt = sum(v[2] for v in snap.values()) / len(snap)
    oh, dh, th = snap[h]
    oa, da, ta = snap[a]
    poss = th * ta / lgt
    ph = oh * da / lg * poss / 100
    pa = oa * dh / lg * poss / 100
    return dict(margin=ph - pa + (0 if neutral else hca), total=ph + pa, poss=poss)
