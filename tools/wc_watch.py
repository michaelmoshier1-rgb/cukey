"""Winners Circle watcher: phone push (ntfy) when NHLGambling.com posts new top picks.
Runs every 15 min from .github/workflows/wc.yml. Remembers what it already sent in data/wc_seen.json.
Uses a real browser because the site shows a "verifying your request" page first."""
import json, os, re, sys, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

URL = "https://nhlgambling.com/winners_circle.php"
SEEN = Path("data/wc_seen.json")
DRY = "--dry" in sys.argv

JS = r"""() => {
  const h = [...document.querySelectorAll('*')].find(e => e.children.length === 0 && e.textContent.trim() === "Today's Picks");
  if (!h) return null;
  let box = h.nextElementSibling;
  if (!box) return [];
  const isCard = e => /\bpick\b/i.test(e.innerText || '') && /\([+-]\d+\)/.test(e.innerText || '');
  const one = e => (e.innerText.match(/\([+-]\d+\)/g) || []).length === 1;
  const cards = [...box.querySelectorAll('*')].filter(e => isCard(e) && one(e) && !(e.parentElement && e.parentElement !== box && isCard(e.parentElement) && one(e.parentElement)));
  return cards.map(c => {
    const a = c.querySelector('a');
    return {text: c.innerText, alts: [...c.querySelectorAll('img')].map(i => i.alt || '').filter(Boolean),
            name: a ? (a.innerText.trim() || a.getAttribute('aria-label') || a.title || (a.querySelector('img') || {}).alt || '') : ''};
  });
}"""


def scrape():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch()
        pg = b.new_page(timezone_id="America/New_York", user_agent=(
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"))
        pg.goto(URL, timeout=60000)
        for _ in range(12):                              # wait out the verification page
            if "Winners Circle" in (pg.title() or "") and pg.locator("text=Today's Picks").count():
                break
            pg.wait_for_timeout(2500)
        pg.wait_for_timeout(1500)
        cards = pg.evaluate(JS)
        b.close()
    return cards


def parse(c):
    lines = [l.strip() for l in c["text"].split("\n") if l.strip() and l.strip() not in ("+", "@", "★")]
    kind = next((l for l in lines if re.search(r"(?i)\bpick\b", l)), "")
    pick = next((l for l in lines if re.match(r"(?i)^(over|under|moneyline)", l)), "")
    odds = next((m.group(1) for l in lines for m in [re.match(r"^\(([+-]\d+)\)$", l)] if m), "")
    when = next((l for l in lines if "|" in l and re.search(r"\d", l)), "")
    alts = c["alts"][-3:] if len(c["alts"]) >= 3 else c["alts"]
    away, home, book = (alts + ["", "", ""])[:3]
    name = (c["name"] or next((l for l in lines if not re.search(r"(?i)\bpick\b", l)), "")).strip()
    stat = next((l for l in lines if re.match(r"(?i)^(model chance|edge score|predicted score)", l)), "")
    i = lines.index(stat) if stat in lines else -1
    stat = f"{stat} {lines[i + 1]}" if 0 <= i < len(lines) - 1 else ""
    key = f"{kind}|{name}|{pick}|{when}".lower()
    pick = re.sub(r"[★📊\s]+$", "", pick).strip()
    msg = f"{kind.title()}: {name} {'' if pick.lower() == 'moneyline' else pick} {odds}".replace("  ", " ").strip()
    if book:
        msg += f" ({book})"
    if away and home:
        msg += f" · {away} @ {home}"
    if when:
        msg += f" · {when}"
    if stat:
        msg += f" · {stat}"
    return key, msg


def push(lines):
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    body = "\n".join(lines)
    if DRY or not topic:
        print("WOULD SEND:\n" + body)
        return True
    n = len(lines)
    req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=body.encode("utf-8"), method="POST",
                                 headers={"Title": f"Winners Circle: {n} new pick{'s' if n != 1 else ''}", "Tags": "ice_hockey",
                                          "Priority": "high", "Click": URL})
    try:
        urllib.request.urlopen(req, timeout=15)
        return True
    except Exception as e:
        print("notify failed:", e)
        return False


def main():
    cards = scrape()
    if cards is None:
        print("page not loaded (verification not passed?)")
        sys.exit(0)
    seen = json.loads(SEEN.read_text()) if SEEN.exists() else {}
    now = datetime.now(timezone.utc)
    new = []
    for c in cards:
        if not c["text"].strip() or "No Winners Circle picks" in c["text"]:
            continue
        key, msg = parse(c)
        print("pick:", msg)
        if key not in seen:
            new.append((key, msg))
    if new and push([m for _, m in new]):
        for k, _ in new:
            seen[k] = now.isoformat(timespec="minutes")
    cut = (now - timedelta(days=7)).isoformat()
    seen = {k: v for k, v in seen.items() if v >= cut}
    if not DRY:
        SEEN.parent.mkdir(exist_ok=True)
        SEEN.write_text(json.dumps(seen, indent=1))
    print(f"{len(cards)} cards, {len(new)} new")


if __name__ == "__main__":
    main()
