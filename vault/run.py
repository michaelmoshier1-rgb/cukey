"""One run (every 15 minutes): record lines -> lock closes -> grade -> ratings -> model (daily refit) -> signals -> page."""
import os, sys, traceback

from . import bets as B, config as C, export, fair as F, model, news, opens as OP, ratings as R, record, signals, site
from .store import Store
from .util import load, now_et, parse_t, save, ymd

STATE = os.path.join(C.DATA, "state.json")
MODELS = os.path.join(C.DATA, "model", "current.json")
HISTORY = os.path.join(C.DATA, "model", "history.json")
FAIR = os.path.join(C.DATA, "model", "fair.json")


def log(*a):
    print(*a, flush=True)


def main(argv=None):
    now = now_et()
    today = ymd(now)
    state = load(STATE, {})
    store, report = Store(), {}
    for sp in C.ORDER:
        try:
            report[sp] = record.update_sport(store, sp, now)
        except Exception as e:
            traceback.print_exc()
            report[sp] = {"error": str(e)[:200]}
        log(sp, report[sp])
    store.flush()

    if not state.get("asof_v1") or not state.get("retrain_after_backfill_v1") or not state.get("checkpoints_v3") or not state.get("poisson_v1"):   # one time: rebuild models on the full backfill
        state["asof_v1"] = state["retrain_after_backfill_v1"] = state["poisson_v1"] = state["ratings_fix_v1"] = state["robust_v1"] = state["small_sample_v1"] = state["ml_fix_v1"] = state["price_target_v1"] = state["agree_v2"] = state["checkpoints_v3"] = state["checkpoints_v2"] = now.isoformat(timespec="minutes")
        argv = list(argv or []) + ["--retrain"]
    if not state.get("signs_fixed_v1"):          # one time: repair spreads ESPN stored with a flipped sign, then retrain
        from .store import repair_signs
        log("spread signs repaired:", repair_signs(store, C.ORDER), "games")
        state["signs_fixed_v1"] = now.isoformat(timespec="minutes")
        argv = list(argv or []) + ["--retrain"]
    if not state.get("tennis_data_v1") or (now.weekday() == 0 and state.get("tennis_points_week") != today and now.hour >= C.RETRAIN_HOUR):
        # Sackmann's own repos went dark; point stats and rating warm-up now come from a public mirror of his files.
        # One time: Challenger / WTA 125 warm-up history + point stats for every tour, then retrain. After that,
        # Mondays: pick up any newly mirrored point stats.
        from . import kalshi as K
        for sp in sorted(C.TENNIS):
            try:
                log(sp, "point stats:", K.attach_points(store, sp))
                if not state.get("tennis_data_v1") and sp in K.NO_ESPN:
                    log(sp, "warm-up history:", K.build_history(store, sp))
            except Exception:
                traceback.print_exc()
        store.flush()
        if not state.get("tennis_data_v1"):
            argv = list(argv or []) + ["--retrain"]
        state["tennis_data_v1"] = state.get("tennis_data_v1") or now.isoformat(timespec="minutes")
        state["tennis_points_week"] = today
    allg = {sp: store.all(sp) for sp in C.ORDER}
    for sp in C.ORDER:                                   # injury reports / weather for the next 36h
        try:
            n = news.update(store, sp, allg[sp], now)
            if n:
                log(sp, f"injury news: {n} games changed")
        except Exception:
            traceback.print_exc()
    store.flush()
    ratings, tables = {}, {}
    for sp in C.ORDER:
        ratings[sp], tables[sp] = R.build(allg[sp], sp, with_table=True)

    models, history, fairs = load(MODELS, {}), load(HISTORY, []), load(FAIR, {})
    if "--retrain" in (argv or []) or not models or not fairs or (state.get("trained") != today and now.hour >= C.RETRAIN_HOUR):
        for sp in C.ORDER:
            try:
                fairs[sp] = F.train(allg[sp], sp, ratings[sp])
            except Exception as e:
                traceback.print_exc()
                fairs[sp] = {"error": str(e)[:200]}
            for mk, fmd in (fairs.get(sp) or {}).items():
                if isinstance(fmd, dict) and fmd.get("eval"):
                    history.append(dict(date=today, sport=sp, mkt="fair-" + mk, n_games=fmd["n"], weights=fmd.get("weights"),
                                        mae=fmd["eval"]["mae"], mae_close=fmd["eval"]["mae_close"], gap=fmd["eval"]["gap"]))
            try:
                models[sp] = model.train_sport(allg[sp], sp, ratings[sp], fairs.get(sp), F.asof(allg[sp], sp, ratings[sp]))
            except Exception as e:
                traceback.print_exc()
                models[sp] = {"error": str(e)[:200]}
            for mk, md in (models.get(sp) or {}).items():
                if not isinstance(md, dict) or "status" not in md:
                    continue
                ev = md.get("eval") or {}
                history.append(dict(date=today, sport=sp, mkt=mk, status=md["status"], n_games=md["n_games"], n_rows=md["n_rows"],
                                    weights=md.get("weights"), mae_model=ev.get("mae_model"), mae_naive=ev.get("mae_naive"),
                                    hit=ev.get("hit"), clv=ev.get("clv"), clv_n=ev.get("clv_n"), p=ev.get("p"), sweet=ev.get("sweet")))
        history = [h for i, h in enumerate(history) if not any(
            h2["date"] == h["date"] and h2["sport"] == h["sport"] and h2["mkt"] == h["mkt"] for h2 in history[i + 1:])]
        save(MODELS, models, compact=False)
        save(FAIR, fairs, compact=False)
        save(HISTORY, history)
        state["trained"] = today
        log("model refit:", {sp: {mk: md.get("status") for mk, md in (models.get(sp) or {}).items() if isinstance(md, dict)} for sp in C.ORDER})

    sig = signals.load_all()
    by_id = {(sp, g["id"]): g for sp in C.ORDER for g in allg[sp]}
    made = 0
    for sp in C.ORDER:
        made += signals.log_live(sig, allg[sp], sp, models.get(sp) or {}, ratings[sp], now, fairs.get(sp))
    signals.grade_all(sig, by_id)
    signals.save_all(sig)
    log(f"signals: {made} new, {len(sig)} total")

    oinfo = {sp: OP.learn(allg[sp], sp) for sp in C.ORDER}
    bets, checked = B.load_all()
    skips = B.load_skips()
    if not state.get("fresh_start_v1"):          # one time: the record starts clean, with live locks only from here on
        log("fresh start: cleared", len(bets), "bets and", len(skips), "skips (this season's games still train the models)")
        bets.clear()
        skips.clear()
        B.INTRA_RESET = now.strftime("%Y-%m-%d")
        state["fresh_start_v1"] = now.isoformat(timespec="minutes")
    # bets from markets that are on hold don't count: drop them from the record (their games still train the models)
    held = [k for k, b in bets.items() if b["sport"] in C.HOLD_SPORTS]
    if held:
        for k in held:
            bets.pop(k)
        log("removed bets from held sports:", held)
    if False and not state.get("realigned_v2"):   # retired: the record is live-only now           # one time (v2 also covers games already under way): first-run bets -> real lock times
        for sp in C.ORDER:
            r = B.realign(bets, checked, allg[sp], sp, models.get(sp) or {}, ratings[sp], now, fairs.get(sp), oinfo[sp])
            if any(r.values()):
                log(sp, "realigned:", r)
        B.INTRA_RESET = now.strftime("%Y-%m-%d")
        state["realigned_v2"] = now.isoformat(timespec="minutes")
    if not state.get("week_rebuilt_v2"):         # one time: this week's games (Mon Nov 30 on) whose lock times came before Cukey went live
        live_from = parse_t(state.get("fresh_start_v1") or now.isoformat(timespec="minutes"))
        for k in [k for k, b in bets.items() if b.get("rebuilt")]:     # replace any earlier rebuild (it used today's ratings)
            bets.pop(k)
            checked.pop(k, None)
        for sp in C.ORDER:
            try:
                made = B.rebuild_week(bets, checked, allg[sp], sp, models.get(sp) or {}, "2026-11-30", live_from, oinfo[sp])
                if made:
                    log(sp, "rebuilt this week's bets:", made)
            except Exception:
                traceback.print_exc()
        B.INTRA_RESET = now.strftime("%Y-%m-%d")
        state["week_rebuilt_v2"] = state["week_rebuilt_v1"] = state["today_rebuilt_v1"] = now.isoformat(timespec="minutes")
    if not state.get("openers_v1"):             # one time: openers only, applied back to Cukey's bets already locked
        gone = []                                # (NHL totals): bets locked after their line moved off the opener are removed
        for sp in C.ORDER:
            gid = {g["id"]: g for g in allg.get(sp) or []}
            for k, b in list(bets.items()):
                g = gid.get(b["gid"]) if b["sport"] == sp else None
                if g and B.off_opener(g, b["mkt"], b["side"], b.get("cur") or [b["line"], b["price"], b["price"]]):
                    bets.pop(k)
                    checked.pop(k, None)
                    gone.append(k)
        B.INTRA_RESET = now.strftime("%Y-%m-%d")
        state["openers_v1"] = dict(at=now.isoformat(timespec="minutes"), removed=gone)
    before_keys = set(bets)
    locked = sum(B.lock_due(bets, checked, allg[sp], sp, models.get(sp) or {}, ratings[sp], now, fairs.get(sp), oinfo[sp], skips) for sp in C.ORDER)
    dropped = B.dedupe(bets, models)
    if dropped:
        log("same-team spread/ML pairs: dropped", dropped)
    from . import notify
    new_ck = [b for k, b in bets.items() if k not in before_keys]   # no push for Cukey itself: Bet Slip sends the alerts
    try:                                        # Dec 24: push for every Cukey bet in a market that's allowed to bet (NHL totals)
        nb_ck = [b for b in new_ck if C.BET_ONLY is None or (b["sport"], b["mkt"]) in C.BET_ONLY] if C.CUKEY_ALERTS else []
        notify.bets_locked(nb_ck, name="Cukey", title=lambda n: f"NHL Total - {n} Play{'s' if n != 1 else ''}"
                           if all(b["sport"] == "nhl" and b["mkt"] == "total" for b in nb_ck) else f"Cukey - {n} Play{'s' if n != 1 else ''}")
    except Exception:
        traceback.print_exc()
    B.update(bets, by_id, now)
    B.update(skips, by_id, now)                 # skipped bets are graded too: were the skips right?
    B.save_skips(skips)
    clv_today = B.record_intraday(bets, now)
    B.save_all(bets, checked)
    log(f"bets: {locked} locked this run, {len(bets)} total")

    if state.get("exported") != today and now.hour >= C.EXPORT_HOUR:
        export.export(store, ratings)
        state["exported"] = today
        log("exports written")

    site.build(now, allg, ratings, {sp: m for sp, m in models.items()}, history, sig, report, bets, clv_today, fairs, tables, oinfo, skips)

    try:                                         # Bet Slip (NCAAB spreads & totals): its own model, bets and page data
        from . import slip
        nb = slip.run(store, now, allg.get("ncaab"), cukey=dict(bets=bets, models=models, history=history, oinfo=oinfo,
                                                                games={sp: allg.get(sp) or [] for sp, _ in slip.FROM_CUKEY}, tables=tables,
                                                                ratings=ratings, fairs=fairs))
        nb = list(nb) + [b for b in new_ck if (b["sport"], b["mkt"]) in slip.FROM_CUKEY and (b["sport"], b["mkt"]) in slip.LIVE]   # Cukey markets only if live (NHL totals: tracked, no alert)
        if C.BETSLIP_ALERTS:
            notify.bets_locked(nb, name="Bet Slip", page=slip.PAGE, title=lambda n: f"Locked - {n} Play{'s' if n != 1 else ''}")
        log("bet slip:", len(nb), "new bets")
    except Exception:
        traceback.print_exc()
    try:                                         # Bet Slip: women's college basketball (live since Dec 23, with alerts)
        from . import slip_w
        rw = slip_w.run(store, now)
        if C.BETSLIP_ALERTS:
            notify.bets_locked(rw.get("new") or [], name="Bet Slip", page=slip.PAGE, title=lambda n: f"Locked - {n} NCAAW Play{'s' if n != 1 else ''}")
        log("bet slip ncaaw:", {k: v for k, v in rw.items() if k != "new"})
    except Exception:
        traceback.print_exc()
    try:                                         # Bet Slip: ATP CLV model (live Dec 28; results only from bets it locks)
        from . import slip_atp
        ra = slip_atp.run(store, now)
        log("bet slip atp:", {k: v for k, v in ra.items() if k != "new"})
        rw2 = slip_atp.run(store, now, "wta")
        log("bet slip wta:", {k: v for k, v in rw2.items() if k != "new"})
    except Exception:
        traceback.print_exc()
    state["last_run"] = now.isoformat(timespec="minutes")
    save(STATE, state, compact=False)


if __name__ == "__main__":
    main(sys.argv[1:])
