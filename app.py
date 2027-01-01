import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, jsonify, render_template, request

import db
import data_fetcher as df_mod
import indicators as ind
import longlong
import cloud_sync

APP_VERSION = "16.6"


def _get_resource_dir():
    if getattr(sys, "frozen", False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


RES_DIR = _get_resource_dir()
app = Flask(
    __name__,
    template_folder=os.path.join(RES_DIR, "templates"),
    static_folder=os.path.join(RES_DIR, "static"),
)

DESKTOP_HOOKS = {
    "is_desktop": False,
    "mode": "vercel" if db.IS_SERVERLESS else "browser",
    "show_window": None,
    "shutdown_app": None,
}

SCAN_STATE = {
    "last_scan": None,
    "results": [],
    "sector_board": [],
    "market_breadth": {
        "regime": "스캔 대기",
        "active_count": 0,
        "signals": [],
        "stats": {},
        "market_investor": {},
    },
    "price_map": {},
    "ohlcv_map": {},
    "kospi_df": None,
    "last_auto_run_date": "",
}
SCAN_LOCK = threading.Lock()
_SCAN_RUN_LOCK = threading.Lock()
_SCHEDULER_STARTED = False
_INITIALIZED = False


def _hydrate_scan_from_cloud(snap):
    if not snap or not snap.get("results"):
        return
    with SCAN_LOCK:
        cur_last = SCAN_STATE.get("last_scan") or ""
        new_last = snap.get("last_scan") or ""
        if (not SCAN_STATE["results"]) or (new_last and new_last >= cur_last):
            SCAN_STATE["last_scan"] = new_last
            SCAN_STATE["results"] = snap.get("results") or []
            SCAN_STATE["market_breadth"] = snap.get("market_breadth") or SCAN_STATE["market_breadth"]
            SCAN_STATE["sector_board"] = snap.get("sector_board") or []
            if isinstance(snap.get("price_map"), dict):
                SCAN_STATE["price_map"].update(snap["price_map"])


def initialize():
    global _INITIALIZED
    if _INITIALIZED:
        return
    _INITIALIZED = True
    db.init_db(default_universe=df_mod.DEFAULT_KR_UNIVERSE)
    if db.get_setting("auto_close_run") is None:
        db.set_setting("auto_close_run", "0")
    if cloud_sync.is_configured():
        _, snap = cloud_sync.pull_state(force=db.IS_SERVERLESS, include_scan=True)
        _hydrate_scan_from_cloud(snap)
    if not db.IS_SERVERLESS:
        start_auto_scheduler()


def start_auto_scheduler():
    global _SCHEDULER_STARTED
    if _SCHEDULER_STARTED or db.IS_SERVERLESS:
        return
    _SCHEDULER_STARTED = True

    def _loop():
        while True:
            try:
                time.sleep(30)
                if db.get_setting("auto_close_run", "0") != "1":
                    continue
                now = db.now_kst()
                if now.weekday() < 5 and (now.hour == 15 and 25 <= now.minute <= 40):
                    today = now.strftime("%Y-%m-%d")
                    last_done = db.get_setting("last_auto_run_date", "")
                    if last_done != today:
                        print(f"[자동 실행] {today} 장마감 스캔 & 롱롱이 판단 시작...")
                        st, _ = perform_full_scan()
                        res = longlong.run_longlong_decision(
                            st["results"], st["market_breadth"], st["price_map"], ohlcv_map=st["ohlcv_map"]
                        )
                        db.set_setting("last_auto_run_date", today)
                        db.touch_mutation_timestamp()
                        cloud_sync.push_state(scan_snapshot=st)
                        print(f"[자동 실행 완료] {res.get('message')}")
            except Exception as e:
                print(f"[자동 실행 오류] {e}")

    t = threading.Thread(target=_loop, daemon=True)
    t.start()


def perform_full_scan():
    with _SCAN_RUN_LOCK:
        return _perform_full_scan_impl()


def _perform_full_scan_impl():
    t_start = time.time()
    universe = db.get_universe(active_only=True)
    codes = [u["code"] for u in universe]
    u_map = {u["code"]: u for u in universe}

    today_s = db.today_str()
    val_map = {}
    need_val_codes = []
    for c in codes:
        u = u_map.get(c) or {}
        if u.get("val_date") == today_s and (float(u.get("per") or 0) != 0 or float(u.get("pbr") or 0) > 0):
            val_map[c] = {
                "available": True,
                "per": float(u.get("per") or 0.0),
                "pbr": float(u.get("pbr") or 0.0),
                "sector_per": float(u.get("sector_per") or 0.0),
                "div_yield": 0.0,
                "is_deficit": bool(float(u.get("per") or 0.0) <= 0),
            }
        else:
            need_val_codes.append(c)

    ohlcv_map = {}
    flow_map = {}
    fetched_vals = {}
    kospi_df, kosdaq_df, vix_df, market_investor = None, None, None, {}

    with ThreadPoolExecutor(max_workers=24) as ex:
        f_kospi = ex.submit(df_mod.fetch_naver_fchart, "KOSPI", 260, "day", True, False)
        f_kosdaq = ex.submit(df_mod.fetch_naver_fchart, "KOSDAQ", 260, "day", True, False)
        f_vix = ex.submit(df_mod.fetch_vix_ohlcv)
        f_mkt_inv = ex.submit(df_mod.fetch_market_investor_summary)

        ohlcv_futs = {ex.submit(df_mod.fetch_naver_fchart, c, 1400, "day", True, True): c for c in codes}
        flow_futs = {ex.submit(df_mod.fetch_stock_investor_flow, c, True): c for c in codes}
        val_futs = {ex.submit(df_mod.fetch_stock_valuation, c, True): c for c in need_val_codes}

        for fut, c in ohlcv_futs.items():
            try:
                df_c = fut.result()
                if df_c is not None and not df_c.empty:
                    ohlcv_map[c] = df_c
            except Exception:
                pass
        for fut, c in flow_futs.items():
            try:
                fl = fut.result()
                if fl:
                    flow_map[c] = fl
            except Exception:
                pass
        for fut, c in val_futs.items():
            try:
                vr = fut.result()
                if vr and vr.get("available"):
                    fetched_vals[c] = vr
            except Exception:
                pass

        for fn_res, name in [(f_kospi, "kp"), (f_kosdaq, "kd"), (f_vix, "vx"), (f_mkt_inv, "mi")]:
            try:
                v = fn_res.result()
                if name == "kp": kospi_df = v
                elif name == "kd": kosdaq_df = v
                elif name == "vx": vix_df = v
                else: market_investor = v or {}
            except Exception:
                pass

    if fetched_vals:
        val_map.update(fetched_vals)
        db.update_universe_valuations(fetched_vals)

    t_fetch_done = time.time()

    pre_results = {}
    price_map = {}
    held_or_pend = set()
    for pl in ("user", "longlong"):
        st_tmp = db.get_account_state(pl)
        if st_tmp:
            held_or_pend |= {p["code"] for p in st_tmp["positions"]}
            held_or_pend |= {p["code"] for p in (st_tmp.get("pending_orders") or [])}

    for code, df in ohlcv_map.items():
        u = u_map.get(code)
        if not u:
            continue
        price_map[code] = float(df["close"].iloc[-1])
        analysis = ind.analyze_stock(
            code=code, name=u["name"], sector=u["sector"], revenue_eok=u["revenue_eok"],
            df=df, investor_flow=flow_map.get(code), kospi_df=kospi_df, df_240m=None, valuation=val_map.get(code),
        )
        if analysis:
            analysis["market"] = u["market"]
            pre_results[code] = analysis

    t_cpu_done = time.time()

    ranked_for_240 = sorted(
        [an for code, an in pre_results.items() if an["score"] >= 58 and code not in held_or_pend],
        key=lambda x: (x["score"], x.get("max_rarity_rank", 0)),
        reverse=True,
    )[:24]
    need_240_codes = list(held_or_pend & set(pre_results.keys())) + [x["code"] for x in ranked_for_240]
    need_240m = [(c, u_map[c]["market"]) for c in need_240_codes if c in u_map]
    ohlcv_240m_map = df_mod.fetch_multiple_240m_ohlcv(need_240m, max_workers=16)

    results = []
    for code, an in pre_results.items():
        df240 = ohlcv_240m_map.get(code)
        if df240 is not None and not df240.empty:
            u = u_map[code]
            refined = ind.analyze_stock(
                code=code, name=u["name"], sector=u["sector"], revenue_eok=u["revenue_eok"],
                df=ohlcv_map[code], investor_flow=flow_map.get(code), kospi_df=kospi_df, df_240m=df240, valuation=val_map.get(code),
            )
            if refined:
                refined["market"] = u["market"]
                an = refined
        results.append(an)

    results, sector_board = ind.apply_universe_cross_analysis(results)

    results.sort(
        key=lambda x: (
            x["score"],
            not x["is_blocked"],
            x.get("max_rarity_rank", 0),
            x["imminent_count"],
            x["avg_tv_eok"],
        ),
        reverse=True,
    )
    market_breadth = ind.analyze_market_breadth(
        ohlcv_map,
        kospi_df=kospi_df,
        kosdaq_df=kosdaq_df,
        vix_df=vix_df,
        market_investor=market_investor,
    )

    fill_events = db.check_and_fill_pending_orders(ohlcv_map, price_map=price_map)
    if any(e.get("status") in ("FILLED", "EXPIRED") for e in fill_events):
        db.touch_mutation_timestamp()

    for player in ("user", "longlong"):
        st = db.get_account_state(player, price_map=price_map)
        missing = [p["code"] for p in st["positions"] if p["code"] not in price_map]
        if missing:
            extra = df_mod.fetch_latest_prices(missing)
            price_map.update(extra)
        db.record_daily_snapshot(player, price_map=price_map)

    t_end = time.time()
    timing = {
        "fetch_sec": round(t_fetch_done - t_start, 2),
        "cpu_sec": round(t_cpu_done - t_fetch_done, 2),
        "m240_sec": round(t_end - t_cpu_done, 2),
        "m240_count": len(need_240m),
    }

    with SCAN_LOCK:
        SCAN_STATE["last_scan"] = db.now_kst().strftime("%Y-%m-%d %H:%M:%S")
        SCAN_STATE["results"] = results
        SCAN_STATE["sector_board"] = sector_board
        SCAN_STATE["market_breadth"] = market_breadth
        SCAN_STATE["price_map"] = price_map
        SCAN_STATE["ohlcv_map"] = ohlcv_map
        SCAN_STATE["kospi_df"] = kospi_df
        SCAN_STATE["timing"] = timing
        snap_copy = dict(SCAN_STATE)

    # Sync latest scan snapshot & state to Cloud Gist so iPhone sees it immediately!
    if cloud_sync.is_configured():
        cloud_sync.push_state(scan_snapshot=snap_copy)

    return SCAN_STATE, fill_events


def _get_pullback_map():
    with SCAN_LOCK:
        res = list(SCAN_STATE["results"])
    out = {}
    for r in res:
        lp = (r.get("pullback_plan") or {}).get("limit_price")
        if lp and lp > 0:
            out[r["code"]] = float(lp)
    return out


def get_current_prices_for_holdings():
    with SCAN_LOCK:
        pmap = dict(SCAN_STATE["price_map"])
    needed = set()
    for p in ("user", "longlong"):
        st = db.get_account_state(p, price_map=pmap)
        if st:
            for pos in st["positions"]:
                if pos["code"] not in pmap:
                    needed.add(pos["code"])
            for po in st.get("pending_orders") or []:
                if po["code"] not in pmap:
                    needed.add(po["code"])
    if needed:
        extra = df_mod.fetch_latest_prices(list(needed))
        pmap.update(extra)
        with SCAN_LOCK:
            SCAN_STATE["price_map"].update(extra)
    return pmap


@app.after_request
def _no_cache_headers(resp):
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    resp.headers["Pragma"] = "no-cache"
    return resp


@app.route("/")
def index():
    initialize()
    return render_template("index.html")


@app.route("/api/ping", methods=["GET"])
def api_ping():
    return jsonify({
        "ok": True,
        "version": APP_VERSION,
        "app_dir": os.path.abspath(RES_DIR),
        "desktop_mode": DESKTOP_HOOKS["mode"],
        "is_serverless": db.IS_SERVERLESS,
    })


@app.route("/api/window/show", methods=["POST"])
def api_window_show():
    fn = DESKTOP_HOOKS.get("show_window")
    if callable(fn):
        try:
            fn()
            return jsonify({"ok": True})
        except Exception as e:
            return jsonify({"ok": False, "error": str(e)})
    return jsonify({"ok": True})


@app.route("/api/app/shutdown", methods=["POST"])
def api_app_shutdown():
    if db.IS_SERVERLESS:
        return jsonify({"ok": False, "error": "클라우드 모바일 버전에서는 종료할 필요가 없습니다."})
    fn = DESKTOP_HOOKS.get("shutdown_app")

    def _delayed_exit():
        time.sleep(0.3)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass
        os._exit(0)

    threading.Thread(target=_delayed_exit, daemon=True).start()
    return jsonify({"ok": True, "message": "앱을 안전하게 종료합니다."})


@app.route("/api/state", methods=["GET"])
def api_state():
    initialize()
    if cloud_sync.is_configured():
        _, snap = cloud_sync.pull_state(force=False, include_scan=(not SCAN_STATE["results"] or db.IS_SERVERLESS))
        _hydrate_scan_from_cloud(snap)

    pmap = get_current_prices_for_holdings()
    user_state = db.get_account_state("user", price_map=pmap)
    ll_state = db.get_account_state("longlong", price_map=pmap, pullback_map=_get_pullback_map())
    universe = db.get_universe(active_only=True)
    apply_fees = db.get_setting("apply_fees", "1") == "1"
    auto_close_run = db.get_setting("auto_close_run", "0") == "1"

    with SCAN_LOCK:
        last_scan = SCAN_STATE["last_scan"]
        market_breadth = SCAN_STATE["market_breadth"]
        results = SCAN_STATE["results"]
        sector_board = SCAN_STATE["sector_board"]

    return jsonify({
        "ok": True,
        "version": APP_VERSION,
        "today": db.today_str(),
        "desktop_mode": DESKTOP_HOOKS["mode"],
        "is_desktop": DESKTOP_HOOKS["is_desktop"],
        "is_serverless": db.IS_SERVERLESS,
        "sync_status": cloud_sync.get_sync_status(),
        "user": user_state,
        "longlong": ll_state,
        "universe_count": len(universe),
        "universe": universe,
        "last_scan": last_scan,
        "market_breadth": market_breadth,
        "sector_board": sector_board,
        "scan_results": results,
        "apply_fees": apply_fees,
        "auto_close_run": auto_close_run,
        "signal_meta": ind.SIGNAL_META,
        "rules": {
            "seed_money": int(db.SEED_MONEY),
            "max_holdings": db.MAX_HOLDINGS,
            "max_daily_trades": db.MAX_DAILY_TRADES,
            "min_revenue_eok": int(db.MIN_REVENUE_EOK),
        },
    })


@app.route("/api/scan", methods=["POST"])
def api_scan():
    initialize()
    try:
        t0 = time.time()
        state, fill_events = perform_full_scan()
        elapsed = round(time.time() - t0, 2)
        pmap = state["price_map"]
        return jsonify({
            "ok": True,
            "elapsed_sec": elapsed,
            "timing": state.get("timing", {}),
            "last_scan": state["last_scan"],
            "scanned_count": len(state["results"]),
            "fill_events": fill_events,
            "market_breadth": state["market_breadth"],
            "sector_board": state["sector_board"],
            "scan_results": state["results"],
            "user": db.get_account_state("user", price_map=pmap),
            "longlong": db.get_account_state("longlong", price_map=pmap, pullback_map=_get_pullback_map()),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/scan_chunk", methods=["POST"])
def api_scan_chunk():
    """
    v15.0 Stateless Chunked Scanner for Vercel Free Tier (never hits 10s serverless timeout!).
    Accepts {codes: [...]} (typically 22 stocks), fetches OHLCV + Flow + Valuation in parallel, returns partial results.
    """
    initialize()
    data = request.get_json(force=True) or {}
    codes = [str(c).strip() for c in (data.get("codes") or []) if str(c).strip()]
    if not codes:
        return jsonify({"ok": True, "results": [], "price_map": {}})

    u_map = {u["code"]: u for u in db.get_universe(active_only=True)}
    today_s = db.today_str()
    val_map, need_val = {}, []
    for c in codes:
        u = u_map.get(c) or {}
        if u.get("val_date") == today_s and (float(u.get("per") or 0) != 0 or float(u.get("pbr") or 0) > 0):
            val_map[c] = {
                "available": True, "per": float(u.get("per") or 0),
                "pbr": float(u.get("pbr") or 0), "sector_per": float(u.get("sector_per") or 0),
                "div_yield": 0.0, "is_deficit": bool(float(u.get("per") or 0) <= 0),
            }
        else:
            need_val.append(c)

    ohlcv_map, flow_map, fetched_vals = {}, {}, {}
    kospi_df = None
    with ThreadPoolExecutor(max_workers=20) as ex:
        f_kp = ex.submit(df_mod.fetch_naver_fchart, "KOSPI", 260, "day", True, False)
        o_futs = {ex.submit(df_mod.fetch_naver_fchart, c, 1400, "day", True, True): c for c in codes}
        fl_futs = {ex.submit(df_mod.fetch_stock_investor_flow, c, True): c for c in codes}
        v_futs = {ex.submit(df_mod.fetch_stock_valuation, c, True): c for c in need_val}

        for fut, c in o_futs.items():
            try:
                d = fut.result()
                if d is not None and not d.empty:
                    ohlcv_map[c] = d
            except Exception:
                pass
        for fut, c in fl_futs.items():
            try:
                fl = fut.result()
                if fl:
                    flow_map[c] = fl
            except Exception:
                pass
        for fut, c in v_futs.items():
            try:
                vr = fut.result()
                if vr and vr.get("available"):
                    fetched_vals[c] = vr
            except Exception:
                pass
        try:
            kospi_df = f_kp.result()
        except Exception:
            kospi_df = None

    if fetched_vals:
        val_map.update(fetched_vals)
        db.update_universe_valuations(fetched_vals)

    pend_codes = {po["code"] for po in (db.get_pending_orders(status="PENDING") or [])}
    part_results, price_map = [], {}
    breadth_agg = {}
    pending_ohlcv = {}

    for c, df_c in ohlcv_map.items():
        u = u_map.get(c)
        if not u:
            continue
        price_map[c] = float(df_c["close"].iloc[-1])

        # v16.6: Compact daily breadth aggregation (last 35 days) for full ZBT/Whaley on mobile Vercel scans!
        if len(df_c) >= 30:
            sub = df_c.iloc[-35:]
            chg = sub["close"].diff()
            for dt, c_val in chg.items():
                if c_val != c_val:  # NaN check
                    continue
                d_str = dt.strftime("%Y-%m-%d")
                b = breadth_agg.get(d_str)
                if b is None:
                    b = [0, 0, 0.0, 0.0]
                    breadth_agg[d_str] = b
                tv_v = float(sub.loc[dt, "volume"]) * float(sub.loc[dt, "close"])
                b[1] += 1
                b[3] += tv_v
                if c_val > 0:
                    b[0] += 1
                    b[2] += tv_v

        # Compact OHLC rows for stocks with active PENDING limit orders (accurate intraday-low fills on mobile!)
        if c in pend_codes:
            p_rows = []
            for dt, row in df_c.iloc[-12:].iterrows():
                p_rows.append({
                    "d": dt.strftime("%Y-%m-%d"),
                    "o": float(row["open"]),
                    "l": float(row["low"]),
                    "c": float(row["close"]),
                })
            pending_ohlcv[c] = p_rows

        an = ind.analyze_stock(
            code=c, name=u["name"], sector=u["sector"], revenue_eok=u["revenue_eok"],
            df=df_c, investor_flow=flow_map.get(c), kospi_df=kospi_df, df_240m=None, valuation=val_map.get(c),
        )
        if an:
            an["market"] = u["market"]
            an.pop("recent_5d", None)
            part_results.append(an)

    return jsonify({
        "ok": True,
        "results": part_results,
        "price_map": price_map,
        "breadth_agg": breadth_agg,
        "pending_ohlcv": pending_ohlcv,
    })


@app.route("/api/scan_finalize", methods=["POST"])
def api_scan_finalize():
    """Finalizes a stateless chunked scan: cross-universe RS/Sector scoring, macro breadth, pending fills & cloud sync."""
    initialize()
    data = request.get_json(force=True) or {}
    raw_results = data.get("results") or []
    price_map = {str(k): float(v) for k, v in (data.get("price_map") or {}).items()}

    results, sector_board = ind.apply_universe_cross_analysis(raw_results)
    results.sort(
        key=lambda x: (x["score"], not x["is_blocked"], x.get("max_rarity_rank", 0), x["imminent_count"], x["avg_tv_eok"]),
        reverse=True,
    )

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_kp = ex.submit(df_mod.fetch_naver_fchart, "KOSPI", 260, "day", True, False)
        f_kd = ex.submit(df_mod.fetch_naver_fchart, "KOSDAQ", 260, "day", True, False)
        f_vx = ex.submit(df_mod.fetch_vix_ohlcv)
        f_mi = ex.submit(df_mod.fetch_market_investor_summary)
        kospi_df = f_kp.result() if not f_kp.exception() else None
        kosdaq_df = f_kd.result() if not f_kd.exception() else None
        vix_df = f_vx.result() if not f_vx.exception() else None
        market_investor = (f_mi.result() or {}) if not f_mi.exception() else {}

    breadth_agg = data.get("breadth_agg") or None
    pend_ohlcv_raw = data.get("pending_ohlcv") or {}
    pend_ohlcv_map = {}
    if pend_ohlcv_raw:
        import pandas as _pd
        for pcode, prows in pend_ohlcv_raw.items():
            if prows:
                try:
                    pdf = _pd.DataFrame(prows)
                    pdf["date"] = _pd.to_datetime(pdf["d"])
                    pdf = pdf.rename(columns={"o": "open", "l": "low", "c": "close"}).set_index("date")[["open", "low", "close"]]
                    pend_ohlcv_map[str(pcode)] = pdf
                except Exception:
                    pass

    market_breadth = ind.analyze_market_breadth(
        {}, kospi_df=kospi_df, kosdaq_df=kosdaq_df, vix_df=vix_df,
        market_investor=market_investor, breadth_agg=breadth_agg,
    )
    fill_events = db.check_and_fill_pending_orders(pend_ohlcv_map, price_map=price_map)
    if any(e.get("status") in ("FILLED", "EXPIRED") for e in fill_events):
        db.touch_mutation_timestamp()

    for player in ("user", "longlong"):
        db.record_daily_snapshot(player, price_map=price_map)

    last_scan_str = db.now_kst().strftime("%Y-%m-%d %H:%M:%S")
    with SCAN_LOCK:
        SCAN_STATE["last_scan"] = last_scan_str
        SCAN_STATE["results"] = results
        SCAN_STATE["sector_board"] = sector_board
        SCAN_STATE["market_breadth"] = market_breadth
        SCAN_STATE["price_map"] = price_map
        SCAN_STATE["kospi_df"] = kospi_df
        snap_copy = dict(SCAN_STATE)

    if cloud_sync.is_configured():
        cloud_sync.push_state(scan_snapshot=snap_copy)

    return jsonify({
        "ok": True,
        "last_scan": last_scan_str,
        "scanned_count": len(results),
        "fill_events": fill_events,
        "market_breadth": market_breadth,
        "sector_board": sector_board,
        "scan_results": results,
        "user": db.get_account_state("user", price_map=price_map),
        "longlong": db.get_account_state("longlong", price_map=price_map, pullback_map=_get_pullback_map()),
    })


@app.route("/api/longlong/run", methods=["POST"])
def api_longlong_run():
    initialize()
    try:
        with SCAN_LOCK:
            has_scan = len(SCAN_STATE["results"]) > 0
        if not has_scan:
            if cloud_sync.is_configured():
                _, snap = cloud_sync.pull_state(force=True, include_scan=True)
                _hydrate_scan_from_cloud(snap)
            with SCAN_LOCK:
                has_scan = len(SCAN_STATE["results"]) > 0
            if not has_scan:
                perform_full_scan()

        with SCAN_LOCK:
            results = list(SCAN_STATE["results"])
            mb = dict(SCAN_STATE["market_breadth"])
            pmap = dict(SCAN_STATE["price_map"])
            omap = dict(SCAN_STATE["ohlcv_map"])

        res = longlong.run_longlong_decision(results, mb, pmap, ohlcv_map=omap)
        db.touch_mutation_timestamp()
        cloud_sync.push_state()
        return jsonify({
            "ok": True,
            "result": res,
            "user": db.get_account_state("user", price_map=pmap),
            "longlong": db.get_account_state("longlong", price_map=pmap, pullback_map=_get_pullback_map()),
            "trades": db.get_trades(limit=80),
        })
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


@app.route("/api/chart/<code>", methods=["GET"])
def api_chart(code):
    initialize()
    tf = request.args.get("tf", "day")
    if tf not in ("240m", "day", "week", "month"):
        tf = "day"
    u = db.get_universe_stock(code)
    if not u:
        return jsonify({"ok": False, "error": "유니버스에 없는 종목입니다."}), 404

    df = df_mod.fetch_naver_fchart(code, count=1400, timeframe="day", use_cache=True)
    if df.empty:
        return jsonify({"ok": False, "error": "차트 데이터를 불러올 수 없습니다."}), 500

    with SCAN_LOCK:
        k_df = SCAN_STATE.get("kospi_df")
        scanned_hit = next((r for r in SCAN_STATE["results"] if r["code"] == code), None)
    if k_df is None or k_df.empty:
        k_df = df_mod.fetch_naver_fchart("KOSPI", count=260, timeframe="day", sync_recent=False)
        with SCAN_LOCK:
            SCAN_STATE["kospi_df"] = k_df

    flow = df_mod.fetch_stock_investor_flow(code, use_cache=True)
    df_240m = df_mod.fetch_kr_240m_ohlcv(code, market=u.get("market", "KOSPI"), use_cache=True)
    val_info = None
    if u.get("val_date") == db.today_str() and (float(u.get("per") or 0) != 0 or float(u.get("pbr") or 0) > 0):
        val_info = {
            "available": True, "per": float(u.get("per") or 0.0),
            "pbr": float(u.get("pbr") or 0.0), "sector_per": float(u.get("sector_per") or 0.0),
            "div_yield": 0.0, "is_deficit": bool(float(u.get("per") or 0.0) <= 0),
        }
    else:
        val_info = df_mod.fetch_stock_valuation(code, use_cache=True)
        if val_info and val_info.get("available"):
            db.update_universe_valuations({code: val_info})

    analysis = ind.analyze_stock(
        code, u["name"], u["sector"], u["revenue_eok"], df,
        investor_flow=flow, kospi_df=k_df, df_240m=df_240m, valuation=val_info,
    )

    if scanned_hit and analysis:
        analysis["rs_info"]["rs_rank"] = scanned_hit["rs_info"].get("rs_rank", 50)
        analysis["sector_info"] = scanned_hit.get("sector_info", analysis["sector_info"])
        sec_bonus = scanned_hit.get("score_breakdown", {}).get("sector_bonus", 0)
        if sec_bonus != 0:
            if not (sec_bonus > 0 and ((not analysis["mtf_gate"]["allow_buy"] and analysis["mtf_gate"].get("mode") != "longlong_skip") or analysis["score_breakdown"].get("cap_applied") is not None)):
                analysis["score"] = max(10, min(100, analysis["score"] + sec_bonus))
                g_c = "S" if analysis["score"] >= 80 else ("A" if analysis["score"] >= 70 else ("B" if analysis["score"] >= 55 else ("C" if analysis["score"] >= 40 else "D")))
                analysis["grade"] = g_c
                analysis["score_breakdown"]["total"] = analysis["score"]
                analysis["score_breakdown"]["grade"] = g_c
                analysis["score_breakdown"]["sector_bonus"] = sec_bonus

    df_month = df_mod.fetch_monthly_ohlcv(code, daily_df=df, count=260, use_cache=True) if tf == "month" else None
    chart = ind.build_chart_payload(df, timeframe=tf, df_240m=df_240m, df_month=df_month)
    cur_price = float(df["close"].iloc[-1])

    with SCAN_LOCK:
        SCAN_STATE["price_map"][code] = cur_price
        SCAN_STATE["ohlcv_map"][code] = df

    user_st = db.get_account_state("user", price_map={code: cur_price})
    user_pos = next((p for p in user_st["positions"] if p["code"] == code), None)

    return jsonify({
        "ok": True,
        "stock": u,
        "analysis": analysis,
        "chart": chart,
        "has_real_240m": bool(df_240m is not None and len(df_240m) >= 30),
        "current_price": round(cur_price),
        "user_position": user_pos,
        "user_cash": user_st["cash"],
        "user_available_cash": user_st["available_cash"],
        "user_trades_today": user_st["trades_today"],
        "user_holdings_count": user_st["holdings_count"],
    })


@app.route("/api/trade", methods=["POST"])
def api_trade():
    initialize()
    data = request.get_json(force=True) or {}
    code = str(data.get("code", "")).strip()
    side = str(data.get("side", "")).strip().upper()
    qty = data.get("qty", 0)
    reason = str(data.get("reason", "")).strip()
    caution = str(data.get("caution", "")).strip()

    u = db.get_universe_stock(code)
    if not u:
        return jsonify({"ok": False, "error": "유니버스에 등록된 연매출 1,000억 이상 개별 기업만 매매 가능합니다."}), 400

    df = df_mod.fetch_naver_fchart(code, count=5, timeframe="day", use_cache=True)
    if df.empty:
        return jsonify({"ok": False, "error": "현재가를 조회할 수 없습니다."}), 500
    cur_price = float(df["close"].iloc[-1])

    with SCAN_LOCK:
        SCAN_STATE["price_map"][code] = cur_price
        pmap = dict(SCAN_STATE["price_map"])
        scan_an = next((r for r in SCAN_STATE["results"] if r["code"] == code), None)
        k_df = SCAN_STATE.get("kospi_df")

    # If buying a stock not yet scanned (e.g. freshly added stock), run quick analysis for accurate rival commentary!
    if side == "BUY" and scan_an is None:
        try:
            df_full = df_mod.fetch_naver_fchart(code, count=400, timeframe="day", use_cache=True)
            if df_full is not None and len(df_full) >= 120:
                scan_an = ind.analyze_stock(code, u["name"], u["sector"], u["revenue_eok"], df_full, kospi_df=k_df)
        except Exception:
            scan_an = None

    est_realized_pct = 0.0
    if side == "SELL":
        u_st_pre = db.get_account_state("user", price_map=pmap)
        pos_pre = next((p for p in (u_st_pre.get("positions") or []) if p["code"] == code), None)
        if pos_pre and pos_pre.get("avg_price", 0) > 0:
            est_realized_pct = (cur_price - float(pos_pre["avg_price"])) / float(pos_pre["avg_price"]) * 100.0

    rival_msg = longlong.generate_rival_comment(
        side=side, stock_name=u["name"], price=cur_price, qty=int(qty or 0),
        analysis=scan_an, user_reason=reason, realized_pct=est_realized_pct,
    )

    try:
        tid = db.execute_trade(
            player="user", code=code, stock_name=u["name"], side=side,
            qty=int(qty), price=cur_price, reason=reason, caution=caution, signals=[],
            rival_comment=rival_msg,
        )
        db.touch_mutation_timestamp()
        cloud_sync.push_state()
        return jsonify({
            "ok": True, "trade_id": tid, "executed_price": round(cur_price),
            "user": db.get_account_state("user", price_map=pmap),
            "longlong": db.get_account_state("longlong", price_map=pmap, pullback_map=_get_pullback_map()),
        })
    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"매매 처리 오류: {e}"}), 500


@app.route("/api/pending/create", methods=["POST"])
def api_pending_create():
    initialize()
    data = request.get_json(force=True) or {}
    code = str(data.get("code", "")).strip()
    limit_price = float(data.get("limit_price", 0) or 0)
    qty = int(data.get("qty", 0) or 0)
    reason = str(data.get("reason", "")).strip() or "지정가 눌림목 매수대기 예약"
    valid_days = int(data.get("valid_days", 5) or 5)

    u = db.get_universe_stock(code)
    if not u:
        return jsonify({"ok": False, "error": "허용된 유니버스 종목만 매수대기 가능합니다."}), 400

    df = df_mod.fetch_naver_fchart(code, count=5, timeframe="day", use_cache=True)
    cur_price = float(df["close"].iloc[-1]) if not df.empty else 0.0
    if cur_price > 0 and limit_price >= cur_price:
        return jsonify({"ok": False, "error": f"지정가({limit_price:,.0f}원)는 현재가({cur_price:,.0f}원)보다 낮아야 매수대기 예약이 가능합니다."}), 400

    try:
        rival_msg = longlong.generate_rival_comment(
            side="WAIT_BUY", stock_name=u["name"], price=cur_price, qty=qty,
            user_reason=reason, limit_price=limit_price,
        )
        oid = db.create_pending_order(
            player="user", code=code, stock_name=u["name"], limit_price=limit_price,
            qty=qty, reason=reason, caution="지정가 도달 시 자동 체결",
            signals=["⏳지정가대기"], valid_days=valid_days,
            rival_comment=rival_msg,
        )
        db.touch_mutation_timestamp()
        cloud_sync.push_state()
        pmap = get_current_prices_for_holdings()
        return jsonify({"ok": True, "order_id": oid, "user": db.get_account_state("user", price_map=pmap)})
    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/pending/cancel", methods=["POST"])
def api_pending_cancel():
    initialize()
    data = request.get_json(force=True) or {}
    oid = int(data.get("order_id", 0) or 0)
    ok = db.cancel_pending_order(oid, player="user")
    if ok:
        db.touch_mutation_timestamp()
        cloud_sync.push_state()
    pmap = get_current_prices_for_holdings()
    return jsonify({"ok": ok, "user": db.get_account_state("user", price_map=pmap)})


@app.route("/api/hold", methods=["POST"])
def api_user_hold():
    initialize()
    data = request.get_json(force=True) or {}
    memo = str(data.get("reason", "")).strip() or "오늘은 매매 없이 기존 포지션/현금 관망 유지"
    pmap = get_current_prices_for_holdings()
    rival_msg = longlong.generate_rival_comment(side="HOLD", stock_name="관망", user_reason=memo)
    db.record_hold_journal("user", reason=memo, caution="", signals=["관망"], rival_comment=rival_msg)
    db.record_daily_snapshot("user", price_map=pmap)
    db.touch_mutation_timestamp()
    cloud_sync.push_state()
    return jsonify({"ok": True, "user": db.get_account_state("user", price_map=pmap)})



@app.route("/api/universe/search", methods=["GET"])
def api_search_universe():
    initialize()
    q = str(request.args.get("q", "")).strip()
    if not q:
        return jsonify({"ok": True, "items": []})

    ql = q.lower()
    existing = db.get_universe(active_only=True)
    existing_codes = {u["code"] for u in existing}

    merged = []
    seen = set()

    online = df_mod.search_kr_stocks_by_name(q, limit=12)
    for it in online:
        c = it["code"]
        if c in seen:
            continue
        seen.add(c)
        merged.append({
            "code": c,
            "name": it["name"],
            "market": it["market"],
            "already_added": c in existing_codes,
        })

    for u in existing:
        if u["code"] in seen:
            continue
        if ql in u["name"].lower() or ql in u["code"]:
            seen.add(u["code"])
            merged.append({
                "code": u["code"],
                "name": u["name"],
                "market": u["market"],
                "already_added": True,
            })

    merged.sort(key=lambda x: (
        0 if x["name"].lower() == ql else (1 if x["name"].lower().startswith(ql) else 2),
        1 if x["already_added"] else 0,
        x["name"],
    ))
    return jsonify({"ok": True, "items": merged[:10]})


@app.route("/api/universe/add", methods=["POST"])
def api_add_universe():
    initialize()
    data = request.get_json(force=True) or {}
    code = str(data.get("code", "")).strip()
    try:
        info = df_mod.validate_and_lookup_kr_stock(code)
        db.upsert_universe_stock(
            code=info["code"], name=info["name"], market=info["market"],
            sector=info["sector"], revenue_eok=info["revenue_eok"],
            note="사용자 추가(네이버 금융 매출 검증 완료)",
        )
        db.touch_mutation_timestamp()
        cloud_sync.push_state()
        return jsonify({"ok": True, "stock": info})
    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"종목 조회 실패: {e}"}), 500


@app.route("/api/trades", methods=["GET"])
def api_trades():
    initialize()
    player = request.args.get("player")
    if player not in ("user", "longlong"):
        player = None
    trades = db.get_trades(player=player, limit=150)
    with SCAN_LOCK:
        scan_by_code = {r["code"]: r for r in SCAN_STATE["results"]}
    for t in trades:
        if t.get("player") == "user" and not str(t.get("rival_comment") or "").strip():
            t["rival_comment"] = longlong.generate_rival_comment(
                side=t.get("side"),
                stock_name=t.get("stock_name") or "",
                price=t.get("price") or 0,
                qty=t.get("qty") or 0,
                analysis=scan_by_code.get(t.get("code")),
                user_reason=t.get("reason") or "",
                realized_pct=t.get("realized_pct") or 0.0,
                limit_price=t.get("price") or 0,
            )
    return jsonify({"ok": True, "trades": trades})


@app.route("/api/monthly", methods=["GET"])
def api_monthly():
    initialize()
    pmap = get_current_prices_for_holdings()
    db.record_daily_snapshot("user", price_map=pmap)
    db.record_daily_snapshot("longlong", price_map=pmap)
    return jsonify({
        "ok": True,
        "monthly": db.get_monthly_comparison(),
        "equity_history": db.get_equity_history(),
    })


@app.route("/api/settings/fees", methods=["POST"])
def api_toggle_fees():
    initialize()
    data = request.get_json(force=True) or {}
    val = "1" if data.get("apply_fees", True) else "0"
    db.set_setting("apply_fees", val)
    db.touch_mutation_timestamp()
    cloud_sync.push_state()
    return jsonify({"ok": True, "apply_fees": val == "1"})


@app.route("/api/settings/auto_run", methods=["POST"])
def api_toggle_auto_run():
    initialize()
    data = request.get_json(force=True) or {}
    val = "1" if data.get("auto_close_run", False) else "0"
    db.set_setting("auto_close_run", val)
    db.touch_mutation_timestamp()
    cloud_sync.push_state()
    return jsonify({"ok": True, "auto_close_run": val == "1"})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    initialize()
    db.reset_battle()
    db.touch_mutation_timestamp()
    cloud_sync.push_state(sync=True)
    pmap = get_current_prices_for_holdings()
    return jsonify({
        "ok": True,
        "user": db.get_account_state("user", price_map=pmap),
        "longlong": db.get_account_state("longlong", price_map=pmap, pullback_map=_get_pullback_map()),
    })


# ==============================================================================
# v15.0 Mobile & GitHub Cloud Sync / Backup Endpoints
# ==============================================================================
@app.route("/api/sync/info", methods=["GET"])
def api_sync_info():
    initialize()
    return jsonify({"ok": True, "sync": cloud_sync.get_sync_status()})


@app.route("/api/sync/create_gist", methods=["POST"])
def api_sync_create_gist():
    initialize()
    data = request.get_json(force=True) or {}
    token = str(data.get("github_token", "")).strip()
    try:
        gist_id = cloud_sync.create_private_gist(token)
        return jsonify({"ok": True, "gist_id": gist_id, "sync": cloud_sync.get_sync_status()})
    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/sync/config", methods=["POST"])
def api_sync_config():
    initialize()
    data = request.get_json(force=True) or {}
    token = str(data.get("github_token", "")).strip()
    gist_id = str(data.get("gist_id", "")).strip()
    try:
        if not token and not gist_id:
            cloud_sync.clear_local_config()
            return jsonify({"ok": True, "message": "로컬 클라우드 연동 설정을 해제했습니다.", "sync": cloud_sync.get_sync_status()})
        if not token or not gist_id:
            raise ValueError("GitHub Token과 Gist ID를 모두 입력해 주세요.")
        cloud_sync.save_local_config(token, gist_id)
        pulled, snap = cloud_sync.pull_state(force=True, include_scan=True)
        _hydrate_scan_from_cloud(snap)
        return jsonify({"ok": True, "pulled": pulled, "sync": cloud_sync.get_sync_status()})
    except ValueError as ve:
        return jsonify({"ok": False, "error": str(ve)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/sync/now", methods=["POST"])
def api_sync_now():
    initialize()
    if not cloud_sync.is_configured():
        return jsonify({"ok": False, "error": "먼저 GitHub Token과 Gist ID를 연결해 주세요."}), 400
    data = request.get_json(force=True) or {}
    direction = str(data.get("direction", "both")).lower()
    if direction == "push":
        with SCAN_LOCK:
            snap = dict(SCAN_STATE) if SCAN_STATE["results"] else None
        ok = cloud_sync.push_state(scan_snapshot=snap, sync=True)
        return jsonify({"ok": ok, "message": "클라우드에 현재 기록을 업로드했습니다." if ok else "업로드 실패", "sync": cloud_sync.get_sync_status()})
    else:
        pulled, snap = cloud_sync.pull_state(force=True, include_scan=True)
        _hydrate_scan_from_cloud(snap)
        return jsonify({"ok": True, "pulled": pulled, "message": "클라우드 최신 기록을 불러왔습니다.", "sync": cloud_sync.get_sync_status()})


@app.route("/api/backup/export", methods=["GET"])
def api_backup_export():
    initialize()
    return jsonify(db.export_state_dict())


@app.route("/api/backup/import", methods=["POST"])
def api_backup_import():
    initialize()
    payload = request.get_json(force=True) or {}
    try:
        db.import_state_dict(payload)
        db.touch_mutation_timestamp()
        cloud_sync.push_state()
        return jsonify({"ok": True, "message": "백업 데이터를 성공적으로 복원했습니다."})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 400


if __name__ == "__main__":
    initialize()
    lan_ip = cloud_sync.get_local_lan_ip()
    print("=" * 56)
    print(f"  [롱롱이 vs 나] 한국주식 가상투자 대결 서버 실행 중 (v{APP_VERSION})")
    print("  PC 접속    : http://127.0.0.1:5055")
    if lan_ip:
        print(f"  모바일 접속 : http://{lan_ip}:5055 (같은 Wi-Fi)")
    print("=" * 56)
    app.run(host="0.0.0.0", port=5055, debug=False)
