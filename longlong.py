from datetime import datetime
import db
import indicators as ind

PLAYER_ID = "longlong"

# v16.0 실전 분할 선진입 + 2차 눌림 지정가 자동 예약 전략
MIN_FULL_FIRST_SCORE = 68     # 적정 타점 1차 분할 매수 (목표비중의 55%, 약 175만원)
MIN_SCOUT_BUY_SCORE = 66      # 살짝 부담 구간도 소액 정찰 1차 선진입 (목표비중의 30%, 약 95만원)
MIN_WAIT_BUY_SCORE = 62       # 단기 과열/경계선 신규 종목만 1차 지정가 매수대기
MAX_NEW_PENDING_ORDERS = 1    # 미보유 신규 종목 대기는 최대 1개 (보유 종목의 2차 분할대기는 별도 허용!)
TARGET_ALLOCATION_PCT = 0.32  # 종목당 최종 목표 비중 32% (약 320만원)
FIRST_TRANCHE_RATIO = 0.55    # 정상 1차 진입: 목표의 55% (~176만원) → 나머지 45% 2차 분할대기 예약
SCOUT_TRANCHE_RATIO = 0.30    # 정찰 1차 선진입: 목표의 30% (~96만원) → 나머지 70% 2차 분할대기 예약
STOP_LOSS_PCT = -6.5
TRAIL_DROP_PCT = -7.5
TAKE_PROFIT_PARTIAL_PCT = 18.0
TIME_STOP_DAYS = 21


def _days_held(entry_date_str):
    try:
        d0 = datetime.strptime(entry_date_str, "%Y-%m-%d").date()
        d1 = db.now_kst().date()
        return max(0, (d1 - d0).days)
    except Exception:
        return 0


def _fmt_krw_short(amount):
    amt = float(amount or 0)
    man = amt / 10000.0
    if man >= 10.0:
        return f"{amt:,.0f}원(약 {man:,.0f}만원)"
    return f"{amt:,.0f}원"


def _short_mtf_line(stock_info):
    w = (stock_info or {}).get("weekly_ctx") or {}
    d = (stock_info or {}).get("daily_health") or {}
    m = (stock_info or {}).get("m240_ctx") or {}
    rs = (stock_info or {}).get("rs_info") or {}
    reg_map = {
        "UPTREND": "상승",
        "SQUEEZE_BASE": f"스퀴즈({w.get('w_sq_run', 0)}주)" if w.get("w_sq_run", 0) >= 3 else "횡보",
        "BOTTOM_REVERSAL": "바닥",
        "BREAKDOWN": "훼손",
        "NEUTRAL": "중립",
    }
    w_txt = f"주봉 {reg_map.get(w.get('regime'), '중립')}"
    d_txt = "일봉 구름위" if d.get("cloud_state") == "above" else ("일봉 구름내" if str(d.get("cloud_state", "")).startswith("in_") else "일봉 구름아래")
    m_txt = "240분 돌파" if m.get("double_up") else ("240분 정배열" if m.get("above_both") else ("240분 이탈" if m.get("severity") == "breakdown" else "240분 중립"))
    vh = (stock_info or {}).get("val_heat") or {}
    val_txt = f" · {vh['val_text']}" if vh.get("available") else ""
    rs_txt = f" · RS {rs.get('rs_60d', 0):+.0f}%" if rs.get("available") else ""
    return f"3중·밸류: {w_txt} · {d_txt} · {m_txt}{rs_txt}{val_txt}"


def _short_flow(stock_info):
    fl = (stock_info or {}).get("investor_flow")
    obv_tag = "OBV↑" if (stock_info or {}).get("obv_rising") else "OBV중립"
    if not fl:
        return f"수급: 외인 미조회 · {obv_tag}"
    f5 = fl["foreign_5d_eok"]
    i5 = fl["inst_5d_eok"]
    fs = fl.get("foreign_streak", 0)
    st = f"({fs}일↑)" if fs >= 2 else (f"({abs(fs)}일↓)" if fs <= -2 else "")
    tv20 = (stock_info or {}).get("avg_tv_eok", 0)
    tv_txt = f" · 거래대금 {tv20:,.0f}억" if tv20 > 0 else ""
    return f"수급: 외인 {f5:+.0f}억{st} · 기관 {i5:+.0f}억 · {obv_tag}{tv_txt}"


def _short_signals(stock_info, limit=2):
    sigs = (stock_info or {}).get("signals") or []
    picked = [s.get("short") or s.get("label") for s in sigs if not str(s.get("key", "")).startswith("FOREIGN")]
    if not picked:
        picked = [s.get("short") or s.get("label") for s in sigs]
    return " + ".join(picked[:limit]) if picked else "추세 유지"


def _short_cautions(stock_info, extra=None, limit=2):
    out = []
    for c in ((stock_info or {}).get("cautions") or []):
        s = c.split(" — ")[0].strip()
        if s and s not in out:
            out.append(s)
        if len(out) >= limit:
            break
    if extra and len(out) < limit:
        out.append(extra)
    return "\n".join(out) if out else "손절 기준선 이탈 시 원칙 대응"


def _calc_pullback_limit(cand, cur_p, stop_loss):
    pb = (cand or {}).get("pullback_plan") or {}
    lp = float(pb.get("limit_price") or 0)
    if 0 < lp < cur_p * 0.995 and (stop_loss <= 0 or lp > stop_loss * 1.003):
        return db._round_krx_tick_db(lp), (pb.get("limit_basis") or "핵심 지지선 눌림")
    raw = cur_p * 0.97
    if stop_loss > 0 and stop_loss < cur_p:
        raw = max(raw, (cur_p + stop_loss) / 2.0)
    lim = db._round_krx_tick_db(raw)
    if lim >= cur_p:
        lim = db._round_krx_tick_db(cur_p * 0.975)
    return lim, "2차 분할 눌림 지지"


def _make_ll_ai_comment(cand, mode, price, target_price, stop_loss, pullback_price=0):
    sigs = [s.get("short") or "" for s in (cand.get("signals") or [])]
    cue = db._extract_sig_cue(sigs, "")
    prefix = (cue + " ") if cue else ""
    tp_s = f"{round(target_price):,}원" if target_price > 0 else "1차 목표가"
    sl_s = f"{round(stop_loss):,}원" if stop_loss > 0 else "손절선"

    pb_v = float(pullback_price or (cand.get("pullback_plan") or {}).get("limit_price") or 0)
    if pb_v <= 0 and price > 0:
        pb_v = db._round_krx_tick_db(max(price * 0.97, (price + stop_loss) / 2.0 if stop_loss > 0 else price * 0.97))
    pb_phrase = f"눌림({round(pb_v):,}원)이 오면" if pb_v > 0 else "눌림이 오면"

    if mode == "add2":
        return f"{prefix}추세가 잘 유지돼서 2차 추가매수까지 마쳤어요. {tp_s}을 목표로 지켜볼게요!"
    if mode == "scout":
        return f"{prefix}{tp_s}을 목표로 소액 분할매수를 시작했어요. {pb_phrase} 2차로 더 담을게요!"
    if mode == "full1":
        return f"{prefix}{tp_s}을 목표로 분할매수를 시작했어요. {pb_phrase} 2차로 더 담고, 손절선 {sl_s}을 지킬게요!"
    return f"{prefix}추격 대신 {round(price):,}원까지 눌리면 {tp_s}을 목표로 매수하려고 기다리고 있어요."


def _place_second_tranche_pending(cand, cur_p, held_amt, total_equity, avail_cash, hp, sig_labels, db_path=None):
    """
    v16.0: 1차 소액/분할 진입 후 남은 목표 비중을 자동으로 [⏳ 2차 분할 지정가 매수대기 예약]에 등록합니다.
    (당일 분할 체결은 하루 3회 매매 한도에서 중복 차감되지 않습니다.)
    """
    target_total = total_equity * TARGET_ALLOCATION_PCT
    rem_budget = min(target_total - held_amt, avail_cash * 0.95)
    if rem_budget < 250_000:
        return None

    sl_p = float(cand.get("stop_loss") or 0)
    tp_p = float(cand.get("target_price") or 0)
    lim2, lim2_basis = _calc_pullback_limit(cand, cur_p, sl_p)
    if lim2 <= 0 or lim2 >= cur_p:
        return None

    qty2 = int(rem_budget // (lim2 * 1.001))
    order_amt = qty2 * lim2
    if qty2 < 1 or order_amt < 250_000:
        return None

    gap_pct = (lim2 / cur_p - 1.0) * 100.0 if cur_p > 0 else -3.0
    upside2 = round((tp_p / lim2 - 1.0) * 100.0, 1) if (tp_p > 0 and lim2 > 0) else 0.0
    rr2 = round(max(tp_p - lim2, 0) / max(lim2 - sl_p, lim2 * 0.01), 2) if tp_p > 0 else 1.8

    reason = "\n".join([
        f"매수 이유: 1차 분할 보유 중 · {lim2_basis}({gap_pct:.1f}%) 눌림 시 2차 잔여 비중 추가",
        f"대기 이유: {lim2:,.0f}원 도달 시 자동 분할 체결 (체결 시 1차 목표 +{upside2:.1f}% · 손익비 1:{rr2})",
        _short_mtf_line(cand),
        _short_flow(cand),
    ])
    caution = "\n".join([
        f"장중·익일 저가 {lim2:,.0f}원 터치 시 2차 분할 자동 체결 (7일 유효 · 당일 분할은 3회 한도 미차감)",
        "체결 전 추세 훼손·외국인 실질 이탈 시 예약 자동 취소",
    ])
    ai_msg = f"1차 분할 진입 후 눌림({lim2:,.0f}원)에 나머지 {qty2}주 2차 추가매수를 예약해 두었어요!"

    try:
        oid = db.create_pending_order(
            player=PLAYER_ID,
            code=cand["code"],
            stock_name=cand["name"],
            limit_price=lim2,
            qty=qty2,
            reason=reason,
            caution=caution,
            signals=["⏳2차분할대기"] + (sig_labels or [])[:3],
            stop_loss=sl_p,
            target_price=tp_p,
            holding_period=hp,
            rr_ratio=rr2,
            valid_days=7,
            ai_comment=ai_msg,
            db_path=db_path,
        )
        return {
            "type": "WAIT_ADD",
            "code": cand["code"],
            "name": cand["name"],
            "qty": qty2,
            "price": lim2,
            "amount": order_amt,
            "id": oid,
        }
    except Exception:
        return None


def run_longlong_decision(scan_results, market_breadth, price_map, ohlcv_map=None, db_path=None):
    fill_events = db.check_and_fill_pending_orders(ohlcv_map or {}, price_map=price_map, db_path=db_path)
    ll_fills = [e for e in fill_events if e["player"] == PLAYER_ID and e["status"] == "FILLED"]

    state = db.get_account_state(PLAYER_ID, price_map=price_map, db_path=db_path)
    if not state:
        return {"actions": [], "message": "롱롱이 계좌를 찾을 수 없습니다."}

    by_code = {r["code"]: r for r in scan_results}
    actions = []
    for f in ll_fills:
        actions.append({
            "type": "BUY", "code": f["code"], "name": f["name"],
            "qty": f["qty"], "price": f["price"], "amount": f["amount"],
            "id": f["trade_id"], "note": "지정가 체결",
        })

    # 기존 매수대기 종목 중 관문 탈락 시 자동 취소
    for po in list(state.get("pending_orders") or []):
        info = by_code.get(po["code"])
        if not info:
            continue
        gate_ok = (info.get("mtf_gate") or {}).get("allow_buy", True)
        if (not gate_ok) or info["score"] < 50:
            db.cancel_pending_order(po["id"], player=PLAYER_ID, db_path=db_path)

    state = db.get_account_state(PLAYER_ID, price_map=price_map, db_path=db_path)
    regime = market_breadth.get("regime", "중립")
    market_bonus = 1 if market_breadth.get("active_count", 0) >= 1 else 0
    existing_pend_codes = {po["code"] for po in (state.get("pending_orders") or [])}

    # ---------------------------------------------------------
    # STEP 1: 기존 보유 종목 점검 (손절 / 시간손절 / 익절 / 2차 분할 추가 또는 2차 눌림 예약)
    # ---------------------------------------------------------
    for pos in list(state["positions"]):
        code, name, qty, avg_p = pos["code"], pos["stock_name"], pos["qty"], pos["avg_price"]
        cur_p = float(price_map.get(code, pos["current_price"]))
        hi_p = max(pos["highest_price"], cur_p)
        pnl_pct = (cur_p - avg_p) / avg_p * 100.0 if avg_p > 0 else 0.0
        drawdown_from_hi = (cur_p - hi_p) / hi_p * 100.0 if hi_p > 0 else 0.0
        stock_info = by_code.get(code)
        sl_price = pos["stop_loss"] if pos["stop_loss"] > 0 else avg_p * (1 + STOP_LOSS_PCT / 100.0)
        tp_price = pos.get("target_price", 0) or 0
        held_days = _days_held(pos.get("entry_date", ""))
        held_label = f"보유 {held_days}일 청산"

        can_sell_now = db.can_execute_trade_today(PLAYER_ID, code, "SELL", db_path=db_path)

        # 1-A. 손절
        is_double_down = bool(stock_info and (stock_info.get("double_ma_info") or {}).get("state") == "down" and pnl_pct < 0)
        is_mtf_collapse = bool(
            stock_info
            and (stock_info.get("m240_ctx") or {}).get("double_down", False)
            and (stock_info.get("daily_health") or {}).get("cloud_state") == "below"
            and pnl_pct <= -1.5
        )
        if can_sell_now and (cur_p <= sl_price or pnl_pct <= STOP_LOSS_PCT or is_double_down or is_mtf_collapse):
            sell_amt = qty * cur_p
            if is_mtf_collapse:
                trig, sig_tag = "240분 120·200 하락 + 일봉 구름 이탈", "240분·구름 조기손절"
            elif is_double_down:
                trig, sig_tag = "120·200 이중하락돌파", "이중하락 손절"
            else:
                trig, sig_tag = f"손절선({sl_price:,.0f}원) 이탈", "손절 기준 이탈"
            reason = "\n".join([f"청산: {trig} ({pnl_pct:+.1f}%) 원칙 매도", _short_flow(stock_info)])
            caution = f"240분·일봉 구름 회복 및 수급 전환 확인 전 재진입 보류 (시장: {regime})"
            tid = db.execute_trade(
                PLAYER_ID, code, name, "SELL", qty, cur_p,
                reason=reason, caution=caution, signals=[sig_tag],
                stop_loss=sl_price, target_price=tp_price, holding_period=held_label, db_path=db_path,
            )
            # Cancel any pending 2nd tranche for sold stock
            for po in (db.get_pending_orders(player=PLAYER_ID, status="PENDING", db_path=db_path) or []):
                if po["code"] == code:
                    db.cancel_pending_order(po["id"], player=PLAYER_ID, db_path=db_path)
            actions.append({"type": "SELL", "code": code, "name": name, "qty": qty, "price": cur_p, "amount": sell_amt, "id": tid})
            continue

        # 1-B. 시간 손절
        adx_val = float((stock_info or {}).get("adx", 15.0))
        dmi_bull_now = bool((stock_info or {}).get("dmi_bull", False))
        strong_for_hold = bool(stock_info and (stock_info.get("investor_flow") or {}).get("is_foreign_buying") and stock_info.get("score", 0) >= 72)
        if can_sell_now and held_days >= TIME_STOP_DAYS and -3.5 <= pnl_pct <= 3.5 and (adx_val < 18.0 or not dmi_bull_now) and not strong_for_hold:
            sell_amt = qty * cur_p
            reason = "\n".join([
                f"청산: ⏱️ 시간손절(보유 {held_days}일 · {pnl_pct:+.1f}% 정체, ADX {adx_val:.0f}) → 주도주 교체용 현금화",
                _short_flow(stock_info),
            ])
            caution = "장기 횡보 기회비용 절감 청산 (추후 거래량 돌파 시 재검토)"
            tid = db.execute_trade(
                PLAYER_ID, code, name, "SELL", qty, cur_p,
                reason=reason, caution=caution, signals=["⏱️시간손절(기회비용컷)"],
                stop_loss=sl_price, target_price=tp_price, holding_period=f"보유 {held_days}일 시간손절", db_path=db_path,
            )
            actions.append({"type": "SELL", "code": code, "name": name, "qty": qty, "price": cur_p, "amount": sell_amt, "id": tid})
            continue

        # 1-C. 트레일링 익절
        if can_sell_now and hi_p >= avg_p * 1.12 and drawdown_from_hi <= TRAIL_DROP_PCT:
            sell_amt = qty * cur_p
            reason = "\n".join([f"청산: 최고가({hi_p:,.0f}원) 대비 {drawdown_from_hi:.1f}% 되밀림 → 수익({pnl_pct:+.1f}%) 확정", _short_flow(stock_info)])
            caution = "추세 완전 이탈은 아니므로 향후 눌림 지지 시 재검토"
            tid = db.execute_trade(
                PLAYER_ID, code, name, "SELL", qty, cur_p,
                reason=reason, caution=caution, signals=["트레일링 익절"],
                stop_loss=sl_price, target_price=tp_price, holding_period=held_label, db_path=db_path,
            )
            actions.append({"type": "SELL", "code": code, "name": name, "qty": qty, "price": cur_p, "amount": sell_amt, "id": tid})
            continue

        # 1-D. 목표가 / 과열 절반 익절
        hit_target = (tp_price > 0 and cur_p >= tp_price and pnl_pct >= 7.0)
        overheat_exit = (stock_info and pnl_pct >= TAKE_PROFIT_PARTIAL_PCT and (stock_info["rsi14"] >= 76.0 or stock_info.get("foreign_warning")))
        if can_sell_now and (hit_target or overheat_exit) and qty >= 2:
            sell_qty = max(1, qty // 2)
            sell_amt = sell_qty * cur_p
            trig_txt = f"1차 목표가({tp_price:,.0f}원) 달성" if hit_target else "단기 과열/외인 이탈"
            reason = "\n".join([f"청산: {trig_txt} ({pnl_pct:+.1f}%) → 절반 익절, 잔여 {qty - sell_qty:,}주 홀딩", _short_flow(stock_info)])
            caution = f"잔여분은 20일선({stock_info['ma20'] if stock_info else avg_p:,.0f}원) 지지 여부 체크"
            tid = db.execute_trade(
                PLAYER_ID, code, name, "SELL", sell_qty, cur_p,
                reason=reason, caution=caution, signals=["1차 목표가 분할익절" if hit_target else "과열 분할익절"],
                stop_loss=sl_price, target_price=tp_price, holding_period=f"보유 {held_days}일 절반익절", db_path=db_path,
            )
            actions.append({"type": "SELL", "code": code, "name": name, "qty": sell_qty, "price": cur_p, "amount": sell_amt, "id": tid})
            continue

        # 1-E. 1차 분할 보유 종목의 2차 잔여 비중 관리:
        #      - 이미 눌림 구간(-4.5%~-1.5%)에 와 있고 추세 건전 → 즉시 2차 분할 추가
        #      - 아직 눌림 전이고 2차 매수대기 예약이 없으면 → 자동으로 ⏳ 2차 분할 지정가 매수대기 예약 등록!
        eval_amt = cur_p * qty
        eval_ratio = eval_amt / max(state["total_equity"], 1)
        gate_ok_pos = ((stock_info or {}).get("mtf_gate") or {}).get("allow_buy", False)
        if (
            stock_info and gate_ok_pos
            and not (stock_info.get("catalyst_info") or {}).get("is_quiet_sideways", False)
            and eval_ratio < TARGET_ALLOCATION_PCT * 0.72
            and stock_info["score"] >= 64 and stock_info["target_pct"] >= 4.5
        ):
            fresh_state = db.get_account_state(PLAYER_ID, price_map=price_map, db_path=db_path)
            sig_labels = [s["short"] for s in stock_info["signals"][:4]]
            hp = stock_info.get("expected_period") or ind.estimate_holding_period(stock_info["signals"], stock_info.get("weekly_ctx"))

            if (
                db.can_execute_trade_today(PLAYER_ID, code, "BUY", db_path=db_path)
                and stock_info["score"] >= 70
                and -4.5 <= pnl_pct <= -1.2
                and code not in existing_pend_codes
            ):
                target_add_amt = (fresh_state["total_equity"] * TARGET_ALLOCATION_PCT) - eval_amt
                budget = min(target_add_amt, fresh_state["available_cash"] * 0.95)
                add_qty = int(budget // (cur_p * 1.001))
                add_amt = add_qty * cur_p
                if add_qty >= 1 and add_amt >= 250_000:
                    reason = "\n".join([
                        f"매수 이유: 2차 분할 추가 (종합 {stock_info['score']}점 · {_short_signals(stock_info)}, 눌림 {pnl_pct:+.1f}%)",
                        _short_mtf_line(stock_info),
                        _short_flow(stock_info),
                    ])
                    caution = _short_cautions(stock_info, limit=2)
                    tid = db.execute_trade(
                        PLAYER_ID, code, name, "BUY", add_qty, cur_p,
                        reason=reason, caution=caution, signals=sig_labels,
                        stop_loss=stock_info["stop_loss"], target_price=stock_info["target_price"],
                        holding_period=hp, rr_ratio=stock_info.get("rr_ratio", 2.0),
                        ai_comment=_make_ll_ai_comment(stock_info, "add2", cur_p, stock_info["target_price"], stock_info["stop_loss"]),
                        db_path=db_path,
                    )
                    actions.append({"type": "BUY", "code": code, "name": name, "qty": add_qty, "price": cur_p, "amount": add_amt, "id": tid, "note": "2차 분할 추가"})
            elif code not in existing_pend_codes and fresh_state["available_cash"] >= 300_000:
                wa = _place_second_tranche_pending(
                    stock_info, cur_p, eval_amt, fresh_state["total_equity"], fresh_state["available_cash"],
                    hp, sig_labels, db_path=db_path,
                )
                if wa:
                    actions.append(wa)
                    existing_pend_codes.add(code)

    # ---------------------------------------------------------
    # STEP 2: 신규 종목 진입 (1차 분할 선진입 + 즉시 2차 눌림 지정가 자동 예약!)
    # ---------------------------------------------------------
    state = db.get_account_state(PLAYER_ID, price_map=price_map, db_path=db_path)
    held_codes = {p["code"] for p in state["positions"]}
    pend_codes = {p["code"] for p in (state.get("pending_orders") or [])}
    occupied_codes = held_codes | pend_codes
    slots_left = db.MAX_HOLDINGS - len(occupied_codes)
    new_pending_count = sum(1 for po in (state.get("pending_orders") or []) if not po.get("is_split_add"))

    if slots_left > 0 and state["available_cash"] >= 500_000:
        req_full = MIN_FULL_FIRST_SCORE + (4 if "경계" in regime else 0) - (2 if market_bonus else 0)
        req_scout = MIN_SCOUT_BUY_SCORE + (4 if "경계" in regime else 0) - (2 if market_bonus else 0)
        req_wait = MIN_WAIT_BUY_SCORE + (4 if "경계" in regime else 0) - (2 if market_bonus else 0)

        candidates = []
        for r in scan_results:
            if r["code"] in occupied_codes or r["is_blocked"] or r["revenue_eok"] < db.MIN_REVENUE_EOK:
                continue
            gate = r.get("mtf_gate") or {}
            is_bot_long = bool(gate.get("is_bottom_long", False))
            if not gate.get("allow_buy", False):
                continue
            if (r.get("catalyst_info") or {}).get("is_quiet_sideways", False) and not is_bot_long:
                continue
            rs_tier = (r.get("rs_info") or {}).get("tier", "inline")
            if rs_tier == "laggard" and not is_bot_long and (r.get("weekly_ctx") or {}).get("regime") != "BOTTOM_REVERSAL" and (r.get("double_ma_info") or {}).get("state") != "up":
                continue
            if r["score"] >= req_wait and (r["signal_count"] >= 1 or is_bot_long or (r.get("weekly_ctx") or {}).get("is_squeeze_or_base")):
                candidates.append(r)

        candidates.sort(
            key=lambda x: (
                x["score"],
                1 if (x.get("double_ma_info") or {}).get("state") == "up" else 0,
                1 if (x.get("m240_ctx") or {}).get("double_up") else 0,
                (x.get("sector_info") or {}).get("bonus", 0),
                1 if (x.get("rs_info") or {}).get("tier") == "leader" else 0,
                x["avg_tv_eok"],
            ),
            reverse=True,
        )

        new_added = 0
        for cand in candidates:
            if new_added >= min(slots_left, 2):
                break
            fresh_state = db.get_account_state(PLAYER_ID, price_map=price_map, db_path=db_path)
            if fresh_state["available_cash"] < 500_000:
                break

            pb = cand.get("pullback_plan") or {}
            w_ctx = cand.get("weekly_ctx") or {}
            cur_p = float(cand["price"])
            disp20 = float(cand.get("disp20", 0.0))
            rsi14 = float(cand.get("rsi14", 50.0))
            sig_labels = [s["short"] for s in cand["signals"][:4]]
            hp = "장기 바닥 스윙 (1~3개월)" if (cand.get("mtf_gate") or {}).get("is_bottom_long") else (cand.get("expected_period") or ind.estimate_holding_period(cand["signals"], w_ctx))

            is_bot_c = bool((cand.get("mtf_gate") or {}).get("is_bottom_long", False))
            is_pullback_c = bool((cand.get("mtf_gate") or {}).get("is_post_dc_pullback", False))
            extreme_overheat = bool(disp20 >= 10.5 or rsi14 >= 73.0)
            can_buy_today = db.can_execute_trade_today(PLAYER_ID, cand["code"], "BUY", db_path=db_path)

            can_full_first = (
                can_buy_today
                and cand["score"] >= (req_full - 3 if is_bot_c else req_full)
                and cand["target_pct"] >= 4.5
                and cand["rr_ratio"] >= 1.3
                and (not extreme_overheat)
                and (not pb.get("should_wait", False))
                and (not is_pullback_c)
            )
            can_scout_first = (
                can_buy_today
                and (not can_full_first)
                and cand["score"] >= (req_scout - 2 if is_bot_c else req_scout)
                and cand["target_pct"] >= 4.5
                and cand["rr_ratio"] >= 1.2
                and (not extreme_overheat)
            )
            can_wait_limit = (
                new_pending_count < MAX_NEW_PENDING_ORDERS
                and pb.get("limit_price", 0) > 0
                and pb.get("limit_price", 0) < cur_p
                and pb.get("limit_upside_pct", 0) >= 6.0
                and pb.get("limit_rr", 0) >= 1.5
            )

            if can_full_first or can_scout_first:
                is_scout = bool(can_scout_first and not can_full_first)
                ratio = SCOUT_TRANCHE_RATIO if is_scout else FIRST_TRANCHE_RATIO
                tranche_budget = min(fresh_state["total_equity"] * TARGET_ALLOCATION_PCT * ratio, fresh_state["available_cash"] * 0.96)
                qty = int(tranche_budget // (cur_p * 1.001))
                buy_amt = qty * cur_p
                if qty < 1 or buy_amt < 250_000:
                    continue

                lim2_est, _ = _calc_pullback_limit(cand, cur_p, float(cand.get("stop_loss") or 0))
                top_sigs = [s for s in (cand.get("signals") or []) if not str(s.get("key", "")).startswith("FOREIGN")]
                buy_detail = f"{top_sigs[0]['short']}({top_sigs[0]['win_rate']}): {top_sigs[0]['detail']}" if top_sigs else _short_signals(cand)
                tranche_tag = f"1차 소액 정찰(30%) + 2차 {lim2_est:,}원 눌림대기" if is_scout else f"1차 분할(55%) + 2차 {lim2_est:,}원 눌림대기"
                reason = "\n".join([
                    f"매수 이유: 종합 {cand['score']}점 · {buy_detail} ({tranche_tag})",
                    _short_mtf_line(cand),
                    _short_flow(cand),
                ])
                caution = _short_cautions(
                    cand,
                    extra=f"2차 잔여분은 {lim2_est:,}원 지정가 매수대기 예약 완료 (당일 분할 체결 시 3회 한도 미차감)",
                    limit=2,
                )
                extra_sigs = (["🧭정찰1차분할"] if is_scout else []) + sig_labels[:3]
                tid = db.execute_trade(
                    PLAYER_ID, cand["code"], cand["name"], "BUY", qty, cur_p,
                    reason=reason, caution=caution, signals=extra_sigs,
                    stop_loss=cand["stop_loss"], target_price=cand["target_price"],
                    holding_period=hp, rr_ratio=cand["rr_ratio"],
                    ai_comment=_make_ll_ai_comment(cand, "scout" if is_scout else "full1", cur_p, cand["target_price"], cand["stop_loss"], pullback_price=lim2_est),
                    pullback_price=lim2_est,
                    db_path=db_path,
                )
                actions.append({
                    "type": "BUY", "code": cand["code"], "name": cand["name"],
                    "qty": qty, "price": cur_p, "amount": buy_amt, "id": tid,
                    "note": "소액 정찰 1차" if is_scout else "1차 분할",
                })
                new_added += 1

                # ★ v16.0 핵심: 1차 분할 진입 직후, 나머지 잔여 비중을 눌림 지지선 지정가 매수대기 예약으로 자동 등록!
                after_buy = db.get_account_state(PLAYER_ID, price_map=price_map, db_path=db_path)
                wa = _place_second_tranche_pending(
                    cand, cur_p, buy_amt, after_buy["total_equity"], after_buy["available_cash"],
                    hp, sig_labels, db_path=db_path,
                )
                if wa:
                    actions.append(wa)

            elif can_wait_limit:
                lim_p = float(pb["limit_price"])
                tranche_budget = min(fresh_state["total_equity"] * TARGET_ALLOCATION_PCT * FIRST_TRANCHE_RATIO, fresh_state["available_cash"] * 0.96)
                qty = int(tranche_budget // (lim_p * 1.001))
                order_amt = qty * lim_p
                if qty < 1 or order_amt < 250_000:
                    continue
                top_sigs = [s for s in (cand.get("signals") or []) if not str(s.get("key", "")).startswith("FOREIGN")]
                if top_sigs:
                    s0 = top_sigs[0]
                    buy_why = f"{s0['short']}({s0['win_rate']}) — {s0['detail']}"
                    if len(top_sigs) >= 2:
                        buy_why += f" + {top_sigs[1]['short']}"
                else:
                    buy_why = f"{_short_signals(cand)} 기반 우상향 추세"
                sec_i = cand.get("sector_info") or {}
                if sec_i.get("tier") in ("leading", "strong"):
                    buy_why += f" · {sec_i['label']}"

                wait_why = pb.get("wait_reason") or f"{pb['limit_basis']}({pb['limit_gap_pct']:.1f}%) 눌림 시 손익비(1:{pb['limit_rr']}) 유리"
                reason = "\n".join([
                    f"매수 이유: 종합 {cand['score']}점 · {buy_why}",
                    f"대기 이유: {wait_why} (체결 시 1차 목표 +{pb['limit_upside_pct']:.1f}%)",
                    _short_mtf_line(cand),
                    _short_flow(cand),
                ])
                caution = "\n".join([
                    f"장중·익일 저가 {lim_p:,.0f}원 터치 시 자동 체결 (5일 유효)",
                    "체결 전 240분 120·200 이탈·일봉 구름 하단 이탈 시 예약 자동 취소",
                ])
                oid = db.create_pending_order(
                    player=PLAYER_ID, code=cand["code"], stock_name=cand["name"], limit_price=lim_p, qty=qty,
                    reason=reason, caution=caution, signals=sig_labels + ["⏳눌림매수대기"],
                    stop_loss=pb["limit_stop"], target_price=cand["target_price"],
                    holding_period=hp, rr_ratio=pb["limit_rr"], valid_days=5,
                    ai_comment=_make_ll_ai_comment(cand, "wait", lim_p, cand["target_price"], pb["limit_stop"]),
                    db_path=db_path,
                )
                actions.append({"type": "WAIT_BUY", "code": cand["code"], "name": cand["name"], "qty": qty, "price": lim_p, "amount": order_amt, "id": oid})
                new_pending_count += 1
                new_added += 1

    if not actions:
        fresh_state = db.get_account_state(PLAYER_ID, price_map=price_map, db_path=db_path)
        held_str = ", ".join([f"{p['stock_name']}({p['pnl_pct']:+.1f}%)" for p in fresh_state["positions"]]) or "현금 100%"
        top_watch = [r for r in scan_results if not r["is_blocked"] and (r.get("mtf_gate") or {}).get("allow_buy", False)][:3]
        watch_str = ", ".join([f"{r['name']}({r['score']}점)" for r in top_watch]) or "없음"
        reason = "\n".join([
            f"판단: 진입 기준({MIN_WAIT_BUY_SCORE}점+) 충족 종목 부재 → 관망 유지",
            f"현황: 보유 [{held_str}] · 관심 [{watch_str}]",
        ])
        caution = f"시장 '{regime}' · 검증 통과 주도주 포착 시 1차 분할 선진입 + 2차 눌림 예약 실행"
        tid = db.record_hold_journal(PLAYER_ID, reason=reason, caution=caution, signals=["관망/홀딩"], holding_period="당일 관망", db_path=db_path)
        db.record_daily_snapshot(PLAYER_ID, price_map=price_map, db_path=db_path)
        actions.append({"type": "HOLD", "code": "HOLD", "name": "관망 / 홀딩 유지", "qty": 0, "price": 0, "amount": 0, "id": tid})
        return {"actions": actions, "message": "롱롱이가 오늘은 매매를 쉬고 '관망/홀딩 유지'를 선택했습니다."}

    db.record_daily_snapshot(PLAYER_ID, price_map=price_map, db_path=db_path)
    parts = []
    for a in actions:
        if a["type"] == "BUY":
            tag = a.get("note") or "매수"
            parts.append(f"{a['name']} {a['qty']:,}주({_fmt_krw_short(a['amount'])}) {tag}")
        elif a["type"] == "SELL":
            parts.append(f"{a['name']} {a['qty']:,}주({_fmt_krw_short(a['amount'])}) 매도")
        elif a["type"] == "WAIT_ADD":
            parts.append(f"{a['name']} 2차 {a['price']:,.0f}원 {a['qty']:,}주 ⏳분할대기")
        elif a["type"] == "WAIT_BUY":
            parts.append(f"{a['name']} {a['price']:,.0f}원 {a['qty']:,}주({_fmt_krw_short(a['amount'])}) ⏳신규대기")
    return {"actions": actions, "message": f"롱롱이 판단 완료({len(actions)}건): " + " / ".join(parts)}


def generate_rival_comment(side, stock_name, price=0, qty=0, analysis=None, user_reason="", realized_pct=0.0, limit_price=0.0):
    """
    v16.2 실제 대전 느낌! 사용자의 매매(매수/매도/대기/관망)를 보고
    롱롱이가 차트·지표·수급 기반으로 "너 이래서 샀지?" 2줄짜리 라이벌 코멘트를 생성합니다.
    """
    side_u = str(side or "").upper().strip()
    memo = str(user_reason or "").strip()
    an = analysis or {}

    if side_u == "HOLD":
        return (
            "오늘은 현금 쥐고 한 템포 쉬어가는 날이구나? 무리 안 하는 게 고수긴 하지.\n"
            "그 사이 내가 좋은 자리 먼저 선점해서 치고 나갈지도 몰라!"
        )

    if side_u == "WAIT_BUY":
        lp = round(float(limit_price or price or 0))
        lp_txt = f"{lp:,}원" if lp > 0 else "아래 지지선"
        return (
            f"추격 안 하고 {lp_txt} 눌림목에 그물 쳐뒀구나? 나랑 스타일 꽤 비슷한데?\n"
            "과연 거기까지 내려와서 체결될지, 아쉽게 그냥 날아갈지 지켜보자!"
        )

    if side_u == "SELL":
        rp = float(realized_pct or 0.0)
        if rp >= 5.0:
            return (
                f"와, {stock_name} +{rp:.1f}% 깔끔하게 수익 챙기고 나왔네? 한 수 배웠다!\n"
                "근데 여기서 더 날아가면 살짝 배 아플 텐데, 다음 타점도 기대할게!"
            )
        if rp > 0.0:
            return (
                f"{stock_name} +{rp:.1f}% 짧고 안전하게 익절했구나? 현금 회전 빠르게 돌릴 생각이지?\n"
                "그 돈으로 다음엔 어떤 종목 노릴지 벌써 궁금해지는데!"
            )
        if rp < -0.1:
            return (
                f"{stock_name} 손절({rp:.1f}%) 미련 없이 끊어낸 건 인정! 역시 감정 안 실리네.\n"
                "바로 다음 종목에서 복수전 준비 중이지? 나도 방심 안 할 거야!"
            )
        return (
            f"{stock_name} 본전 근처에서 깔끔하게 정리하고 현금 확보했구나?\n"
            "더 좋은 자리 갈아타려는 큰 그림이지? 나도 똑같이 노려볼게!"
        )

    # BUY: Analyze actual indicators + user memo to guess "너 이래서 샀지?"
    w = an.get("weekly_ctx") or {}
    dh = an.get("daily_health") or {}
    m240 = an.get("m240_ctx") or {}
    fl = an.get("investor_flow") or {}
    vh = an.get("val_heat") or {}
    gate = an.get("mtf_gate") or {}
    sigs = an.get("signals") or []
    sig_keys = {s.get("key") for s in sigs}
    score = int(an.get("score") or 0)
    tp = round(float(an.get("target_price") or 0))
    disp20 = float(an.get("disp20") or 0.0)
    rsi14 = float(an.get("rsi14") or 50.0)

    has_sq = bool(
        w.get("w_sq_on") or w.get("w_sq_fired")
        or (sig_keys & {"TTM_SQUEEZE", "WEEKLY_SQUEEZE", "VCP"})
    )
    has_news_memo = any(k in memo for k in ("뉴스", "호재", "실적", "재료", "이슈", "공시", "수주", "신약", "임상", "기대"))

    # Case 1: Weekly damaged but squeezing/breaking out (일동제약 케이스!)
    if gate.get("mode") == "longlong_skip" or (w.get("w_damage_severity") in ("critical", "high") and (has_sq or an.get("imminent_count", 0) >= 1)):
        cue = "스퀴즈 돌파 그림" if has_sq else "단기 반등 돌파 자리"
        return (
            f"오~ 주봉은 아직 덜 풀렸는데 {cue} 보고 과감하게 단기 반등 노렸구나?\n"
            "나는 보수적 룰이라 패스했는데, 진짜 뚫고 올라가는지 눈 크게 뜨고 지켜볼게!"
        )

    # Case 2: Overheated / Bubble / High dispersion chase
    if vh.get("is_crash_risk") or disp20 >= 10.0 or rsi14 >= 72.0:
        return (
            f"어허~ {stock_name} 단기 이격 꽤 벌어졌는데 재료나 강한 모멘텀 보고 과감하게 들어갔구나?\n"
            "추격 자리라 눌림 한 번 올 수도 있는데, 끝까지 버텨서 먹으면 인정해 줄게!"
        )

    # Case 3: Foreign + Inst buying
    if fl.get("is_double_buying") or fl.get("is_foreign_buying"):
        f_txt = "외국인·기관 양매수" if fl.get("is_double_buying") else "외국인 수급 유입"
        tp_s = f"목표가 {tp:,}원까지 " if tp > 0 else ""
        return (
            f"오, {stock_name} {f_txt} 붙는 거 보고 딱 올라탔구나? 수급 읽는 눈이 매섭네!\n"
            f"{tp_s}누가 더 수익 잘 내나 이번 달 제대로 한판 붙어보자!"
        )

    # Case 4: Strong squeeze / breakout / double cross
    if has_sq or (sig_keys & {"MA120_200_DOUBLE_UP", "CUP_AND_HANDLE", "CLOUD_BREAKOUT"}) or m240.get("double_up"):
        cue = db._extract_sig_cue([s.get("short") or "" for s in sigs], "") or "돌파 자리"
        tp_s = f"목표가 {tp:,}원까지 " if tp > 0 else ""
        return (
            f"어라, {stock_name} {cue} 딱 보고 먼저 들어갔네? 나도 눈여겨보던 타점인데 선수를 쳤구나!\n"
            f"{tp_s}진짜 시세 터지는지 내 종목이랑 수익률 대결 제대로 해보자!"
        )

    # Case 5: Contrarian / Bottom fishing
    if gate.get("is_bottom_long") or dh.get("cloud_state") == "below":
        return (
            f"남들 주저하는 {stock_name} 바닥권에서 역발상으로 먼저 주웠구나? 배포가 큰데!\n"
            "진짜 바닥 맞으면 크게 먹겠지만, 지지선 깨지면 빠르게 대응해야 할걸?"
        )

    # Case 6: News / Catalyst memo by user
    if has_news_memo:
        return (
            f"차트만 보는 나랑 다르게 {stock_name} 뉴스·재료까지 챙겨서 한 발 앞서 들어갔구나?\n"
            "과연 재료의 힘인지 차트의 힘인지 이번 달 수익률로 확실히 가려보자!"
        )

    # Case 7: High-score general leader or clean entry
    if score >= 70:
        tp_s = f"{tp:,}원" if tp > 0 else "상단 목표가"
        return (
            f"{stock_name}({score}점) 차트 흐름 좋아지는 거 보고 타이밍 딱 맞춰서 잡았구나?\n"
            f"나도 만만치 않게 골라뒀으니 {tp_s}까지 누가 더 잘 가나 겨뤄보자!"
        )

    # Default (also works nicely for legacy DB trades before scan runs!)
    return (
        f"오~ {stock_name} 지금 자리에서 반등 나올 거라 보고 과감하게 먼저 들어갔구나?\n"
        "이번 라운드 네 감이 맞을지 내 차트 룰이 맞을지 흥미진진해지네!"
    )
