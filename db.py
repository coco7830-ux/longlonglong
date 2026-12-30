import os
import sys
import json
import sqlite3
from datetime import datetime, timezone, timedelta

KST = timezone(timedelta(hours=9))

SEED_MONEY = 10_000_000.0
MAX_HOLDINGS = 3
MAX_DAILY_TRADES = 3
MIN_REVENUE_EOK = 1000.0

BUY_FEE_RATE = 0.00015      # 0.015% 증권사 수수료
SELL_FEE_TAX_RATE = 0.00165 # 0.015% 수수료 + 0.15% 거래세

IS_SERVERLESS = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))


def _get_app_data_dir():
    if IS_SERVERLESS:
        return "/tmp"
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(_get_app_data_dir(), "battle.db")


def now_kst():
    return datetime.now(KST)


def today_str():
    return now_kst().strftime("%Y-%m-%d")


def now_time_str():
    return now_kst().strftime("%H:%M:%S")


def get_conn(db_path=None):
    path = db_path or DB_PATH
    conn = sqlite3.connect(path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_column(cur, table, col, col_def):
    existing = {r["name"] for r in cur.execute(f"PRAGMA table_info({table})").fetchall()}
    if col not in existing:
        cur.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_def}")


def init_db(db_path=None, default_universe=None):
    conn = get_conn(db_path)
    cur = conn.cursor()

    cur.execute("""
    CREATE TABLE IF NOT EXISTS accounts (
        player TEXT PRIMARY KEY,
        display_name TEXT NOT NULL,
        initial_cash REAL NOT NULL,
        cash REAL NOT NULL,
        created_at TEXT NOT NULL
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS positions (
        player TEXT NOT NULL,
        code TEXT NOT NULL,
        stock_name TEXT NOT NULL,
        qty INTEGER NOT NULL,
        avg_price REAL NOT NULL,
        entry_date TEXT NOT NULL,
        highest_price REAL NOT NULL,
        stop_loss REAL DEFAULT 0,
        target_price REAL DEFAULT 0,
        holding_period TEXT DEFAULT '',
        PRIMARY KEY (player, code)
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS trades (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        player TEXT NOT NULL,
        trade_date TEXT NOT NULL,
        trade_time TEXT NOT NULL,
        code TEXT NOT NULL,
        stock_name TEXT NOT NULL,
        side TEXT NOT NULL,
        qty INTEGER NOT NULL,
        price REAL NOT NULL,
        amount REAL NOT NULL,
        fee REAL NOT NULL,
        realized_pnl REAL DEFAULT 0,
        realized_pct REAL DEFAULT 0,
        reason TEXT DEFAULT '',
        caution TEXT DEFAULT '',
        signals_json TEXT DEFAULT '[]',
        stop_loss REAL DEFAULT 0,
        target_price REAL DEFAULT 0,
        holding_period TEXT DEFAULT '',
        rr_ratio REAL DEFAULT 0
    )
    """)

    # v5.0 지정가 매수대기 예약 주문 테이블
    cur.execute("""
    CREATE TABLE IF NOT EXISTS pending_orders (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        player TEXT NOT NULL,
        code TEXT NOT NULL,
        stock_name TEXT NOT NULL,
        limit_price REAL NOT NULL,
        qty INTEGER NOT NULL,
        amount REAL NOT NULL,
        stop_loss REAL DEFAULT 0,
        target_price REAL DEFAULT 0,
        holding_period TEXT DEFAULT '',
        rr_ratio REAL DEFAULT 0,
        reason TEXT DEFAULT '',
        caution TEXT DEFAULT '',
        signals_json TEXT DEFAULT '[]',
        created_date TEXT NOT NULL,
        created_time TEXT NOT NULL,
        expires_date TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'PENDING',
        filled_date TEXT DEFAULT '',
        filled_price REAL DEFAULT 0
    )
    """)

    _ensure_column(cur, "positions", "holding_period", "TEXT DEFAULT ''")
    _ensure_column(cur, "positions", "ai_comment", "TEXT DEFAULT ''")
    _ensure_column(cur, "positions", "pullback_price", "REAL DEFAULT 0")
    _ensure_column(cur, "trades", "stop_loss", "REAL DEFAULT 0")
    _ensure_column(cur, "trades", "target_price", "REAL DEFAULT 0")
    _ensure_column(cur, "trades", "holding_period", "TEXT DEFAULT ''")
    _ensure_column(cur, "trades", "rr_ratio", "REAL DEFAULT 0")
    _ensure_column(cur, "pending_orders", "ai_comment", "TEXT DEFAULT ''")
    _ensure_column(cur, "trades", "rival_comment", "TEXT DEFAULT ''")

    cur.execute("""
    CREATE TABLE IF NOT EXISTS daily_snapshots (
        snap_date TEXT NOT NULL,
        player TEXT NOT NULL,
        cash REAL NOT NULL,
        stock_value REAL NOT NULL,
        total_equity REAL NOT NULL,
        return_pct REAL NOT NULL,
        trades_today INTEGER NOT NULL,
        holdings_count INTEGER NOT NULL,
        PRIMARY KEY (snap_date, player)
    )
    """)

    cur.execute("""
    CREATE TABLE IF NOT EXISTS universe (
        code TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        market TEXT NOT NULL,
        sector TEXT NOT NULL,
        revenue_eok REAL NOT NULL,
        is_active INTEGER DEFAULT 1,
        note TEXT DEFAULT ''
    )
    """)

    _ensure_column(cur, "universe", "per", "REAL DEFAULT 0")
    _ensure_column(cur, "universe", "pbr", "REAL DEFAULT 0")
    _ensure_column(cur, "universe", "sector_per", "REAL DEFAULT 0")
    _ensure_column(cur, "universe", "val_date", "TEXT DEFAULT ''")

    cur.execute("""
    CREATE TABLE IF NOT EXISTS settings (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """)

    now_str = now_kst().strftime("%Y-%m-%d %H:%M:%S")
    for player, dname in [("user", "나 (트레이더)"), ("longlong", "롱롱이 (AI 퀀트)")]:
        cur.execute("SELECT player FROM accounts WHERE player = ?", (player,))
        if not cur.fetchone():
            cur.execute(
                "INSERT INTO accounts (player, display_name, initial_cash, cash, created_at) VALUES (?, ?, ?, ?, ?)",
                (player, dname, SEED_MONEY, SEED_MONEY, now_str),
            )
            cur.execute(
                """INSERT OR IGNORE INTO daily_snapshots
                (snap_date, player, cash, stock_value, total_equity, return_pct, trades_today, holdings_count)
                VALUES (?, ?, ?, 0, ?, 0.0, 0, 0)""",
                (today_str(), player, SEED_MONEY, SEED_MONEY),
            )

    cur.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('apply_fees', '1')")
    cur.execute("INSERT OR IGNORE INTO settings (key, value) VALUES ('battle_start_date', ?)", (today_str(),))

    if default_universe:
        for item in default_universe:
            cur.execute(
                """INSERT OR IGNORE INTO universe (code, name, market, sector, revenue_eok, is_active, note)
                VALUES (?, ?, ?, ?, ?, 1, ?)""",
                (
                    item["code"],
                    item["name"],
                    item["market"],
                    item["sector"],
                    float(item["revenue_eok"]),
                    item.get("note", ""),
                ),
            )

    conn.commit()
    conn.close()


def get_setting(key, default=None, db_path=None):
    conn = get_conn(db_path)
    row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row["value"] if row else default


def set_setting(key, value, db_path=None):
    conn = get_conn(db_path)
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (key, str(value)))
    conn.commit()
    conn.close()


def get_universe(active_only=True, db_path=None):
    conn = get_conn(db_path)
    if active_only:
        rows = conn.execute(
            "SELECT * FROM universe WHERE is_active = 1 AND revenue_eok >= ? ORDER BY name",
            (MIN_REVENUE_EOK,),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM universe ORDER BY name").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_universe_stock(code, db_path=None):
    conn = get_conn(db_path)
    row = conn.execute("SELECT * FROM universe WHERE code = ?", (code,)).fetchone()
    conn.close()
    return dict(row) if row else None


def upsert_universe_stock(code, name, market, sector, revenue_eok, note="", db_path=None):
    if float(revenue_eok) < MIN_REVENUE_EOK:
        raise ValueError(f"연매출 {revenue_eok:,.0f}억원으로 기준(1,000억원 이상) 미달입니다.")
    conn = get_conn(db_path)
    conn.execute(
        """INSERT OR REPLACE INTO universe (code, name, market, sector, revenue_eok, is_active, note)
        VALUES (?, ?, ?, ?, ?, 1, ?)""",
        (code, name, market, sector, float(revenue_eok), note),
    )
    conn.commit()
    conn.close()


def update_universe_valuations(val_map, db_path=None):
    """Persists fetched PER / PBR / Sector PER in SQLite universe table for instant reuse same day."""
    if not val_map:
        return
    tdate = today_str()
    conn = get_conn(db_path)
    for code, v in val_map.items():
        if not v or not v.get("available"):
            continue
        conn.execute(
            "UPDATE universe SET per = ?, pbr = ?, sector_per = ?, val_date = ? WHERE code = ?",
            (
                float(v.get("per") or 0.0),
                float(v.get("pbr") or 0.0),
                float(v.get("sector_per") or 0.0),
                tdate,
                code,
            ),
        )
    conn.commit()
    conn.close()


def get_today_trade_count(player, tdate=None, db_path=None):
    """
    v16.0 분할 매매 공정 카운트:
    같은 날 같은 종목의 분할 매수(또는 분할 매도)는 하루 3회 매매 한도에서 1회로 합산합니다.
    (DISTINCT code || ':' || side 기준)
    """
    tdate = tdate or today_str()
    conn = get_conn(db_path)
    row = conn.execute(
        "SELECT COUNT(DISTINCT code || ':' || side) AS cnt FROM trades WHERE player = ? AND trade_date = ? AND side IN ('BUY', 'SELL')",
        (player, tdate),
    ).fetchone()
    conn.close()
    return int(row["cnt"])


def can_execute_trade_today(player, code, side, tdate=None, db_path=None):
    """
    Returns True if daily trade count < MAX_DAILY_TRADES, OR if (code, side) was already
    executed today (allowing same-day split buys/sells on the same stock without penalty).
    """
    tdate = tdate or today_str()
    side_u = str(side or "").upper().strip()
    conn = get_conn(db_path)
    dup = conn.execute(
        "SELECT 1 FROM trades WHERE player = ? AND trade_date = ? AND code = ? AND side = ? LIMIT 1",
        (player, tdate, code, side_u),
    ).fetchone()
    if dup:
        conn.close()
        return True
    row = conn.execute(
        "SELECT COUNT(DISTINCT code || ':' || side) AS cnt FROM trades WHERE player = ? AND trade_date = ? AND side IN ('BUY', 'SELL')",
        (player, tdate),
    ).fetchone()
    conn.close()
    return int(row["cnt"]) < MAX_DAILY_TRADES


def get_pending_orders(player=None, status="PENDING", price_map=None, db_path=None):
    price_map = price_map or {}
    conn = get_conn(db_path)
    if player and status:
        rows = conn.execute(
            "SELECT * FROM pending_orders WHERE player = ? AND status = ? ORDER BY id DESC",
            (player, status),
        ).fetchall()
    elif player:
        rows = conn.execute(
            "SELECT * FROM pending_orders WHERE player = ? ORDER BY id DESC LIMIT 50",
            (player,),
        ).fetchall()
    elif status:
        rows = conn.execute(
            "SELECT * FROM pending_orders WHERE status = ? ORDER BY id DESC",
            (status,),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM pending_orders ORDER BY id DESC LIMIT 80").fetchall()
    conn.close()

    res = []
    for r in rows:
        d = dict(r)
        try:
            d["signals"] = json.loads(d.get("signals_json") or "[]")
        except Exception:
            d["signals"] = []
        cur_p = float(price_map.get(d["code"], 0))
        d["current_price"] = round(cur_p) if cur_p > 0 else 0
        if cur_p > 0:
            d["gap_to_limit_pct"] = round((d["limit_price"] - cur_p) / cur_p * 100.0, 2)
        else:
            d["gap_to_limit_pct"] = None
        res.append(d)
    return res


def get_reserved_cash(player, db_path=None):
    apply_fees = get_setting("apply_fees", "1", db_path=db_path) == "1"
    fee_mult = 1.0 + (BUY_FEE_RATE if apply_fees else 0.0)
    conn = get_conn(db_path)
    row = conn.execute(
        "SELECT COALESCE(SUM(amount), 0) AS tot FROM pending_orders WHERE player = ? AND status = 'PENDING'",
        (player,),
    ).fetchone()
    conn.close()
    return round(float(row["tot"] or 0.0) * fee_mult)


def create_pending_order(
    player,
    code,
    stock_name,
    limit_price,
    qty,
    reason="",
    caution="",
    signals=None,
    stop_loss=0.0,
    target_price=0.0,
    holding_period="",
    rr_ratio=0.0,
    valid_days=5,
    created_date=None,
    ai_comment="",
    rival_comment="",
    db_path=None,
):
    limit_price = round(float(limit_price))
    qty = int(qty)
    if limit_price <= 0 or qty <= 0:
        raise ValueError("지정가와 수량은 0보다 커야 합니다.")

    u_stock = get_universe_stock(code, db_path=db_path)
    if not u_stock or not u_stock["is_active"] or u_stock["revenue_eok"] < MIN_REVENUE_EOK:
        raise ValueError("연매출 1,000억원 이상 허용된 유니버스 개별 기업만 매수대기 예약이 가능합니다.")

    if player == "longlong":
        if not reason or not reason.strip():
            raise ValueError("롱롱이는 매수대기 예약 시에도 진입 근거를 반드시 작성해야 합니다.")
        if not caution or not caution.strip():
            raise ValueError("롱롱이는 매수대기 예약 시에도 주의점을 반드시 작성해야 합니다.")

    apply_fees = get_setting("apply_fees", "1", db_path=db_path) == "1"
    fee_mult = 1.0 + (BUY_FEE_RATE if apply_fees else 0.0)
    amount = limit_price * qty
    req_cash = amount * fee_mult

    cdate = created_date or today_str()
    ctime = now_time_str()
    exp_dt = datetime.strptime(cdate, "%Y-%m-%d") + timedelta(days=int(valid_days))
    expires_date = exp_dt.strftime("%Y-%m-%d")

    conn = get_conn(db_path)
    cur = conn.cursor()

    acc = cur.execute("SELECT cash FROM accounts WHERE player = ?", (player,)).fetchone()
    if not acc:
        conn.close()
        raise ValueError("계좌를 찾을 수 없습니다.")
    cash = float(acc["cash"])

    dup = cur.execute(
        "SELECT id, amount FROM pending_orders WHERE player = ? AND code = ? AND status = 'PENDING'",
        (player, code),
    ).fetchone()

    reserved_row = cur.execute(
        "SELECT COALESCE(SUM(amount), 0) AS tot FROM pending_orders WHERE player = ? AND status = 'PENDING'",
        (player,),
    ).fetchone()
    reserved = float(reserved_row["tot"] or 0.0) * fee_mult
    if dup:
        reserved -= float(dup["amount"]) * fee_mult
    avail_cash = cash - reserved

    if req_cash > avail_cash:
        conn.close()
        max_q = int(max(0, avail_cash) // (limit_price * fee_mult))
        raise ValueError(f"가용 현금(예약금 제외)이 부족합니다. (가용: {avail_cash:,.0f}원, 최대 {max_q}주 가능)")

    held_codes = {r["code"] for r in cur.execute("SELECT code FROM positions WHERE player = ?", (player,)).fetchall()}
    pend_codes = {
        r["code"]
        for r in cur.execute(
            "SELECT code FROM pending_orders WHERE player = ? AND status = 'PENDING'", (player,)
        ).fetchall()
    }
    combined = held_codes | pend_codes
    if code not in combined and len(combined) >= MAX_HOLDINGS:
        conn.close()
        raise ValueError(
            f"보유({len(held_codes)}) + 매수대기({len(pend_codes - held_codes)}) 합산 최대 {MAX_HOLDINGS}종목 규칙을 초과합니다."
        )

    if dup:
        cur.execute(
            """UPDATE pending_orders
            SET limit_price = ?, qty = ?, amount = ?, stop_loss = ?, target_price = ?,
                holding_period = ?, rr_ratio = ?, reason = ?, caution = ?, signals_json = ?,
                created_date = ?, created_time = ?, expires_date = ?, ai_comment = ?
            WHERE id = ?""",
            (
                limit_price, qty, amount, round(float(stop_loss or 0)), round(float(target_price or 0)),
                str(holding_period or ""), round(float(rr_ratio or 0), 2),
                reason.strip(), caution.strip(), json.dumps(signals or [], ensure_ascii=False),
                cdate, ctime, expires_date, str(ai_comment or ""), dup["id"],
            ),
        )
        order_id = dup["id"]
    else:
        cur.execute(
            """INSERT INTO pending_orders
            (player, code, stock_name, limit_price, qty, amount, stop_loss, target_price,
             holding_period, rr_ratio, reason, caution, signals_json,
             created_date, created_time, expires_date, status, ai_comment)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)""",
            (
                player, code, stock_name, limit_price, qty, amount,
                round(float(stop_loss or 0)), round(float(target_price or 0)),
                str(holding_period or ""), round(float(rr_ratio or 0), 2),
                reason.strip(), caution.strip(), json.dumps(signals or [], ensure_ascii=False),
                cdate, ctime, expires_date, str(ai_comment or ""),
            ),
        )
        order_id = cur.lastrowid

    # Record WAIT_BUY entry in journal (does NOT consume daily 3-trade execution quota)
    cur.execute(
        """INSERT INTO trades
        (player, trade_date, trade_time, code, stock_name, side, qty, price, amount, fee,
         realized_pnl, realized_pct, reason, caution, signals_json,
         stop_loss, target_price, holding_period, rr_ratio, rival_comment)
        VALUES (?, ?, ?, ?, ?, 'WAIT_BUY', ?, ?, ?, 0, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            player, cdate, ctime, code, stock_name, qty, limit_price, amount,
            reason.strip(), caution.strip(), json.dumps(signals or [], ensure_ascii=False),
            round(float(stop_loss or 0)), round(float(target_price or 0)),
            str(holding_period or "") + f" (만료 {expires_date[5:]})",
            round(float(rr_ratio or 0), 2), str(rival_comment or "").strip(),
        ),
    )

    conn.commit()
    conn.close()
    return order_id


def cancel_pending_order(order_id, player=None, db_path=None):
    conn = get_conn(db_path)
    if player:
        cur = conn.execute(
            "UPDATE pending_orders SET status = 'CANCELLED' WHERE id = ? AND player = ? AND status = 'PENDING'",
            (int(order_id), player),
        )
    else:
        cur = conn.execute(
            "UPDATE pending_orders SET status = 'CANCELLED' WHERE id = ? AND status = 'PENDING'",
            (int(order_id),),
        )
    changed = cur.rowcount
    conn.commit()
    conn.close()
    return changed > 0


def check_and_fill_pending_orders(ohlcv_map, price_map=None, check_date=None, db_path=None):
    """
    Fairly checks all PENDING limit buy orders against real OHLCV data:
    - If check_date > expires_date: mark EXPIRED.
    - For bars strictly AFTER created_date: if bar.low <= limit_price, fill at min(bar.open, limit_price).
    - For bar ON created_date: fill ONLY if current/close price <= limit_price (zero look-ahead!).
    """
    price_map = price_map or {}
    tdate = check_date or today_str()
    pending = get_pending_orders(status="PENDING", db_path=db_path)
    events = []

    for order in pending:
        oid = order["id"]
        player = order["player"]
        code = order["code"]
        limit_p = float(order["limit_price"])
        created_d = order["created_date"]
        expires_d = order["expires_date"]

        if tdate > expires_d:
            conn = get_conn(db_path)
            conn.execute("UPDATE pending_orders SET status = 'EXPIRED' WHERE id = ?", (oid,))
            conn.commit()
            conn.close()
            events.append({"status": "EXPIRED", "player": player, "code": code, "name": order["stock_name"], "limit_price": limit_p})
            continue

        fill_price = None
        fill_date = tdate
        df = (ohlcv_map or {}).get(code)
        if df is not None and not df.empty:
            after_bars = df[df.index.strftime("%Y-%m-%d") > created_d]
            for dt, row in after_bars.iterrows():
                d_str = dt.strftime("%Y-%m-%d")
                if d_str > expires_d:
                    break
                if float(row["low"]) <= limit_p:
                    if not can_execute_trade_today(player, code, 'BUY', tdate=d_str, db_path=db_path):
                        continue
                    open_p = float(row["open"])
                    fill_price = round(min(open_p, limit_p)) if open_p > 0 else round(limit_p)
                    fill_date = d_str
                    break

            if fill_price is None:
                cur_p = float(price_map.get(code, df["close"].iloc[-1]))
                if cur_p > 0 and cur_p <= limit_p:
                    fill_price = round(cur_p)
                    fill_date = tdate
        else:
            cur_p = float(price_map.get(code, 0))
            if cur_p > 0 and cur_p <= limit_p:
                fill_price = round(cur_p)
                fill_date = tdate

        if fill_price is None:
            continue

        if not can_execute_trade_today(player, code, 'BUY', tdate=fill_date, db_path=db_path):
            continue

        conn = get_conn(db_path)
        conn.execute(
            "UPDATE pending_orders SET status = 'FILLED', filled_date = ?, filled_price = ? WHERE id = ?",
            (fill_date, fill_price, oid),
        )
        conn.commit()
        conn.close()

        conn_chk = get_conn(db_path)
        already_held = conn_chk.execute(
            "SELECT 1 FROM positions WHERE player = ? AND code = ? LIMIT 1", (player, code)
        ).fetchone() is not None
        conn_chk.close()

        fill_amt = fill_price * order["qty"]
        orig_lines = [ln.strip() for ln in (order["reason"] or "").splitlines() if ln.strip() and not ln.strip().startswith("대기:")]
        fill_tag = "2차 분할 지정가" if already_held else "지정가"
        fill_reason = "\n".join([f"체결: {fill_tag}({limit_p:,.0f}원) 도달 → {fill_price:,.0f}원 자동 매수"] + orig_lines[:2])
        fill_ai_msg = (
            f"기다리던 눌림({limit_p:,.0f}원)에서 2차 분할매수까지 완료했어요! "
            + (f"{order['target_price']:,.0f}원을 목표로 추세를 지켜볼게요." if (order.get("target_price") or 0) > 0 else "이제부터 추세를 지켜볼게요.")
            if already_held else
            f"기다리던 {limit_p:,.0f}원 눌림목에서 체결됐어요! "
            + (f"{order['target_price']:,.0f}원을 목표로 추세를 지켜볼게요." if (order.get("target_price") or 0) > 0 else "이제부터 분할로 관리할게요.")
        )
        try:
            tid = execute_trade(
                player=player,
                code=code,
                stock_name=order["stock_name"],
                side="BUY",
                qty=order["qty"],
                price=fill_price,
                reason=fill_reason,
                caution=order["caution"] or "지정가 체결 후 손절선 이탈 여부 지속 추적",
                signals=(order.get("signals") or []) + (["2차 분할 체결"] if already_held else ["지정가 체결"]),
                stop_loss=order["stop_loss"],
                target_price=order["target_price"],
                holding_period=order["holding_period"],
                rr_ratio=order["rr_ratio"],
                trade_date=fill_date,
                ai_comment=fill_ai_msg,
                db_path=db_path,
            )
            events.append({
                "status": "FILLED",
                "player": player,
                "code": code,
                "name": order["stock_name"],
                "qty": order["qty"],
                "price": fill_price,
                "amount": fill_amt,
                "trade_id": tid,
            })
        except Exception:
            conn = get_conn(db_path)
            conn.execute(
                "UPDATE pending_orders SET status = 'PENDING', filled_date = '', filled_price = 0 WHERE id = ?",
                (oid,),
            )
            conn.commit()
            conn.close()

    return events



def _extract_sig_cue(signals_list, reason_text=""):
    sigs = signals_list or []
    txt = " ".join(str(s) for s in sigs) + " " + str(reason_text or "")
    cue_map = [
        ("120·200이중돌파", "120·200선 이중돌파 신호가 나와서"),
        ("240분120·200돌파", "240분봉 120·200선 돌파가 나와서"),
        ("컵앤핸들", "희귀 컵앤핸들 돌파 자리라"),
        ("역헤드앤숄더", "역헤드앤숄더 반전 자리라"),
        ("이중바닥", "이중바닥 지지 반등 자리라"),
        ("200주선지지", "200주 장기 지지선을 잘 지켜줘서"),
        ("주봉스퀴즈돌파", "주봉 스퀴즈가 상방으로 터져서"),
        ("주봉스퀴즈", "주봉 스퀴즈 응축 흐름이 좋아서"),
        ("스퀴즈돌파", "스퀴즈 상방 돌파가 나와서"),
        ("VCP", "변동성 축소(VCP) 돌파 자리라"),
        ("외인+기관", "외국인·기관 양매수가 붙어서"),
        ("OBV신고가", "OBV 매집 신호가 강해서"),
        ("구름돌파", "구름대 돌파 안착 흐름이라"),
        ("DMI", "추세 강도(DMI)가 살아나서"),
        ("RS주도주", "시장 대비 강한 주도주 흐름이라"),
    ]
    for kw, phrase in cue_map:
        if kw in txt:
            return phrase
    return ""


def _round_krx_tick_db(price):
    p = float(price or 0)
    if p <= 0:
        return 0
    if p < 2000:
        tick = 1
    elif p < 5000:
        tick = 5
    elif p < 20000:
        tick = 10
    elif p < 50000:
        tick = 50
    elif p < 200000:
        tick = 100
    elif p < 500000:
        tick = 500
    else:
        tick = 1000
    return int(round(p / tick) * tick)


def _estimate_pullback_price(p, pb_override=0):
    pb = float(pb_override or p.get("pullback_price") or 0)
    if pb > 0:
        return _round_krx_tick_db(pb)
    avg_p = float(p.get("avg_price") or 0)
    sl_p = float(p.get("stop_loss") or 0)
    if avg_p <= 0:
        return 0
    # Default pullback target: ~3% below entry (above stop loss)
    raw = avg_p * 0.97
    if sl_p > 0 and sl_p < avg_p:
        raw = max(raw, (avg_p + sl_p) / 2.0)
    return _round_krx_tick_db(raw)


def _build_position_ai_comment(p, latest_trade=None, pb_override=0):
    pb_p = _estimate_pullback_price(p, pb_override=pb_override)
    pb_phrase = f"눌림({pb_p:,.0f}원)이 오면" if pb_p > 0 else "눌림이 오면"

    saved = str(p.get("ai_comment") or "").strip()
    if saved:
        # Automatically enrich legacy v15.2 saved comments that lack the pullback price in parentheses!
        if "눌림이 오면" in saved and pb_p > 0:
            return saved.replace("눌림이 오면", pb_phrase)
        return saved

    tp = float(p.get("target_price") or 0)
    sl = float(p.get("stop_loss") or 0)
    pnl_pct = float(p.get("pnl_pct") or 0)
    eval_amt = float(p.get("eval_amount") or 0)
    reason = (latest_trade or {}).get("reason", "") if latest_trade else ""
    sigs = []
    if latest_trade and latest_trade.get("signals_json"):
        try:
            sigs = json.loads(latest_trade["signals_json"])
        except Exception:
            sigs = []

    cue = _extract_sig_cue(sigs, reason)
    prefix = (cue + " ") if cue else ""
    tp_txt = f"{tp:,.0f}원을 목표로 " if tp > 0 else ""

    if "2차 분할" in reason or "2차 추가" in reason:
        return f"{prefix}흐름이 좋아서 2차 추가매수까지 마쳤어요. {tp_txt}추세를 이어가 볼게요!"
    if "정찰" in reason or any("정찰" in str(s) for s in sigs) or (0 < eval_amt < 1_250_000):
        return f"{prefix}{tp_txt}소액 분할매수를 시작했어요. {pb_phrase} 2차로 더 담을게요!"
    if pnl_pct >= 5.0 and tp > 0:
        return f"{prefix}현재 +{pnl_pct:.1f}% 수익 중이에요! {tp:,.0f}원을 목표로 흐름을 지켜보고 있어요."
    if sl > 0 and tp > 0:
        return f"{prefix}{tp_txt}분할매수를 시작했어요. {pb_phrase} 2차로 더 담고, 손절선 {sl:,.0f}원을 지킬게요!"
    return f"{prefix}{tp_txt}분할매수를 시작했어요. {pb_phrase} 2차로 더 담을게요!"

def _build_pending_ai_comment(po):
    saved = str(po.get("ai_comment") or "").strip()
    if saved:
        return saved
    lim = float(po.get("limit_price") or 0)
    tp = float(po.get("target_price") or 0)
    if po.get("is_split_add"):
        return f"1차 분할 진입 후 {lim:,.0f}원 눌림목에 2차 추가매수({po.get('qty', 0)}주)를 예약해 두었어요."
    cue = _extract_sig_cue(po.get("signals") or [], po.get("reason") or "")
    prefix = (cue + " ") if cue else ""
    if tp > 0:
        return f"{prefix}추격 대신 {lim:,.0f}원까지 눌리면 {tp:,.0f}원을 목표로 매수하려고 기다리고 있어요."
    return f"{prefix}{lim:,.0f}원 지지선 눌림에서 매수하려고 대기 중이에요."


def get_account_state(player, price_map=None, pullback_map=None, db_path=None):
    price_map = price_map or {}
    pullback_map = pullback_map or {}
    conn = get_conn(db_path)
    acc = conn.execute("SELECT * FROM accounts WHERE player = ?", (player,)).fetchone()
    if not acc:
        conn.close()
        return None
    acc = dict(acc)
    pos_rows = conn.execute("SELECT * FROM positions WHERE player = ? ORDER BY entry_date, code", (player,)).fetchall()

    positions = []
    stock_value = 0.0
    for r in pos_rows:
        p = dict(r)
        cur_price = float(price_map.get(p["code"], p["avg_price"]))
        if cur_price > p["highest_price"]:
            conn.execute(
                "UPDATE positions SET highest_price = ? WHERE player = ? AND code = ?",
                (cur_price, player, p["code"]),
            )
            p["highest_price"] = cur_price
        eval_amt = cur_price * p["qty"]
        cost_amt = p["avg_price"] * p["qty"]
        pnl = eval_amt - cost_amt
        pnl_pct = (pnl / cost_amt * 100.0) if cost_amt > 0 else 0.0
        p["current_price"] = cur_price
        p["eval_amount"] = eval_amt
        p["pnl"] = pnl
        p["pnl_pct"] = round(pnl_pct, 2)
        stock_value += eval_amt
        if player == "longlong":
            lt = conn.execute(
                "SELECT reason, signals_json FROM trades WHERE player = 'longlong' AND code = ? AND side = 'BUY' ORDER BY id DESC LIMIT 1",
                (p["code"],),
            ).fetchone()
            pb_ov = float(pullback_map.get(p["code"], 0) or 0)
            p["pullback_price"] = _estimate_pullback_price(p, pb_override=pb_ov)
            p["ai_comment"] = _build_position_ai_comment(p, dict(lt) if lt else None, pb_override=pb_ov)
        positions.append(p)

    conn.commit()

    sell_rows = conn.execute(
        "SELECT realized_pnl FROM trades WHERE player = ? AND side = 'SELL'", (player,)
    ).fetchall()
    total_sells = len(sell_rows)
    wins = sum(1 for r in sell_rows if r["realized_pnl"] > 0)
    win_rate = round((wins / total_sells * 100.0), 1) if total_sells > 0 else 0.0

    snaps = conn.execute(
        "SELECT snap_date, total_equity, trades_today FROM daily_snapshots WHERE player = ? ORDER BY snap_date",
        (player,),
    ).fetchall()
    hold_days = sum(1 for s in snaps if s["trades_today"] == 0)

    peak = acc["initial_cash"]
    mdd = 0.0
    for s in snaps:
        eq = s["total_equity"]
        if eq > peak:
            peak = eq
        dd = (eq - peak) / peak * 100.0 if peak > 0 else 0.0
        if dd < mdd:
            mdd = dd

    trades_today = get_today_trade_count(player, db_path=db_path)

    total_equity = acc["cash"] + stock_value
    total_return_pct = (total_equity - acc["initial_cash"]) / acc["initial_cash"] * 100.0

    cur_ym = today_str()[:7]
    prev_month_row = conn.execute(
        "SELECT total_equity FROM daily_snapshots WHERE player = ? AND substr(snap_date, 1, 7) < ? ORDER BY snap_date DESC LIMIT 1",
        (player, cur_ym),
    ).fetchone()
    month_base = prev_month_row["total_equity"] if prev_month_row else acc["initial_cash"]
    month_return_pct = (total_equity - month_base) / month_base * 100.0 if month_base > 0 else 0.0

    conn.close()

    pending_orders = get_pending_orders(player=player, status="PENDING", price_map=price_map, db_path=db_path)
    held_code_set = {p["code"] for p in positions}
    for po in pending_orders:
        po["is_split_add"] = bool(po["code"] in held_code_set)
        if player == "longlong":
            po["ai_comment"] = _build_pending_ai_comment(po)
    reserved_cash = get_reserved_cash(player, db_path=db_path)
    available_cash = max(0, round(acc["cash"]) - reserved_cash)

    return {
        "player": player,
        "display_name": acc["display_name"],
        "initial_cash": acc["initial_cash"],
        "cash": round(acc["cash"]),
        "reserved_cash": reserved_cash,
        "available_cash": available_cash,
        "stock_value": round(stock_value),
        "total_equity": round(total_equity),
        "total_return_pct": round(total_return_pct, 2),
        "month_return_pct": round(month_return_pct, 2),
        "positions": positions,
        "pending_orders": pending_orders,
        "pending_count": len(pending_orders),
        "holdings_count": len(positions),
        "max_holdings": MAX_HOLDINGS,
        "trades_today": trades_today,
        "max_daily_trades": MAX_DAILY_TRADES,
        "win_rate": win_rate,
        "closed_trades": total_sells,
        "mdd": round(mdd, 2),
        "hold_days": hold_days,
        "cash_ratio": round(acc["cash"] / total_equity * 100.0, 1) if total_equity > 0 else 100.0,
    }


def record_daily_snapshot(player, price_map=None, snap_date=None, db_path=None):
    snap_date = snap_date or today_str()
    state = get_account_state(player, price_map=price_map, db_path=db_path)
    if not state:
        return
    conn = get_conn(db_path)
    conn.execute(
        """INSERT OR REPLACE INTO daily_snapshots
        (snap_date, player, cash, stock_value, total_equity, return_pct, trades_today, holdings_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            snap_date,
            player,
            state["cash"],
            state["stock_value"],
            state["total_equity"],
            state["total_return_pct"],
            state["trades_today"],
            state["holdings_count"],
        ),
    )
    conn.commit()
    conn.close()


def execute_trade(
    player,
    code,
    stock_name,
    side,
    qty,
    price,
    reason="",
    caution="",
    signals=None,
    stop_loss=0.0,
    target_price=0.0,
    holding_period="",
    rr_ratio=0.0,
    trade_date=None,
    ai_comment="",
    pullback_price=0.0,
    rival_comment="",
    db_path=None,
):
    side = side.upper().strip()
    if side not in ("BUY", "SELL"):
        raise ValueError("롱 매매(BUY/SELL)만 허용됩니다. 숏(공매도)은 금지되어 있습니다.")

    qty = int(qty)
    price = float(price)
    if qty <= 0 or price <= 0:
        raise ValueError("수량과 가격은 0보다 커야 합니다.")

    tdate = trade_date or today_str()
    ttime = now_time_str()

    u_stock = get_universe_stock(code, db_path=db_path)
    if side == "BUY":
        if not u_stock or not u_stock["is_active"]:
            raise ValueError("허용된 유니버스 종목이 아닙니다. (연매출 1,000억원 이상 개별 기업만 매수 가능)")
        if u_stock["revenue_eok"] < MIN_REVENUE_EOK:
            raise ValueError(f"연매출 {u_stock['revenue_eok']:,.0f}억원으로 1,000억원 미만 종목은 매수할 수 없습니다.")

    if not can_execute_trade_today(player, code, side, tdate=tdate, db_path=db_path):
        raise ValueError(f"하루 매매 횟수 제한({MAX_DAILY_TRADES}회, 동일 종목 당일 분할매수는 1회 합산)을 모두 사용했습니다.")

    if player == "longlong":
        if not reason or not reason.strip():
            raise ValueError("롱롱이는 매매 시 진입/청산 근거를 반드시 작성해야 합니다.")
        if not caution or not caution.strip():
            raise ValueError("롱롱이는 매매 시 주의깊게 봐야 할 점을 반드시 작성해야 합니다.")

    apply_fees = get_setting("apply_fees", "1", db_path=db_path) == "1"
    fee_mult = 1.0 + (BUY_FEE_RATE if apply_fees else 0.0)

    conn = get_conn(db_path)
    cur = conn.cursor()
    resv_row = cur.execute(
        "SELECT COALESCE(SUM(amount), 0) AS tot FROM pending_orders WHERE player = ? AND status = 'PENDING'",
        (player,),
    ).fetchone()
    reserved = round(float(resv_row["tot"] or 0.0) * fee_mult)

    acc = cur.execute("SELECT * FROM accounts WHERE player = ?", (player,)).fetchone()
    if not acc:
        conn.close()
        raise ValueError("계좌를 찾을 수 없습니다.")
    cash = float(acc["cash"])

    existing_pos = cur.execute(
        "SELECT * FROM positions WHERE player = ? AND code = ?", (player, code)
    ).fetchone()
    all_pos = cur.execute("SELECT code FROM positions WHERE player = ?", (player,)).fetchall()

    amount = qty * price
    realized_pnl = 0.0
    realized_pct = 0.0

    if side == "BUY":
        pend_codes = {
            r["code"]
            for r in cur.execute(
                "SELECT code FROM pending_orders WHERE player = ? AND status = 'PENDING'", (player,)
            ).fetchall()
        }
        held_codes = {r["code"] for r in all_pos}
        combined_codes = held_codes | pend_codes
        if not existing_pos and code not in pend_codes and len(combined_codes) >= MAX_HOLDINGS:
            conn.close()
            raise ValueError(
                f"최대 {MAX_HOLDINGS}종목 이하 보유 규칙 위반입니다. (현재 보유 {len(held_codes)} + 매수대기 {len(pend_codes - held_codes)})"
            )

        fee = round(amount * BUY_FEE_RATE) if apply_fees else 0.0
        total_cost = amount + fee
        avail_cash = cash - reserved
        if total_cost > avail_cash:
            conn.close()
            max_qty = int(max(0, avail_cash) // (price * (1.0 + (BUY_FEE_RATE if apply_fees else 0.0))))
            raise ValueError(f"가용 예수금이 부족합니다. (가용 현금: {avail_cash:,.0f}원, 최대 매수 가능: {max_qty}주)")

        new_cash = cash - total_cost
        cur.execute("UPDATE accounts SET cash = ? WHERE player = ?", (new_cash, player))

        if existing_pos:
            old_qty = existing_pos["qty"]
            old_avg = existing_pos["avg_price"]
            new_qty = old_qty + qty
            new_avg = ((old_qty * old_avg) + (qty * price)) / new_qty
            new_high = max(existing_pos["highest_price"], price)
            new_sl = stop_loss if stop_loss > 0 else existing_pos["stop_loss"]
            new_tp = target_price if target_price > 0 else existing_pos["target_price"]
            new_hp = holding_period or (existing_pos["holding_period"] if "holding_period" in existing_pos.keys() else "")
            new_ac = ai_comment if (ai_comment and ai_comment.strip()) else (existing_pos["ai_comment"] if "ai_comment" in existing_pos.keys() else "")
            new_pb = round(float(pullback_price)) if pullback_price and float(pullback_price) > 0 else (existing_pos["pullback_price"] if "pullback_price" in existing_pos.keys() else 0)
            cur.execute(
                """UPDATE positions SET qty = ?, avg_price = ?, highest_price = ?, stop_loss = ?, target_price = ?, holding_period = ?, ai_comment = ?, pullback_price = ?
                WHERE player = ? AND code = ?""",
                (new_qty, new_avg, new_high, new_sl, new_tp, new_hp, new_ac, new_pb, player, code),
            )
        else:
            cur.execute(
                """INSERT INTO positions (player, code, stock_name, qty, avg_price, entry_date, highest_price, stop_loss, target_price, holding_period, ai_comment, pullback_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (player, code, stock_name, qty, price, tdate, price, stop_loss, target_price, holding_period, str(ai_comment or ""), round(float(pullback_price or 0))),
            )

    else:
        if not existing_pos:
            conn.close()
            raise ValueError("보유하지 않은 종목은 매도할 수 없습니다. (숏/공매도 불가)")
        old_qty = existing_pos["qty"]
        if qty > old_qty:
            conn.close()
            raise ValueError(f"보유 수량({old_qty}주)을 초과해 매도할 수 없습니다. (숏 불가)")

        fee = round(amount * SELL_FEE_TAX_RATE) if apply_fees else 0.0
        proceeds = amount - fee
        cost_basis = existing_pos["avg_price"] * qty
        realized_pnl = proceeds - cost_basis
        realized_pct = (realized_pnl / cost_basis * 100.0) if cost_basis > 0 else 0.0

        new_cash = cash + proceeds
        cur.execute("UPDATE accounts SET cash = ? WHERE player = ?", (new_cash, player))

        rem_qty = old_qty - qty
        if rem_qty == 0:
            cur.execute("DELETE FROM positions WHERE player = ? AND code = ?", (player, code))
        else:
            cur.execute("UPDATE positions SET qty = ? WHERE player = ? AND code = ?", (rem_qty, player, code))

    cur.execute(
        """INSERT INTO trades
        (player, trade_date, trade_time, code, stock_name, side, qty, price, amount, fee,
         realized_pnl, realized_pct, reason, caution, signals_json,
         stop_loss, target_price, holding_period, rr_ratio, rival_comment)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            player,
            tdate,
            ttime,
            code,
            stock_name,
            side,
            qty,
            price,
            amount,
            fee,
            round(realized_pnl),
            round(realized_pct, 2),
            reason.strip(),
            caution.strip(),
            json.dumps(signals or [], ensure_ascii=False),
            round(float(stop_loss or 0)),
            round(float(target_price or 0)),
            str(holding_period or "").strip(),
            round(float(rr_ratio or 0), 2),
            str(rival_comment or "").strip(),
        ),
    )
    trade_id = cur.lastrowid
    conn.commit()
    conn.close()

    record_daily_snapshot(player, price_map={code: price}, snap_date=tdate, db_path=db_path)
    return trade_id


def record_hold_journal(player, reason, caution, signals=None, holding_period="당일 관망", trade_date=None, rival_comment="", db_path=None):
    tdate = trade_date or today_str()
    ttime = now_time_str()
    conn = get_conn(db_path)
    existing = conn.execute(
        "SELECT id FROM trades WHERE player = ? AND trade_date = ? AND side = 'HOLD'",
        (player, tdate),
    ).fetchone()
    if existing:
        conn.execute(
            "UPDATE trades SET trade_time = ?, reason = ?, caution = ?, signals_json = ?, holding_period = ?, rival_comment = ? WHERE id = ?",
            (ttime, reason.strip(), caution.strip(), json.dumps(signals or [], ensure_ascii=False), holding_period, str(rival_comment or "").strip(), existing["id"]),
        )
        tid = existing["id"]
    else:
        cur = conn.execute(
            """INSERT INTO trades
            (player, trade_date, trade_time, code, stock_name, side, qty, price, amount, fee,
             realized_pnl, realized_pct, reason, caution, signals_json, holding_period, rival_comment)
            VALUES (?, ?, ?, 'HOLD', '관망 / 홀딩 유지', 'HOLD', 0, 0, 0, 0, 0, 0, ?, ?, ?, ?, ?)""",
            (player, tdate, ttime, reason.strip(), caution.strip(), json.dumps(signals or [], ensure_ascii=False), holding_period, str(rival_comment or "").strip()),
        )
        tid = cur.lastrowid
    conn.commit()
    conn.close()
    return tid


def get_trades(player=None, limit=100, db_path=None):
    conn = get_conn(db_path)
    if player:
        rows = conn.execute(
            "SELECT * FROM trades WHERE player = ? ORDER BY id DESC LIMIT ?", (player, limit)
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    res = []
    for r in rows:
        d = dict(r)
        try:
            d["signals"] = json.loads(d.get("signals_json") or "[]")
        except Exception:
            d["signals"] = []
        res.append(d)
    return res


def get_equity_history(db_path=None):
    conn = get_conn(db_path)
    rows = conn.execute(
        "SELECT * FROM daily_snapshots ORDER BY snap_date ASC, player ASC"
    ).fetchall()
    conn.close()
    by_date = {}
    for r in rows:
        dt = r["snap_date"]
        if dt not in by_date:
            by_date[dt] = {"date": dt}
        by_date[dt][r["player"]] = {
            "total_equity": r["total_equity"],
            "return_pct": r["return_pct"],
            "trades_today": r["trades_today"],
            "holdings_count": r["holdings_count"],
        }
    return sorted(by_date.values(), key=lambda x: x["date"])


def get_monthly_comparison(db_path=None):
    history = get_equity_history(db_path=db_path)
    if not history:
        return []

    months = {}
    for item in history:
        ym = item["date"][:7]
        if ym not in months:
            months[ym] = {"ym": ym, "days": []}
        months[ym]["days"].append(item)

    sorted_yms = sorted(months.keys())
    report = []
    prev_end = {"user": SEED_MONEY, "longlong": SEED_MONEY}

    for ym in sorted_yms:
        days = months[ym]["days"]
        last_day = days[-1]
        u_end = last_day.get("user", {}).get("total_equity", prev_end["user"])
        l_end = last_day.get("longlong", {}).get("total_equity", prev_end["longlong"])

        u_ret = round((u_end - prev_end["user"]) / prev_end["user"] * 100.0, 2) if prev_end["user"] > 0 else 0.0
        l_ret = round((l_end - prev_end["longlong"]) / prev_end["longlong"] * 100.0, 2) if prev_end["longlong"] > 0 else 0.0

        u_trades = sum(d.get("user", {}).get("trades_today", 0) for d in days)
        l_trades = sum(d.get("longlong", {}).get("trades_today", 0) for d in days)

        if abs(u_ret - l_ret) < 0.01:
            winner = "무승부"
        elif u_ret > l_ret:
            winner = "나 승리"
        else:
            winner = "롱롱이 승리"

        report.append({
            "ym": ym,
            "user_start": round(prev_end["user"]),
            "user_end": round(u_end),
            "user_return_pct": u_ret,
            "user_trades": u_trades,
            "longlong_start": round(prev_end["longlong"]),
            "longlong_end": round(l_end),
            "longlong_return_pct": l_ret,
            "longlong_trades": l_trades,
            "diff_pct": round(u_ret - l_ret, 2),
            "winner": winner,
        })
        prev_end = {"user": u_end, "longlong": l_end}

    return list(reversed(report))


def reset_battle(db_path=None):
    conn = get_conn(db_path)
    conn.execute("DELETE FROM positions")
    conn.execute("DELETE FROM trades")
    conn.execute("DELETE FROM pending_orders")
    conn.execute("DELETE FROM daily_snapshots")
    now_str = now_kst().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute("UPDATE accounts SET cash = ?, initial_cash = ?, created_at = ?", (SEED_MONEY, SEED_MONEY, now_str))
    for player in ("user", "longlong"):
        conn.execute(
            """INSERT INTO daily_snapshots
            (snap_date, player, cash, stock_value, total_equity, return_pct, trades_today, holdings_count)
            VALUES (?, ?, ?, 0, ?, 0.0, 0, 0)""",
            (today_str(), player, SEED_MONEY, SEED_MONEY),
        )
    conn.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('battle_start_date', ?)", (today_str(),))
    conn.commit()
    conn.close()


def touch_mutation_timestamp(db_path=None):
    ts = now_kst().isoformat()
    set_setting("last_mutation_at", ts, db_path=db_path)
    return ts


def export_state_dict(db_path=None):
    """Exports all battle state tables into a clean JSON-serializable dict for cloud sync / backup."""
    conn = get_conn(db_path)
    data = {
        "schema_version": "15.0",
        "exported_at": now_kst().isoformat(),
        "last_mutation_at": get_setting("last_mutation_at", "", db_path=db_path) or now_kst().isoformat(),
        "accounts": [dict(r) for r in conn.execute("SELECT * FROM accounts").fetchall()],
        "positions": [dict(r) for r in conn.execute("SELECT * FROM positions").fetchall()],
        "trades": [dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY id ASC").fetchall()],
        "pending_orders": [dict(r) for r in conn.execute("SELECT * FROM pending_orders ORDER BY id ASC").fetchall()],
        "daily_snapshots": [dict(r) for r in conn.execute("SELECT * FROM daily_snapshots ORDER BY snap_date ASC").fetchall()],
        "custom_universe": [dict(r) for r in conn.execute("SELECT * FROM universe WHERE note != ''").fetchall()],
        "settings": [dict(r) for r in conn.execute("SELECT * FROM settings").fetchall()],
    }
    conn.close()
    return data


def import_state_dict(payload, db_path=None):
    """Restores battle state from a synced JSON dict cleanly inside a single transaction."""
    if not isinstance(payload, dict) or "accounts" not in payload:
        raise ValueError("올바른 백업/동기화 JSON 형식이 아닙니다.")

    conn = get_conn(db_path)
    cur = conn.cursor()
    try:
        cur.execute("BEGIN IMMEDIATE")
        if payload.get("accounts"):
            cur.execute("DELETE FROM accounts")
            for r in payload["accounts"]:
                cur.execute(
                    "INSERT INTO accounts (player, display_name, initial_cash, cash, created_at) VALUES (?, ?, ?, ?, ?)",
                    (r["player"], r["display_name"], float(r["initial_cash"]), float(r["cash"]), r["created_at"]),
                )

        cur.execute("DELETE FROM positions")
        for r in (payload.get("positions") or []):
            cur.execute(
                """INSERT INTO positions
                (player, code, stock_name, qty, avg_price, entry_date, highest_price, stop_loss, target_price, holding_period, ai_comment, pullback_price)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    r["player"], r["code"], r["stock_name"], int(r["qty"]), float(r["avg_price"]),
                    r["entry_date"], float(r["highest_price"]), float(r.get("stop_loss") or 0),
                    float(r.get("target_price") or 0), str(r.get("holding_period") or ""), str(r.get("ai_comment") or ""),
                    float(r.get("pullback_price") or 0),
                ),
            )

        cur.execute("DELETE FROM trades")
        for r in (payload.get("trades") or []):
            cur.execute(
                """INSERT INTO trades
                (id, player, trade_date, trade_time, code, stock_name, side, qty, price, amount, fee,
                 realized_pnl, realized_pct, reason, caution, signals_json,
                 stop_loss, target_price, holding_period, rr_ratio, rival_comment)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    r.get("id"), r["player"], r["trade_date"], r["trade_time"], r["code"], r["stock_name"],
                    r["side"], int(r["qty"]), float(r["price"]), float(r["amount"]), float(r.get("fee") or 0),
                    float(r.get("realized_pnl") or 0), float(r.get("realized_pct") or 0),
                    str(r.get("reason") or ""), str(r.get("caution") or ""), str(r.get("signals_json") or "[]"),
                    float(r.get("stop_loss") or 0), float(r.get("target_price") or 0),
                    str(r.get("holding_period") or ""), float(r.get("rr_ratio") or 0),
                    str(r.get("rival_comment") or ""),
                ),
            )

        cur.execute("DELETE FROM pending_orders")
        for r in (payload.get("pending_orders") or []):
            cur.execute(
                """INSERT INTO pending_orders
                (id, player, code, stock_name, limit_price, qty, amount, stop_loss, target_price,
                 holding_period, rr_ratio, reason, caution, signals_json,
                 created_date, created_time, expires_date, status, filled_date, filled_price, ai_comment)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    r.get("id"), r["player"], r["code"], r["stock_name"], float(r["limit_price"]),
                    int(r["qty"]), float(r["amount"]), float(r.get("stop_loss") or 0),
                    float(r.get("target_price") or 0), str(r.get("holding_period") or ""),
                    float(r.get("rr_ratio") or 0), str(r.get("reason") or ""), str(r.get("caution") or ""),
                    str(r.get("signals_json") or "[]"), r["created_date"], r["created_time"],
                    r["expires_date"], r.get("status", "PENDING"), str(r.get("filled_date") or ""),
                    float(r.get("filled_price") or 0), str(r.get("ai_comment") or ""),
                ),
            )

        cur.execute("DELETE FROM daily_snapshots")
        for r in (payload.get("daily_snapshots") or []):
            cur.execute(
                """INSERT INTO daily_snapshots
                (snap_date, player, cash, stock_value, total_equity, return_pct, trades_today, holdings_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    r["snap_date"], r["player"], float(r["cash"]), float(r["stock_value"]),
                    float(r["total_equity"]), float(r["return_pct"]), int(r["trades_today"]), int(r["holdings_count"]),
                ),
            )

        for r in (payload.get("custom_universe") or []):
            cur.execute(
                """INSERT OR REPLACE INTO universe
                (code, name, market, sector, revenue_eok, is_active, note, per, pbr, sector_per, val_date)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    r["code"], r["name"], r["market"], r["sector"], float(r["revenue_eok"]),
                    int(r.get("is_active", 1)), str(r.get("note") or ""),
                    float(r.get("per") or 0), float(r.get("pbr") or 0),
                    float(r.get("sector_per") or 0), str(r.get("val_date") or ""),
                ),
            )

        for r in (payload.get("settings") or []):
            cur.execute("INSERT OR REPLACE INTO settings (key, value) VALUES (?, ?)", (r["key"], str(r["value"])))

        if payload.get("last_mutation_at"):
            cur.execute("INSERT OR REPLACE INTO settings (key, value) VALUES ('last_mutation_at', ?)", (str(payload["last_mutation_at"]),))

        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
    return True
