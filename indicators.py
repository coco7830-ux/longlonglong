import numpy as np
import pandas as pd


def _safe_float(val, default=0.0):
    try:
        if isinstance(val, pd.Series):
            if val.empty:
                return default
            val = val.iloc[-1]
        if val is None or (isinstance(val, (float, np.floating)) and (np.isnan(val) or np.isinf(val))):
            return default
        f = float(val)
        return default if (np.isnan(f) or np.isinf(f)) else f
    except Exception:
        return default


def _round_krx_tick(price):
    p = float(price)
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


def _to_pseudo_utc_ts(dt):
    """Converts naive KST Timestamp to integer Unix seconds so Lightweight Charts displays KST wall clock."""
    ts = pd.Timestamp(dt)
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return int((ts - pd.Timestamp("1970-01-01")).total_seconds())


def normalize_sector_group(sector):
    s = (sector or "").strip()
    if any(k in s for k in ("반도체", "파운드리", "전자부품", "디스플레이")):
        return "반도체·IT부품"
    if any(k in s for k in ("조선", "해운")):
        return "조선·해운"
    if any(k in s for k in ("방산", "우주", "항공")):
        return "방산·우주항공"
    if any(k in s for k in ("전력", "원자력", "전선", "에너지", "태양광")):
        return "전력·원전·에너지"
    if any(k in s for k in ("바이오", "제약", "의료기기", "헬스")):
        return "바이오·헬스케어"
    if any(k in s for k in ("화장품", "뷰티")):
        return "화장품·뷰티"
    if any(k in s for k in ("자동차", "타이어", "모빌리티", "차량", "물류")):
        return "자동차·모빌리티"
    if any(k in s for k in ("2차전지", "배터리", "화학", "정유")):
        return "2차전지·화학"
    if any(k in s for k in ("금융", "증권", "보험", "은행", "핀테크")):
        return "금융·증권·보험"
    if any(k in s for k in ("인터넷", "게임", "엔터", "플랫폼", "클라우드", "보안")):
        return "IT·콘텐츠·엔터"
    if any(k in s for k in ("식품", "유통", "소비")):
        return "식품·소비재"
    if any(k in s for k in ("철강", "비철", "건설")):
        return "철강·건설·소재"
    return s or "기타"


def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def calc_macd(series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    hist = macd - sig
    return macd, sig, hist


def calc_atr(df, period=14):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def calc_dmi(df, period=14):
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0), up_move, 0.0),
        index=df.index,
        dtype=float,
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0), down_move, 0.0),
        index=df.index,
        dtype=float,
    )

    atr = calc_atr(df, period).replace(0, np.nan)
    plus_dm_sm = plus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    minus_dm_sm = minus_dm.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    pdi = (100.0 * plus_dm_sm / atr).fillna(0.0).clip(0.0, 100.0)
    mdi = (100.0 * minus_dm_sm / atr).fillna(0.0).clip(0.0, 100.0)
    dx = (100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).fillna(0.0)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().fillna(0.0)
    return pdi, mdi, adx


def calc_obv(df):
    direction = np.sign(df["close"].diff().fillna(0.0))
    return (direction * df["volume"]).cumsum()


def calc_ttm_squeeze(df, bb_len=20, bb_mult=2.0, kc_len=20, kc_mult=1.5):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    bb_mid = close.rolling(bb_len).mean()
    bb_std = close.rolling(bb_len).std(ddof=0)
    bb_up = bb_mid + bb_mult * bb_std
    bb_dn = bb_mid - bb_mult * bb_std

    # v16.6 Unified TTM Squeeze Midline (SMA 20 — matches classic John Carter / LazyBear TTM Squeeze
    # so strong uptrends like SK Hynix don't suffer EMA-vs-SMA divergence breaking valid squeezes!)
    kc_mid = bb_mid
    atr_kc = calc_atr(df, kc_len)
    kc_up = kc_mid + kc_mult * atr_kc
    kc_dn = kc_mid - kc_mult * atr_kc

    squeeze_on = (bb_up < kc_up) & (bb_dn > kc_dn)

    donch_mid = (high.rolling(kc_len).max() + low.rolling(kc_len).min()) / 2.0
    delta = close - ((donch_mid + bb_mid) / 2.0)

    # v14.0 Pure-NumPy Vectorized Linear Regression Endpoint (~50x faster than rolling.apply!)
    n = kc_len
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    denom = np.sum((x - x_mean) ** 2)
    weights = (1.0 / n) + ((n - 1 - x_mean) * (x - x_mean) / denom)

    arr_d = delta.to_numpy(dtype=float)
    if len(arr_d) >= n:
        nan_mask = np.isnan(arr_d)
        clean_d = np.where(nan_mask, 0.0, arr_d)
        conv = np.convolve(clean_d, weights[::-1], mode="valid")
        nan_cnt = np.convolve(nan_mask.astype(np.int32), np.ones(n, dtype=np.int32), mode="valid")
        conv = np.where(nan_cnt > 0, 0.0, conv)
        out_mom = np.zeros(len(arr_d), dtype=float)
        out_mom[n - 1:] = conv
        sq_mom = pd.Series(out_mom, index=df.index)
    else:
        sq_mom = pd.Series(0.0, index=df.index)
    return bb_up, bb_dn, kc_up, kc_dn, squeeze_on.fillna(False), sq_mom


def calc_ichimoku(df):
    """
    Korean HTS / Toss Securities / TradingView Standard Ichimoku (9, 26, 52):
    - Current bar counts as bar 1 of 26 -> Senkou Span A & B shift forward by 25 bars!
    """
    tenkan = (df["high"].rolling(9).max() + df["low"].rolling(9).min()) / 2.0
    kijun = (df["high"].rolling(26).max() + df["low"].rolling(26).min()) / 2.0
    span_a_raw = (tenkan + kijun) / 2.0
    span_b_raw = (df["high"].rolling(52).max() + df["low"].rolling(52).min()) / 2.0
    span_a = span_a_raw.shift(25)
    span_b = span_b_raw.shift(25)
    return tenkan, kijun, span_a, span_b, span_a_raw, span_b_raw


def calc_anchored_vwap(df, lookback=120):
    if len(df) < 20:
        return pd.Series(index=df.index, dtype=float), None
    sub = df.iloc[-min(len(df), lookback):]
    anchor_idx = sub["low"].idxmin()
    anchor_pos = df.index.get_loc(anchor_idx)
    sliced = df.iloc[anchor_pos:]
    typical = (sliced["high"] + sliced["low"] + sliced["close"]) / 3.0
    vol = sliced["volume"].replace(0, np.nan).fillna(1.0)
    avwap_part = (typical * vol).cumsum() / vol.cumsum()
    avwap = pd.Series(np.nan, index=df.index, dtype=float)
    avwap.loc[avwap_part.index] = avwap_part
    return avwap, anchor_idx


def resample_weekly(df):
    if df.empty:
        return df
    w = df.resample("W-FRI").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    ).dropna(subset=["close"])
    return w


def estimate_holding_period(signals, weekly_ctx=None):
    keys = {s["key"] for s in (signals or [])}
    long_keys = {
        "W200_SUPPORT", "CUP_HANDLE", "INV_HNS", "WMACD_DEEP_GC",
        "WRSI_OVERSOLD", "WEEKLY_SQUEEZE", "WEEKLY_BASE", "WEEKLY_CLOUD",
        "MA120_200_DOUBLE_UP",
    }
    short_keys = {"RSI2_PULLBACK"}
    swing_keys = {
        "VCP", "TTM_SQUEEZE", "ICHIMOKU_CLOUD", "RECTANGLE_RETEST",
        "STAGE2_HIGH", "HIGH_TIGHT_FLAG", "EPISODIC_PIVOT",
        "POCKET_PIVOT", "OBV_BREAKOUT", "AVWAP_SUPPORT", "DOUBLE_BOTTOM",
        "FOREIGN_BUY", "FOREIGN_INST_DOUBLE", "DMI_TREND_GC", "RS_LEADER",
        "MA240_120_200_UP",
    }
    if keys & long_keys or (weekly_ctx and weekly_ctx.get("regime") == "SQUEEZE_BASE"):
        return "중장기 스윙 (1~3개월)"
    if keys & short_keys and not (keys & swing_keys):
        return "단기 스윙 (3~10 거래일)"
    if keys & swing_keys:
        return "중기 스윙 (2~6주)"
    return "중기 스윙 (2~4주)"


SIGNAL_META = {
    # S급 초희귀 · 초고승률 (rarity_rank 85~100 -> 신호·수급 칸 최우선 맨 앞 배치!)
    "CUP_HANDLE":          {"label": "Cup & Handle 돌파",             "short": "🏆컵앤핸들",         "win_rate": "85~95%", "pat_pts": 16, "rarity_rank": 98, "cat": "패턴",       "imminent": True},
    "INV_HNS":             {"label": "역헤드앤숄더 (주봉/일봉)",       "short": "🏆역헤드앤숄더",     "win_rate": "80~90%", "pat_pts": 16, "rarity_rank": 96, "cat": "패턴",       "imminent": True},
    "HIGH_TIGHT_FLAG":     {"label": "High Tight Flag",               "short": "🏆HTF돌파",          "win_rate": "80~90%", "pat_pts": 16, "rarity_rank": 95, "cat": "패턴",       "imminent": True},
    "DOUBLE_BOTTOM":       {"label": "이중바닥 + 언더컷",             "short": "💎이중바닥언더컷",   "win_rate": "80~90%", "pat_pts": 15, "rarity_rank": 93, "cat": "패턴",       "imminent": True},
    "BOTTOM_DIV":          {"label": "최근 강세 다이버전스 바닥",      "short": "💎바닥다이버전스",   "win_rate": "68~76%", "pat_pts": 13, "rarity_rank": 74, "cat": "바닥반전",   "imminent": True},
    "MA120_200_DOUBLE_UP": {"label": "일봉 120·200선 이중상승돌파",    "short": "🔥120·200이중돌파",  "win_rate": "75~88%", "pat_pts": 15, "rarity_rank": 91, "cat": "장기이평돌파", "imminent": True},
    "W200_SUPPORT":        {"label": "200주 이동평균선 지지",          "short": "🛡️200주선지지",     "win_rate": "70~85%", "pat_pts": 14, "rarity_rank": 89, "cat": "장기지지",   "imminent": True},
    "RSI2_PULLBACK":       {"label": "200일선 위 RSI(2) 과매도",       "short": "⚡RSI(2)과매도",     "win_rate": "75~85%", "pat_pts": 13, "rarity_rank": 86, "cat": "평균회귀",   "imminent": True},

    # A급 고승률 돌파 · 패턴 (rarity_rank 70~84)
    "MA240_120_200_UP":    {"label": "240분봉 120·200선 이중돌파",     "short": "⚡240분120·200돌파", "win_rate": "72~84%", "pat_pts": 13, "rarity_rank": 83, "cat": "240분돌파",  "imminent": True},
    "VCP":                 {"label": "VCP (변동성 축소 패턴)",         "short": "🎯VCP돌파임박",      "win_rate": "65~80%", "pat_pts": 14, "rarity_rank": 81, "cat": "패턴",       "imminent": True},
    "EPISODIC_PIVOT":      {"label": "어닝/재료 갭상승(EP)",           "short": "⚡EP갭상승",         "win_rate": "65~80%", "pat_pts": 14, "rarity_rank": 79, "cat": "이벤트",     "imminent": True},
    "WMACD_DEEP_GC":       {"label": "주봉 MACD 0선 아래 골든크로스",  "short": "🌊주봉MACD골든",     "win_rate": "65~80%", "pat_pts": 12, "rarity_rank": 77, "cat": "주봉모멘텀", "imminent": True},
    "TTM_SQUEEZE":         {"label": "일봉 TTM Squeeze 🚀상방돌파",    "short": "🚀스퀴즈돌파",       "win_rate": "65~78%", "pat_pts": 14, "rarity_rank": 76, "cat": "변동성",     "imminent": True},
    "FOREIGN_INST_DOUBLE": {"label": "외국인+기관 양매수",             "short": "🌐외인+기관양매수",  "win_rate": "70~85%", "pat_pts": 0,  "rarity_rank": 74, "cat": "외국인수급", "imminent": False},

    # B급 일반 · 보조 신호 (rarity_rank 40~69 -> 희귀 신호 뒤쪽에 배치)
    "WEEKLY_SQUEEZE":      {"label": "주봉 TTM 스퀴즈 (응축/돌파)",    "short": "🟧주봉스퀴즈",       "win_rate": "70~85%", "pat_pts": 13, "rarity_rank": 68, "cat": "주봉변동성", "imminent": True},
    "WRSI_OVERSOLD":       {"label": "주봉 RSI 30 이하 과매도",        "short": "🟢주봉과매도",       "win_rate": "60~75%", "pat_pts": 10, "rarity_rank": 66, "cat": "주봉모멘텀", "imminent": False},
    "WEEKLY_CLOUD":        {"label": "주봉 일목 구름대 안착 돌파",     "short": "☁️주봉구름안착",     "win_rate": "65~78%", "pat_pts": 11, "rarity_rank": 65, "cat": "주봉추세",   "imminent": True},
    "OBV_BREAKOUT":        {"label": "OBV 신고가 돌파 · 매집",         "short": "📦OBV신고가",        "win_rate": "68~78%", "pat_pts": 8,  "rarity_rank": 64, "cat": "수급",       "imminent": False},
    "RECTANGLE_RETEST":    {"label": "장기 박스권 돌파 후 리테스트",   "short": "📐박스리테스트",     "win_rate": "55~70%", "pat_pts": 12, "rarity_rank": 62, "cat": "패턴",       "imminent": True},
    "POCKET_PIVOT":        {"label": "포켓 피벗 (기관매집)",           "short": "💥포켓피벗",         "win_rate": "60~75%", "pat_pts": 12, "rarity_rank": 60, "cat": "수급",       "imminent": True},
    "ICHIMOKU_CLOUD":      {"label": "일봉 구름대 돌파 후 안착",       "short": "☁️일봉구름돌파",     "win_rate": "55~70%", "pat_pts": 12, "rarity_rank": 58, "cat": "추세",       "imminent": True},
    "AVWAP_SUPPORT":       {"label": "Anchored VWAP 돌파 지지",        "short": "📍AVWAP지지",        "win_rate": "60~75%", "pat_pts": 10, "rarity_rank": 54, "cat": "수급",       "imminent": True},
    "FOREIGN_BUY":         {"label": "외국인 연속/강한 순매수",        "short": "🌐외인매수",         "win_rate": "65~80%", "pat_pts": 0,  "rarity_rank": 52, "cat": "외국인수급", "imminent": False},
    "DMI_TREND_GC":        {"label": "DMI 강세 (+DI>-DI · ADX↑)",     "short": "📊DMI강세",          "win_rate": "72~84%", "pat_pts": 8,  "rarity_rank": 50, "cat": "DMI추세",    "imminent": False},
    "RS_LEADER":           {"label": "코스피 대비 상대강도(RS) 주도주", "short": "⚡RS주도주",         "win_rate": "70~82%", "pat_pts": 8,  "rarity_rank": 48, "cat": "상대강도",   "imminent": False},
    "STAGE2_HIGH":         {"label": "Stage 2 + 52주 신고가 근처",     "short": "🏔️Stage2",          "win_rate": "55~70%", "pat_pts": 6,  "rarity_rank": 44, "cat": "추세",       "imminent": False},
    "WEEKLY_BASE":         {"label": "주봉 장기 횡보 박스 응축",       "short": "📦주봉횡보응축",     "win_rate": "62~75%", "pat_pts": 9,  "rarity_rank": 40, "cat": "주봉패턴",   "imminent": False},
}


def analyze_dmi_dynamics(pdi_s, mdi_s, adx_s, weekly_healthy=False):
    """
    v13.0 미래지향적 DMI(14,14) 동향 분석기 (0~6점 스케일):
    - '데드크로스 직전(고점 꺾임)' = 앞으로 하락할 위험이 가장 큼 → 0점 + 진입 보류!
    - '데드크로스 이미 지난 후(주봉 긍정 유지)' = 이미 조정 반영됨 → 0점 폭락 금지, 미래 반등/눌림 관점으로 3~5점 평가!
    - '매도세 둔화(-DI 꺾임 + +DI 반등)' = 미래 반등 선행 신호 → 5점!
    """
    n = len(pdi_s)
    if n < 8:
        return {
            "state": "neutral", "pts": 3, "penalty": 0, "cap": None,
            "is_bull": False, "is_bear": False, "is_imminent_dc": False,
            "is_dead_cross": False, "is_post_dc_pullback": False,
            "pdi": 0.0, "mdi": 0.0, "adx": 0.0, "spread": 0.0, "spread_chg_3d": 0.0,
            "status": "⚪ DMI 계산 대기", "badge": "", "reason": "",
        }

    pdi = _safe_float(pdi_s.iloc[-1], 0.0)
    mdi = _safe_float(mdi_s.iloc[-1], 0.0)
    adx = _safe_float(adx_s.iloc[-1], 0.0)

    pdi_1 = _safe_float(pdi_s.iloc[-2], pdi)
    mdi_1 = _safe_float(mdi_s.iloc[-2], mdi)
    adx_1 = _safe_float(adx_s.iloc[-2], adx)

    pdi_3 = _safe_float(pdi_s.iloc[-4], pdi)
    mdi_3 = _safe_float(mdi_s.iloc[-4], mdi)
    adx_3 = _safe_float(adx_s.iloc[-4], adx)

    pdi_5 = _safe_float(pdi_s.iloc[-6], pdi)
    mdi_5 = _safe_float(mdi_s.iloc[-6], mdi)

    spread_now = pdi - mdi
    spread_1d = pdi_1 - mdi_1
    spread_3d = pdi_3 - mdi_3
    spread_5d = pdi_5 - mdi_5

    pdi_falling = bool((pdi < pdi_1) and (pdi <= pdi_3 - 0.8 or pdi <= pdi_5 - 1.5))
    mdi_rising = bool((mdi > mdi_1) and (mdi >= mdi_3 + 0.6 or mdi >= mdi_5 + 1.2))
    spread_shrinking = bool((spread_now < spread_1d) and (spread_now <= spread_3d - 1.8 or spread_now <= spread_5d - 3.0))

    # Find how many days ago the latest Dead Cross occurred (within last 10 trading days)
    dc_days_ago = None
    for back in range(0, min(10, n - 2)):
        idx = -1 - back
        if _safe_float(pdi_s.iloc[idx - 1]) >= _safe_float(mdi_s.iloc[idx - 1]) and _safe_float(pdi_s.iloc[idx]) < _safe_float(mdi_s.iloc[idx]):
            dc_days_ago = back
            break

    recent_gc = any(
        (_safe_float(pdi_s.iloc[k - 1]) <= _safe_float(mdi_s.iloc[k - 1]))
        and (_safe_float(pdi_s.iloc[k]) > _safe_float(mdi_s.iloc[k]))
        for k in range(-5, 0)
    )

    def _mk(state, pts, is_bull, is_bear, is_imm, is_dc, is_post, status, badge="", reason="", cap=None):
        return {
            "state": state, "pts": int(pts), "penalty": 0, "cap": cap,
            "is_bull": is_bull, "is_bear": is_bear, "is_imminent_dc": is_imm,
            "is_dead_cross": is_dc, "is_post_dc_pullback": is_post,
            "pdi": round(pdi, 1), "mdi": round(mdi, 1), "adx": round(adx, 1),
            "spread": round(spread_now, 1), "spread_chg_3d": round(spread_now - spread_3d, 1),
            "status": status, "badge": badge, "reason": reason,
        }

    # 1) ⚠️ 고점권 DMI 데드크로스 임박! (+DI가 아직 미세 우위지만 급락 & -DI 급등하며 교차 직전 -> 미래 하락 위험 최상)
    is_imminent_dc = bool(
        (0.0 <= spread_now <= 4.5 and pdi_falling and mdi_rising and spread_shrinking)
        or (0.0 <= spread_now <= 2.5 and spread_now < spread_1d and spread_now <= spread_3d - 1.5 and (pdi < pdi_3 or mdi > mdi_3))
    )
    if is_imminent_dc:
        return _mk(
            "imminent_dc", 0, False, False, True, False, False,
            f"⚠️ DMI 데드크로스 임박 (+DI {pdi:.1f}↓ / -DI {mdi:.1f}↑, 격차 {spread_now:+.1f})",
            badge="⚠️DMI데드임박",
            reason=f"DMI 데드크로스 직전 (+DI {pdi_3:.1f}→{pdi:.1f}, -DI {mdi_3:.1f}→{mdi:.1f}) — 추격 매수 위험",
            cap=56,
        )

    # 2) 🟢 데드크로스 이후 매도세 둔화 · 반등 시도 (-DI 고점 꺾임 + +DI 고개 듦 -> 미래 긍정!)
    if pdi < mdi and (mdi < mdi_1 and mdi <= mdi_3 - 0.8) and (pdi > pdi_1 or pdi >= pdi_3 + 0.4):
        return _mk(
            "bear_turning", 5, False, False, False, False, bool(weekly_healthy),
            f"🟢 DMI 매도세 둔화·반전시도 (+DI {pdi:.1f}↑ / -DI {mdi:.1f}↓, ADX {adx:.1f})",
            badge="🔄매도세둔화" if weekly_healthy else "",
            reason="",
        )

    # 3) 데드크로스 발생 직후(0~1일차) & 매도 가속(-DI 상승 중) -> 단기 하락 진행 중 (관망 필요)
    if pdi < mdi and dc_days_ago is not None and dc_days_ago <= 1 and mdi > mdi_1:
        if weekly_healthy:
            return _mk(
                "dead_cross_fresh", 2, False, False, False, True, True,
                f"🟡 일봉 DMI 데드초기 · 주봉긍정 (+DI {pdi:.1f} / -DI {mdi:.1f}, 눌림 관찰)",
                badge="🔄눌림조정",
                reason="일봉 DMI 데드크로스 직후 — 주봉은 긍정이나 단기 진정 확인 필요",
                cap=62,
            )
        return _mk(
            "dead_cross_fresh", 0, False, True, False, True, False,
            f"💀 DMI 데드크로스 발생 (-DI {mdi:.1f} > +DI {pdi:.1f}, ADX {adx:.1f})",
            badge="💀DMI데드크로스",
            reason=f"DMI 데드크로스 직후 매도 가속 (-DI {mdi:.1f} > +DI {pdi:.1f})",
            cap=56,
        )

    # 4) 데드크로스 이미 지난 후 (2일+ 경과) & 주봉 긍정 유지 -> 0점 폭락 절대 금지! 미래 눌림 관찰 구간!
    if pdi < mdi and weekly_healthy and (mdi <= mdi_1 + 1.2) and (mdi - pdi <= 14.0):
        return _mk(
            "post_dc_pullback", 3, False, False, False, False, True,
            f"🔄 일봉 DMI 조정(주봉긍정) (+DI {pdi:.1f} / -DI {mdi:.1f}, ADX {adx:.1f})",
            badge="🔄눌림(주봉긍정)",
            reason="",
        )

    # 5) 🔴 DMI 하락 추세 (-DI > +DI 지속, 주봉도 약세이거나 -DI 급증)
    if pdi < mdi:
        strong_bear = bool((mdi - pdi >= 6.0) and adx >= 24.0 and mdi >= mdi_1)
        return _mk(
            "bear_trend", 0 if strong_bear else 2, False, True, False, False, False,
            f"🔴 DMI 하락 우위 (-DI {mdi:.1f} > +DI {pdi:.1f}, ADX {adx:.1f})",
            badge="📉DMI약세" if strong_bear else "",
            reason=f"DMI 하락 추세 (-DI {mdi:.1f} > +DI {pdi:.1f}, ADX {adx:.1f})" if strong_bear else "",
        )

    # 6) 🔥 DMI 골든크로스
    if recent_gc and spread_now >= spread_3d + 1.0 and pdi >= pdi_1 - 0.5:
        return _mk(
            "golden_cross", 6, True, False, False, False, False,
            f"🔥 DMI 골든크로스 (+DI {pdi:.1f} > -DI {mdi:.1f}, ADX {adx:.1f})",
        )

    # 7) 🟡 +DI 꺾임 · 탄력 둔화
    if pdi_falling and (mdi_rising or adx < adx_3 - 1.2):
        return _mk(
            "weakening_bull", 3, False, False, False, False, False,
            f"🟡 DMI 탄력 둔화 (+DI {pdi:.1f}↓ / -DI {mdi:.1f}, ADX {adx:.1f})",
            reason=f"DMI 매수 탄력 둔화 (+DI {pdi_3:.1f}→{pdi:.1f})",
        )

    # 8) 🟢 DMI 강세 확산
    if spread_now >= 4.0 and adx >= 18.0:
        return _mk(
            "strong_bull", 6 if adx >= adx_1 - 0.5 else 5, True, False, False, False, False,
            f"🟢 DMI 강세 확산 (+DI {pdi:.1f} > -DI {mdi:.1f}, ADX {adx:.1f})",
        )

    # 9) 🟢 DMI 완만 매수 우위
    return _mk(
        "mild_bull", 5, True, False, False, False, False,
        f"🟢 DMI 매수 우위 (+DI {pdi:.1f} > -DI {mdi:.1f}, ADX {adx:.1f})",
    )


def analyze_valuation_and_overheat(df, sector, valuation=None, pre_vals=None):
    """
    v13.0 핵심 신설: 밸류에이션(PER·PBR·업종PER) + 급등 과열/낙폭 안전성 (총 20점 = 밸류 10 + 과열안전 10).
    - 안랩처럼 PER/PBR 대비 과도하게 급등해 떨어질 확률이 높은 무서운 차트를 정확히 걸러냅니다!
    - 삼성전자처럼 합리적 PER/PBR에 과열이 식은 우량주는 높은 안전성 점수를 받습니다!
    """
    close = df["close"]
    cur_c = _safe_float(close.iloc[-1], 0.0)

    def _ret(n):
        if len(close) <= n:
            return 0.0
        p0 = _safe_float(close.iloc[-1 - n], 0.0)
        return ((cur_c - p0) / p0 * 100.0) if p0 > 0 else 0.0

    ret_5d = _ret(5)
    ret_20d = _ret(20)
    ret_60d = _ret(60)
    ret_120d = _ret(120)

    if pre_vals:
        ma20, ma60, ma120, ma200, cur_rsi14 = pre_vals
    else:
        ma20 = _safe_float(close.rolling(20).mean().iloc[-1], cur_c)
        ma60 = _safe_float(close.rolling(60).mean().iloc[-1], cur_c)
        ma120 = _safe_float(close.rolling(120).mean().iloc[-1], cur_c)
        ma200 = _safe_float(close.rolling(200).mean().iloc[-1], cur_c) if len(close) >= 200 else ma120
        cur_rsi14 = _safe_float(calc_rsi(close, 14).iloc[-1], 50.0)

    disp20 = (cur_c - ma20) / ma20 * 100.0 if ma20 > 0 else 0.0
    disp60 = (cur_c - ma60) / ma60 * 100.0 if ma60 > 0 else 0.0
    disp120 = (cur_c - ma120) / ma120 * 100.0 if ma120 > 0 else 0.0
    disp200 = (cur_c - ma200) / ma200 * 100.0 if ma200 > 0 else 0.0

    lo_52w = _safe_float(df["low"].iloc[-min(len(df), 250):].min(), cur_c)
    from_52w_low = (cur_c - lo_52w) / lo_52w * 100.0 if lo_52w > 0 else 0.0

    # ---------------------------------------------------------
    # A. 펀더멘털 밸류에이션 안전성 (0~10점: PER 5 + PBR 5)
    # ---------------------------------------------------------
    sec_str = str(sector or "")
    is_growth_sec = any(k in sec_str for k in ("바이오", "제약", "의료기기", "뷰티", "화장품", "SW", "보안", "게임", "엔터", "반도체장비", "인터넷", "AI"))

    val = valuation or {}
    has_val = bool(val.get("available"))
    per = float(val.get("per") or 0.0)
    pbr = float(val.get("pbr") or 0.0)
    sec_per = float(val.get("sector_per") or 0.0)
    per_ratio = round(per / sec_per, 2) if (per > 0 and sec_per > 0) else 0.0

    if not has_val:
        val_pts = 5
        val_grade = "unknown"
        val_text = "PER/PBR 미조회(중립)"
    else:
        # PER Score (0~5)
        if per <= 0:
            per_pts = 2 if is_growth_sec else 1
        else:
            # Consider both absolute PER and relative PER vs sector
            eff_abs_hi = 60.0 if is_growth_sec else 40.0
            eff_abs_mid = 38.0 if is_growth_sec else 24.0
            eff_abs_low = 18.0 if is_growth_sec else 12.0

            if per <= eff_abs_low or (per_ratio > 0 and per_ratio <= 0.75 and per <= eff_abs_mid):
                per_pts = 5
            elif per <= eff_abs_mid or (per_ratio > 0 and per_ratio <= 1.15 and per <= eff_abs_hi):
                per_pts = 4
            elif per <= eff_abs_hi and (per_ratio == 0 or per_ratio <= 1.75):
                per_pts = 2
            elif per <= (eff_abs_hi * 1.45) and (per_ratio == 0 or per_ratio <= 2.3):
                per_pts = 1
            else:
                per_pts = 0

        # PBR Score (0~5)
        pbr_mult = 1.35 if is_growth_sec else 1.0
        if pbr <= 0:
            pbr_pts = 2
        elif pbr <= 1.2 * pbr_mult:
            pbr_pts = 5
        elif pbr <= 2.2 * pbr_mult:
            pbr_pts = 4
        elif pbr <= 3.3 * pbr_mult:
            pbr_pts = 2
        elif pbr <= 4.6 * pbr_mult:
            pbr_pts = 1
        else:
            pbr_pts = 0

        val_pts = min(10, per_pts + pbr_pts)
        per_str = f"PER {per:.1f}배" if per > 0 else "PER 적자"
        sec_str_s = f"(업종 {sec_per:.0f})" if sec_per > 0 else ""
        pbr_str = f"PBR {pbr:.2f}배" if pbr > 0 else ""
        val_text = f"{per_str}{sec_str_s} · {pbr_str}".strip(" ·")

        if val_pts >= 8:
            val_grade = "cheap"
        elif val_pts >= 5:
            val_grade = "fair"
        elif val_pts >= 3:
            val_grade = "rich"
        else:
            val_grade = "overvalued"

    # ---------------------------------------------------------
    # B. 급등 과열 · 낙폭 안전성 (0~10점: 안랩류 수직 급등 정밀 포착!)
    # ---------------------------------------------------------
    heat_risk = 0
    heat_reasons = []

    if ret_20d >= 35.0:
        heat_risk += 4
        heat_reasons.append(f"20일 +{ret_20d:.0f}% 폭등")
    elif ret_20d >= 22.0:
        heat_risk += 2
        heat_reasons.append(f"20일 +{ret_20d:.0f}% 급등")
    elif ret_20d >= 15.0:
        heat_risk += 1

    if ret_60d >= 65.0:
        heat_risk += 4
        heat_reasons.append(f"60일 +{ret_60d:.0f}% 수직상승")
    elif ret_60d >= 42.0:
        heat_risk += 2
        heat_reasons.append(f"60일 +{ret_60d:.0f}% 급상승")
    elif ret_60d >= 28.0:
        heat_risk += 1

    if disp120 >= 38.0:
        heat_risk += 3
        heat_reasons.append(f"120일선 이격 +{disp120:.0f}%")
    elif disp120 >= 24.0:
        heat_risk += 2
        heat_reasons.append(f"120일선 이격 +{disp120:.0f}%")
    elif disp120 >= 15.0:
        heat_risk += 1

    if disp60 >= 25.0:
        heat_risk += 2
    elif disp60 >= 16.0:
        heat_risk += 1

    if disp20 >= 12.0:
        heat_risk += 2
        heat_reasons.append(f"20일선 이격 +{disp20:.1f}%")
    elif disp20 >= 8.0:
        heat_risk += 1

    if cur_rsi14 >= 74.0:
        heat_risk += 2
        heat_reasons.append(f"RSI {cur_rsi14:.0f} 과매수")
    elif cur_rsi14 >= 68.0:
        heat_risk += 1

    if from_52w_low >= 120.0 and disp120 >= 25.0:
        heat_risk += 2

    overheat_pts = max(0, 10 - heat_risk)
    total_pts = val_pts + overheat_pts  # 0~20

    is_overvalued = bool(val_grade == "overvalued" or (has_val and val_pts <= 2))
    is_parabolic = bool(overheat_pts <= 2 or (ret_20d >= 30.0 and disp60 >= 18.0) or (ret_60d >= 60.0 and disp120 >= 30.0))
    # Bubble/Crash Risk: (Overvalued + Elevated Heat) OR (Extreme Parabolic Vertical Spike)
    is_crash_risk = bool(
        (is_overvalued and overheat_pts <= 5)
        or (val_pts <= 3 and overheat_pts <= 3)
        or (overheat_pts <= 1)
    )

    if is_crash_risk:
        risk_lbl = " · ".join(heat_reasons[:2]) if heat_reasons else f"60일 {ret_60d:+.0f}% / 이격 +{disp120:.0f}%"
        if is_overvalued:
            status = f"🌋 고평가·급등 낙폭 위험 ({val_text} / {risk_lbl})"
            badge = "🌋고평가·급등위험"
        else:
            status = f"🌋 단기 수직급등 과열 위험 ({risk_lbl})"
            badge = "🌋급등과열위험"
        cap = 50 if is_overvalued else 54
    elif is_overvalued:
        status = f"💸 밸류 고평가 주의 ({val_text})"
        badge = "💸고평가주의"
        cap = 62 if overheat_pts <= 7 else None
    elif overheat_pts <= 4:
        status = f"🔥 단기 급등 피로 ({' · '.join(heat_reasons[:2]) or f'20일 +{ret_20d:.0f}%'})"
        badge = "🔥과열주의"
        cap = 62
    elif total_pts >= 16:
        status = f"💎 저평가·비과열 안전 ({val_text})"
        badge = ""
        cap = None
    else:
        status = f"🟢 밸류·가격 적정 ({val_text})"
        badge = ""
        cap = None

    return {
        "available": has_val,
        "per": per,
        "pbr": pbr,
        "sector_per": sec_per,
        "per_ratio": per_ratio,
        "div_yield": float(val.get("div_yield") or 0.0),
        "val_pts": int(val_pts),
        "overheat_pts": int(overheat_pts),
        "total_pts": int(total_pts),
        "val_grade": val_grade,
        "val_text": val_text,
        "ret_20d": round(ret_20d, 1),
        "ret_60d": round(ret_60d, 1),
        "disp60": round(disp60, 1),
        "disp120": round(disp120, 1),
        "disp200": round(disp200, 1),
        "from_52w_low": round(from_52w_low, 1),
        "is_overvalued": is_overvalued,
        "is_parabolic": is_parabolic,
        "is_crash_risk": is_crash_risk,
        "cap": cap,
        "status": status,
        "badge": badge,
        "heat_reasons": heat_reasons,
    }

def analyze_liquidity(df, revenue_eok, is_coiling=False):
    """
    v12.0 거래대금 · 유동성 & 최근 거래량 활력도 정밀 분석기:
    - 20일 평균 거래대금 + 최근 5일 평균 거래대금 + 5일/20일 거래량 활력 비율 + 기업 체급(매출) 대비 유동성 점검.
    - 한국타이어앤테크놀로지처럼 체급 대비 거래가 한산하거나 거래량이 마른 종목의 유동성 리스크를 정확히 점수에 반영!
    """
    close = df["close"]
    vol = df["volume"]
    tv = close * vol

    avg_tv_20d = _safe_float(tv.iloc[-20:].mean(), 0.0)
    avg_tv_5d = _safe_float(tv.iloc[-5:].mean(), 0.0)
    today_tv = _safe_float(tv.iloc[-1], 0.0)

    avg_tv_20d_eok = round(avg_tv_20d / 1e8, 1)
    avg_tv_5d_eok = round(avg_tv_5d / 1e8, 1)
    today_tv_eok = round(today_tv / 1e8, 1)

    avg_vol_20d = _safe_float(vol.iloc[-20:].mean(), 1.0)
    avg_vol_5d = _safe_float(vol.iloc[-5:].mean(), 0.0)
    vol_5d_ratio = round(avg_vol_5d / avg_vol_20d, 2) if avg_vol_20d > 0 else 1.0
    today_vol_ratio = round(_safe_float(vol.iloc[-1], 0.0) / avg_vol_20d, 2) if avg_vol_20d > 0 else 1.0

    # Large-cap (매출 5조원 이상) expects higher turnover than mid-cap
    is_large_cap = float(revenue_eok or 0) >= 50000.0

    if avg_tv_20d_eok < 20.0:
        return {
            "grade": "blocked", "penalty": 20, "bonus": 0, "cap": 35,
            "avg_tv_20d_eok": avg_tv_20d_eok, "avg_tv_5d_eok": avg_tv_5d_eok, "today_tv_eok": today_tv_eok,
            "vol_5d_ratio": vol_5d_ratio, "today_vol_ratio": today_vol_ratio,
            "status": f"⛔ 초저유동성 (20일 {avg_tv_20d_eok:.0f}억)",
            "badge": f"⛔저유동({avg_tv_20d_eok:.0f}억)",
            "reason": f"일평균 거래대금 {avg_tv_20d_eok:.1f}억으로 최소 유동성(20억) 미달",
        }

    if avg_tv_20d_eok < 65.0 or avg_tv_5d_eok < 45.0:
        return {
            "grade": "low", "penalty": 10, "bonus": 0, "cap": 64,
            "avg_tv_20d_eok": avg_tv_20d_eok, "avg_tv_5d_eok": avg_tv_5d_eok, "today_tv_eok": today_tv_eok,
            "vol_5d_ratio": vol_5d_ratio, "today_vol_ratio": today_vol_ratio,
            "status": f"💧 저유동성 주의 (20일 {avg_tv_20d_eok:.0f}억 · 5일 {avg_tv_5d_eok:.0f}억)",
            "badge": f"💧저유동({avg_tv_20d_eok:.0f}억)",
            "reason": f"거래대금 부족 (20일 {avg_tv_20d_eok:.0f}억 / 최근 5일 {avg_tv_5d_eok:.0f}억) — 호가 얇고 추세 탄력 약화 위험",
        }

    if avg_tv_20d_eok < 160.0 or avg_tv_5d_eok < 110.0 or (is_large_cap and avg_tv_20d_eok < 220.0):
        dried = (vol_5d_ratio < 0.72) and (not is_coiling)
        pen = 8 if dried else 5
        extra = f", 최근 5일 거래량 {vol_5d_ratio*100:.0f}%로 위축" if dried else ""
        return {
            "grade": "thin", "penalty": pen, "bonus": 0, "cap": None,
            "avg_tv_20d_eok": avg_tv_20d_eok, "avg_tv_5d_eok": avg_tv_5d_eok, "today_tv_eok": today_tv_eok,
            "vol_5d_ratio": vol_5d_ratio, "today_vol_ratio": today_vol_ratio,
            "status": f"💧 거래 한산 (20일 {avg_tv_20d_eok:.0f}억 · 5일 {avg_tv_5d_eok:.0f}억)",
            "badge": f"💧한산({avg_tv_20d_eok:.0f}억)",
            "reason": f"유동성 다소 부족 (20일 {avg_tv_20d_eok:.0f}억 / 5일 {avg_tv_5d_eok:.0f}억{extra})",
        }

    if avg_tv_20d_eok < 450.0:
        dried = (vol_5d_ratio < 0.55) and (not is_coiling)
        pen = 3 if dried else 0
        return {
            "grade": "normal", "penalty": pen, "bonus": 0, "cap": None,
            "avg_tv_20d_eok": avg_tv_20d_eok, "avg_tv_5d_eok": avg_tv_5d_eok, "today_tv_eok": today_tv_eok,
            "vol_5d_ratio": vol_5d_ratio, "today_vol_ratio": today_vol_ratio,
            "status": f"⚪ 유동성 보통 (20일 {avg_tv_20d_eok:.0f}억)",
            "badge": "",
            "reason": f"최근 5일 거래량이 20일 평균의 {vol_5d_ratio*100:.0f}%로 다소 건조" if dried else "",
        }

    return {
        "grade": "rich", "penalty": 0, "bonus": 2, "cap": None,
        "avg_tv_20d_eok": avg_tv_20d_eok, "avg_tv_5d_eok": avg_tv_5d_eok, "today_tv_eok": today_tv_eok,
        "vol_5d_ratio": vol_5d_ratio, "today_vol_ratio": today_vol_ratio,
        "status": f"💧 유동성 풍부 (20일 {avg_tv_20d_eok:,.0f}억)",
        "badge": "",
        "reason": "",
    }


def analyze_240m_structure(df_240m, df_daily, pre_daily=None):
    """
    v12.1 240분봉 (토스 3봉/일 동기화) 단기 구조 & 120·200선 돌파/이탈 정밀 분석:
    - 실제 240분봉(NXT 통합 08/12/16시 또는 KRX 3봉 보정 09/11/13시)을 우선 사용.
    - 240분봉 미수신 시 일봉 40·67일선(3봉/일 기준 120·200봉 동치)으로 자동 환산.
    """
    use_real = bool(df_240m is not None and len(df_240m) >= 205)

    if use_real:
        src = df_240m.copy()
        close = src["close"]
        m120 = close.rolling(120).mean()
        m200 = close.rolling(200).mean()
        _, _, sa, sb, _, _ = calc_ichimoku(src)
        pdi_s, mdi_s, adx_s = calc_dmi(src, 14)
        hrs = src.index.hour
        has_nxt = bool(((hrs == 8) | (hrs >= 16)).any())
        source_lbl = "240분봉(통합3봉)" if has_nxt else "240분봉(토스3봉보정)"
        look = min(30, len(src) - 201)
    else:
        # v11.0 Toss 3 bars/day parity proxy: 120 bars / 3 = 40 trading days, 200 bars / 3 = 67 trading days
        if df_daily is None or len(df_daily) < 85:
            return {
                "available": False, "source": "대기", "score": 7, "severity": "neutral",
                "double_down": False, "double_up": False, "below_both": False, "above_both": False,
                "cloud_state": "neutral", "dmi_bull": False, "ma120": 0, "ma200": 0,
                "pdi": 0.0, "mdi": 0.0, "adx": 0.0, "penalty": 0, "cap": None,
                "status": "⚪ 240분봉 대기", "detail": "", "reasons": [],
            }
        src = df_daily
        close = src["close"]
        m120 = close.rolling(40).mean()
        m200 = close.rolling(67).mean()
        if pre_daily:
            sa, sb, pdi_s, mdi_s, adx_s = pre_daily
        else:
            _, _, sa, sb, _, _ = calc_ichimoku(src)
            pdi_s, mdi_s, adx_s = calc_dmi(src, 14)
        source_lbl = "240분환산(40·67일)"
        look = min(14, len(src) - 68)

    cur_c = _safe_float(close.iloc[-1])
    v120 = _safe_float(m120.iloc[-1], 0.0)
    v200 = _safe_float(m200.iloc[-1], 0.0)
    pdi = _safe_float(pdi_s.iloc[-1], 0.0)
    mdi = _safe_float(mdi_s.iloc[-1], 0.0)
    adx = _safe_float(adx_s.iloc[-1], 0.0)
    dmi_bull = bool(pdi > mdi)

    sa_v = _safe_float(sa.iloc[-1], 0.0)
    sb_v = _safe_float(sb.iloc[-1], 0.0)
    if sa_v > 0 and sb_v > 0:
        ct, cb = max(sa_v, sb_v), min(sa_v, sb_v)
        cloud_state = "above" if cur_c > ct else ("below" if cur_c < cb else "inside")
    else:
        cloud_state = "neutral"

    upper_now = max(v120, v200)
    lower_now = min(v120, v200)
    above_both = bool(v120 > 0 and v200 > 0 and cur_c > upper_now * 1.003)
    below_both = bool(v120 > 0 and v200 > 0 and cur_c < lower_now * 0.994)

    # Check recent 240m 120·200 double breakdown (아모레퍼시픽 핵심 케이스!)
    double_down = False
    double_up = False
    if look >= 2 and v120 > 0 and v200 > 0:
        if cur_c < lower_now * 0.994:
            for back in range(1, look + 1):
                cb_i = _safe_float(close.iloc[-1 - back])
                m1_i = _safe_float(m120.iloc[-1 - back], 0.0)
                m2_i = _safe_float(m200.iloc[-1 - back], 0.0)
                if m1_i > 0 and m2_i > 0 and cb_i > max(m1_i, m2_i) * 1.004:
                    double_down = True
                    break
        elif cur_c > upper_now * 1.006 and cur_c <= upper_now * 1.10:
            for back in range(1, look + 1):
                cb_i = _safe_float(close.iloc[-1 - back])
                m1_i = _safe_float(m120.iloc[-1 - back], 0.0)
                m2_i = _safe_float(m200.iloc[-1 - back], 0.0)
                if m1_i > 0 and m2_i > 0 and cb_i < min(m1_i, m2_i) * 0.995:
                    double_up = True
                    break

    # Score (0~15), Penalty, and Hard Cap!
    score = 0
    penalty = 0
    cap = None
    reasons = []

    if double_down:
        severity = "breakdown"
        score = 0
        penalty = 14
        cap = 52
        dist = (cur_c - lower_now) / lower_now * 100.0
        detail = f"{source_lbl} 120({v120:,.0f})·200({v200:,.0f})선 동시 하락돌파 ({dist:.1f}%)"
        status = f"💀 {source_lbl} 120·200 하락돌파"
        reasons.append(detail)
    elif below_both:
        severity = "breakdown" if (cloud_state == "below" or not dmi_bull) else "weak"
        score = 1 if severity == "breakdown" else 3
        penalty = 10 if severity == "breakdown" else 5
        cap = 54 if severity == "breakdown" else 62
        dist = (cur_c - lower_now) / lower_now * 100.0
        detail = f"{source_lbl} 120({v120:,.0f})·200({v200:,.0f})선 동시 하단 이탈 ({dist:.1f}%)"
        status = f"🔴 {source_lbl} 120·200 하단 이탈"
        reasons.append(detail)
    elif double_up:
        severity = "breakout"
        score = 15 if (cloud_state == "above" or dmi_bull) else 13
        dist = (cur_c - upper_now) / upper_now * 100.0
        detail = f"{source_lbl} 120({v120:,.0f})·200({v200:,.0f})선 동시 상승돌파 (+{dist:.1f}%)"
        status = f"🔥 {source_lbl} 120·200 상승돌파"
    elif above_both:
        severity = "healthy"
        score = 8
        if cloud_state == "above":
            score += 4
        elif cloud_state == "inside":
            score += 2
        if dmi_bull:
            score += 3
        score = min(15, score)
        detail = f"{source_lbl} 120·200선 위 정배열 유지 (+DI {pdi:.0f}/-DI {mdi:.0f})"
        status = f"🟢 {source_lbl} 120·200 위 건전"
    else:
        # Between 120 and 200 on 240m
        severity = "weak" if (cloud_state == "below" and not dmi_bull) else "neutral"
        score = 4 if severity == "weak" else 7
        if cloud_state == "above":
            score += 3
        if dmi_bull:
            score += 2
        score = min(12, score)
        if severity == "weak":
            penalty = 4
        detail = f"{source_lbl} 120·200선 혼조 (구름:{cloud_state}, +DI {pdi:.0f}/-DI {mdi:.0f})"
        status = f"🟡 {source_lbl} 120·200 혼조"

    return {
        "available": True,
        "is_real_240m": use_real,
        "source": source_lbl,
        "score": int(score),
        "severity": severity,
        "double_down": double_down,
        "double_up": double_up,
        "below_both": below_both,
        "above_both": above_both,
        "cloud_state": cloud_state,
        "dmi_bull": dmi_bull,
        "ma120": round(v120),
        "ma200": round(v200),
        "pdi": round(pdi, 1),
        "mdi": round(mdi, 1),
        "adx": round(adx, 1),
        "penalty": int(penalty),
        "cap": cap,
        "status": status,
        "detail": detail,
        "reasons": reasons,
    }


def analyze_daily_health(df, ma20, ma60, ma120, ma200, span_a, span_b, pdi_s, mdi_s, adx_s, dmi_info=None, weekly_healthy=False):
    """
    v13.0 미래지향적 일봉 타점 구조 (0~16점 = 구름 5 + 이평 5 + 미래지향 DMI 6):
    - 구름 아래 바닥 탐색이나 주봉 긍정 속 일봉 데드크로스 후 눌림은 0점으로 뭉개지 않음!
    """
    close = df["close"]
    cur_c = _safe_float(close.iloc[-1])
    prev_c = _safe_float(close.iloc[-2], cur_c) if len(close) >= 2 else cur_c
    c_5ago = _safe_float(close.iloc[-6], cur_c) if len(close) >= 6 else cur_c
    ret_5d = (cur_c - c_5ago) / c_5ago * 100.0 if c_5ago > 0 else 0.0

    m5 = _safe_float(close.rolling(5).mean().iloc[-1], cur_c)
    m20 = _safe_float(ma20.iloc[-1], cur_c)
    m20_prev5 = _safe_float(ma20.iloc[-6], m20) if len(ma20) >= 6 else m20
    m60 = _safe_float(ma60.iloc[-1], cur_c)
    m120 = _safe_float(ma120.iloc[-1], 0.0)
    m200 = _safe_float(ma200.iloc[-1], 0.0)

    ma20_rising = bool(m20 > m20_prev5 * 1.001)
    ma20_falling = bool(m20 < m20_prev5 * 0.998)
    above_m20 = bool(cur_c >= m20 * 0.998)
    above_m5 = bool(cur_c >= m5 * 0.998)

    if dmi_info is None:
        dmi_info = analyze_dmi_dynamics(pdi_s, mdi_s, adx_s, weekly_healthy=weekly_healthy)
    dmi_bull = dmi_info["is_bull"]
    dmi_bear = dmi_info["is_bear"]
    dmi_pts = min(6, dmi_info["pts"])  # 0~6

    # Cloud Points (0~5)
    sa_v, sb_v = _safe_float(span_a.iloc[-1], 0.0), _safe_float(span_b.iloc[-1], 0.0)
    cloud_pts, cloud_state, cloud_breakdown_recent, cloud_status = 3, "neutral", False, "구름대 계산 중"

    if sa_v > 0 and sb_v > 0:
        ct, cb = max(sa_v, sb_v), min(sa_v, sb_v)
        ctype = "양운" if sa_v >= sb_v else "음운"
        if cur_c > ct:
            cloud_state = "above"
            cloud_pts = 5 if (above_m20 or ret_5d >= 0) else 4
            cloud_status = f"일봉 구름 위 ({ctype}, +{(cur_c/ct-1)*100:.1f}%)"
        elif cur_c < cb:
            cloud_state = "below"
            cbot_s = pd.concat([span_a, span_b], axis=1).min(axis=1)
            if (close.iloc[-13:-1] >= cbot_s.iloc[-13:-1]).any():
                cloud_breakdown_recent = True
            stabilizing = bool((cur_c >= m5 or cur_c > prev_c) and ret_5d >= -1.5 and dmi_info["state"] in ("bear_turning", "post_dc_pullback", "golden_cross", "mild_bull", "strong_bull"))
            cloud_pts = 3 if stabilizing else (2 if not cloud_breakdown_recent else 0)
            tag_b = "바닥 탐색" if stabilizing else ("최근 이탈" if cloud_breakdown_recent else "하단 위치")
            cloud_status = f"구름 아래 {tag_b} ({ctype}, {(cur_c/cb-1)*100:.1f}%)"
        else:
            falling_into_cloud = bool((not above_m20 and ret_5d < -1.5) or (dmi_bear and cur_c < m5))
            if falling_into_cloud:
                cloud_state, cloud_pts = "in_falling", 2
                cloud_status = f"🟠 일봉 구름 하향 진입 ({ctype})"
            else:
                cloud_state, cloud_pts = "in_rising", 4
                cloud_status = f"🟡 일봉 구름 내부 지지/돌파시도 ({ctype})"

    # Daily MA Structure Points (0~5)
    ma_pts = 0
    if above_m20 and ma20_rising:
        ma_pts += 3
    elif above_m20:
        ma_pts += 2
    elif weekly_healthy and cur_c >= m60 * 0.985:
        ma_pts += 1  # Healthy pullback toward 60MA inside weekly uptrend
    if m200 > 0 and cur_c > m200:
        ma_pts += 2
    elif m120 > 0 and cur_c > m120:
        ma_pts += 1
    ma_pts = min(5, ma_pts)

    daily_score = min(16, cloud_pts + ma_pts + dmi_pts)

    actively_falling = bool(
        (cloud_state == "below" and cloud_breakdown_recent and dmi_bear and ret_5d < -1.5)
        or (cloud_state == "below" and dmi_bear and ret_5d < -2.5)
    )

    reasons = []
    if actively_falling:
        trend_state = "active_breakdown"
        reasons.append(f"일봉 구름 하단 이탈 하락 진행 중 ({(cur_c/cb-1)*100:.1f}%, 5일 {ret_5d:+.1f}%)")
        status = "🔴 일봉 구름 하단 급락"
    elif dmi_info["is_imminent_dc"]:
        trend_state = "dmi_warning"
        status = "⚠️ 일봉 DMI 데드임박"
    elif dmi_info["is_post_dc_pullback"]:
        trend_state = "post_dc_pullback"
        status = "🔄 일봉 눌림조정(주봉긍정)"
    elif cloud_state == "below":
        trend_state = "below_cloud_base"
        reasons.append(f"일봉 구름 아래 ({(cur_c/cb-1)*100:.1f}%) — 바닥 반전/장기 관점")
        status = "🟡 일봉 구름 아래 (바닥 탐색)"
    elif cloud_state == "in_falling":
        trend_state = "falling_cloud"
        reasons.append("일봉 구름대 하향 진입 중")
        status = "🟠 일봉 구름 하향 진입"
    elif (not above_m20) and ma20_falling and dmi_bear:
        trend_state = "downtrend"
        reasons.append("일봉 20일선 이탈 + DMI 하락")
        status = "🔴 일봉 단기 하락"
    elif above_m20 and dmi_bull and cloud_state == "above":
        trend_state = "uptrend"
        status = "🟢 일봉 구름 위 상승"
    elif above_m20 or cloud_state == "above":
        trend_state = "healthy_pullback"
        status = "🟢 일봉 건전 눌림/횡보"
    else:
        trend_state = "weak_sideways"
        status = "🟡 일봉 단기 횡보"

    return {
        "score": int(daily_score),
        "cloud_pts": int(cloud_pts),
        "ma_pts": int(ma_pts),
        "dmi_pts": int(dmi_pts),
        "cloud_state": cloud_state,
        "cloud_status": cloud_status,
        "cloud_breakdown_recent": cloud_breakdown_recent,
        "trend_state": trend_state,
        "above_m20": above_m20,
        "ma20_rising": ma20_rising,
        "ma20_falling": ma20_falling,
        "is_falling": bool(trend_state in ("active_breakdown", "downtrend")),
        "is_below_cloud_base": bool(trend_state == "below_cloud_base"),
        "penalty": 0,
        "cap": None,
        "status": status,
        "reasons": reasons,
    }

def check_double_ma_cross(df, ma120, ma200):
    empty = {
        "state": "none", "label": "이중돌파 없음", "detail": "",
        "days_ago": None, "vol_ratio": 1.0, "converged": False, "penalty": 0,
    }
    if df is None or len(df) < 215 or pd.isna(ma120.iloc[-1]) or pd.isna(ma200.iloc[-1]):
        return empty

    close = df["close"]
    vol = df["volume"]
    cur_c = _safe_float(close.iloc[-1])
    d120, d200 = _safe_float(ma120.iloc[-1]), _safe_float(ma200.iloc[-1])
    if d120 <= 0 or d200 <= 0:
        return empty

    upper_now, lower_now = max(d120, d200), min(d120, d200)
    ma_gap_pct = abs(d120 - d200) / lower_now * 100.0
    converged = bool(ma_gap_pct <= 6.5)

    vol20 = _safe_float(vol.iloc[-21:-1].mean(), 1.0)
    recent_max_v = _safe_float(vol.iloc[-5:].max(), 0.0)
    vol_ratio = round(recent_max_v / vol20, 2) if vol20 > 0 else 1.0

    look = min(15, len(df) - 201)
    if look < 3:
        return empty

    if cur_c > upper_now * 1.012 and cur_c <= upper_now * 1.12:
        was_below_both, cross_days_ago = False, None
        for back in range(1, look + 1):
            c_b = _safe_float(close.iloc[-1 - back])
            m120_b, m200_b = _safe_float(ma120.iloc[-1 - back]), _safe_float(ma200.iloc[-1 - back])
            if m120_b > 0 and m200_b > 0 and c_b < min(m120_b, m200_b) * 0.988:
                was_below_both, cross_days_ago = True, back
                break
        if was_below_both:
            dist_up = (cur_c - upper_now) / upper_now * 100.0
            conv_txt = f"이평 밀집({ma_gap_pct:.1f}%) " if converged else ""
            vol_txt = f" · 거래량 {vol_ratio:.1f}배" if vol_ratio >= 1.25 else ""
            return {
                "state": "up",
                "label": "🔥 120·200일선 이중상승돌파",
                "detail": f"{conv_txt}120일({d120:,.0f})·200일({d200:,.0f}) 동시 돌파 후 +{dist_up:.1f}% 안착{vol_txt}",
                "days_ago": cross_days_ago, "vol_ratio": vol_ratio, "converged": converged, "penalty": 0,
            }

    if cur_c < lower_now * 0.988:
        was_above_both, cross_days_ago = False, None
        for back in range(1, look + 1):
            c_b = _safe_float(close.iloc[-1 - back])
            m120_b, m200_b = _safe_float(ma120.iloc[-1 - back]), _safe_float(ma200.iloc[-1 - back])
            if m120_b > 0 and m200_b > 0 and c_b > max(m120_b, m200_b) * 1.012:
                was_above_both, cross_days_ago = True, back
                break
        if was_above_both:
            dist_dn = (cur_c - lower_now) / lower_now * 100.0
            pen = 18 if vol_ratio >= 1.3 or dist_dn <= -3.0 else 15
            return {
                "state": "down",
                "label": "💀 120·200일선 이중하락돌파",
                "detail": f"120일({d120:,.0f})·200일({d200:,.0f}) 동시 하향 이탈({dist_dn:.1f}%) — 추가 하락 고위험",
                "days_ago": cross_days_ago, "vol_ratio": vol_ratio, "converged": converged, "penalty": pen,
            }

    return empty


def compute_relative_strength(df, kospi_df):
    empty = {
        "available": False, "stock_60d": 0.0, "kospi_60d": 0.0, "rs_60d": 0.0,
        "stock_120d": 0.0, "kospi_120d": 0.0, "rs_120d": 0.0, "rs_excess": 0.0,
        "rs_rank": 50, "tier": "inline", "label": "⚪ RS 계산 대기",
    }
    if df is None or len(df) < 65 or kospi_df is None or len(kospi_df) < 65:
        return empty

    def _ret_n(s, n):
        if len(s) <= n:
            return 0.0
        p0, p1 = _safe_float(s.iloc[-1 - n]), _safe_float(s.iloc[-1])
        return ((p1 - p0) / p0 * 100.0) if p0 > 0 else 0.0

    common = df.index.intersection(kospi_df.index)
    sc, kc = (df.loc[common, "close"], kospi_df.loc[common, "close"]) if len(common) >= 65 else (df["close"], kospi_df["close"])

    s60, k60 = _ret_n(sc, 60), _ret_n(kc, 60)
    rs60 = s60 - k60
    if len(sc) > 120 and len(kc) > 120:
        s120, k120 = _ret_n(sc, 120), _ret_n(kc, 120)
        rs120 = s120 - k120
        excess = 0.60 * rs60 + 0.40 * rs120
    else:
        s120, k120, rs120, excess = s60, k60, rs60, rs60

    if excess >= 12.0 and rs60 >= 5.0:
        tier, label = "leader", f"🏆 초강세 주도주 (코스피 대비 3M {rs60:+.1f}%)"
    elif excess >= 4.0 and rs60 >= 0.0:
        tier, label = "outperform", f"🟢 시장 상회 (코스피 대비 3M {rs60:+.1f}%)"
    elif excess <= -7.0 and rs60 <= -4.0:
        tier, label = "laggard", f"🐢 시장 소외 약세 (코스피 대비 3M {rs60:+.1f}%)"
    else:
        tier, label = "inline", f"⚪ 시장 평균권 (코스피 대비 3M {rs60:+.1f}%)"

    return {
        "available": True, "stock_60d": round(s60, 1), "kospi_60d": round(k60, 1), "rs_60d": round(rs60, 1),
        "stock_120d": round(s120, 1), "kospi_120d": round(k120, 1), "rs_120d": round(rs120, 1),
        "rs_excess": round(excess, 1), "rs_rank": 50, "tier": tier, "label": label,
    }


def evaluate_awakening_catalyst(df, cur_close, high, vol, dmi_bull, obv_rising, investor_flow, weekly_ctx, double_ma_info, m240_ctx, rs_info, signals):
    catalysts = []
    vol20 = _safe_float(vol.iloc[-21:-1].mean(), 1.0)
    recent_vol_3d = _safe_float(vol.iloc[-3:].max(), 0.0)
    cur_c = _safe_float(cur_close)
    prev_c = _safe_float(df["close"].iloc[-2], cur_c) if len(df) >= 2 else cur_c
    vol_ratio = recent_vol_3d / vol20 if vol20 > 0 else 1.0

    if vol_ratio >= 1.5 and (cur_c >= prev_c * 0.995 or obv_rising):
        catalysts.append(f"거래량 {vol_ratio:.1f}배 증가")

    sig_keys = {s["key"] for s in signals}
    fire_keys = {"MA120_200_DOUBLE_UP", "MA240_120_200_UP", "TTM_SQUEEZE", "CUP_HANDLE", "HIGH_TIGHT_FLAG", "EPISODIC_PIVOT", "POCKET_PIVOT", "DOUBLE_BOTTOM", "INV_HNS"}
    if double_ma_info.get("state") == "up":
        catalysts.append("120·200 이중상승돌파")
    elif m240_ctx.get("double_up"):
        catalysts.append("240분 120·200 돌파")
    elif weekly_ctx.get("w_sq_fired"):
        catalysts.append("주봉 스퀴즈 상방 돌파")
    elif sig_keys & fire_keys:
        if any((s["key"] in fire_keys) and ("응축 중" not in s["detail"]) for s in signals):
            catalysts.append("차트 돌파 신호 발동")

    box_hi = float(weekly_ctx.get("w_box_hi") or 0) or _safe_float(high.iloc[-60:].max(), 0)
    box_lo = float(weekly_ctx.get("w_box_lo") or 0) or _safe_float(df["low"].iloc[-60:].min(), 0)
    box_span = (box_hi - box_lo) / box_lo * 100.0 if box_lo > 0 else 0.0
    if box_hi > 0 and box_span >= 7.0 and cur_c >= box_hi * 0.975 and cur_c > prev_c and dmi_bull:
        catalysts.append("박스 상단 돌파 임박")

    if investor_flow and (
        (investor_flow.get("is_double_buying") and investor_flow.get("foreign_5d_eok", 0) >= 8.0)
        or (investor_flow.get("foreign_streak", 0) >= 3 and investor_flow.get("foreign_5d_eok", 0) >= 8.0)
        or investor_flow.get("foreign_5d_eok", 0) >= 20.0
    ):
        catalysts.append(f"외국인 수급 유입({investor_flow['foreign_5d_eok']:+.0f}억)")

    if rs_info.get("tier") == "leader":
        catalysts.append(f"RS 주도주({rs_info['rs_60d']:+.1f}%)")

    has_catalyst = len(catalysts) >= 1
    is_quiet_sideways = bool(weekly_ctx.get("regime") in ("SQUEEZE_BASE", "NEUTRAL") and not has_catalyst)

    if has_catalyst:
        status = f"⚡ 촉매 발동 ({' · '.join(catalysts[:2])})"
    elif is_quiet_sideways:
        status = "💤 조용한 횡보 응축 (돌파/거래량 촉매 대기)"
    else:
        status = "⚪ 일반 추세 구간"

    return {
        "has_catalyst": has_catalyst, "catalyst_count": len(catalysts),
        "catalysts": catalysts, "is_quiet_sideways": is_quiet_sideways, "status": status,
    }


def analyze_weekly_structure(wdf):
    if wdf is None or len(wdf) < 35:
        return {
            "regime": "NEUTRAL", "regime_label": "⚪ 주봉 데이터 부족", "is_healthy": True,
            "is_squeeze_or_base": False, "w_sq_on": False, "w_sq_run": 0, "w_sq_fired": False,
            "w_sq_mom_up": False, "w_base_ok": False, "w_range_16w": 0.0, "w_box_hi": 0.0, "w_box_lo": 0.0,
            "w_above_cloud": False, "w_cloud_peek": False, "w_in_cloud": False, "w_cloud_breakout": False,
            "w_cloud_status": "계산 대기", "w_pdi": 0.0, "w_mdi": 0.0, "w_adx": 0.0, "w_dmi_bull": False, "w_dmi_gc_imminent": False,
            "w_rsi14": 50.0, "wma20": 0.0, "wma60": 0.0, "wma120": 0.0, "wma200": 0.0,
            "w_damage_severity": "none", "w_damage_pen": 0, "w_damage_reasons": [], "w_atr": 0.0,
        }

    wclose, wopen = wdf["close"], wdf["open"]
    n_w = len(wdf)
    cur_wc = _safe_float(wclose.iloc[-1])
    cur_wo = _safe_float(wopen.iloc[-1], cur_wc)
    prev_wc = _safe_float(wclose.iloc[-2]) if n_w >= 2 else cur_wc

    wma20 = wclose.rolling(20).mean()
    wma60 = wclose.rolling(60).mean() if n_w >= 60 else pd.Series(np.nan, index=wdf.index)
    wma120 = wclose.rolling(120).mean() if n_w >= 120 else pd.Series(np.nan, index=wdf.index)
    wma200 = wclose.rolling(200).mean() if n_w >= 200 else pd.Series(np.nan, index=wdf.index)

    v_w20 = _safe_float(wma20.iloc[-1], 0.0)
    v_w60 = _safe_float(wma60.iloc[-1], 0.0)
    v_w120 = _safe_float(wma120.iloc[-1], 0.0)
    v_w200 = _safe_float(wma200.iloc[-1], 0.0)

    w_bb_up, w_bb_dn, w_kc_up, w_kc_dn, w_sq_on_s, w_sq_mom_s = calc_ttm_squeeze(wdf)
    w_sq_vals = w_sq_on_s.values.copy()
    # v16.5 Long-Squeeze 1-bar micro-blip bridge (prevents 10w+ squeezes from resetting on a 1% band touch)
    w_bbu_a, w_bbd_a = w_bb_up.values, w_bb_dn.values
    w_kcu_a, w_kcd_a = w_kc_up.values, w_kc_dn.values
    for k in range(1, n_w - 1):
        if (not w_sq_vals[k]) and w_sq_vals[k - 1] and w_sq_vals[k + 1]:
            if pd.notna(w_bbu_a[k]) and pd.notna(w_kcu_a[k]) and w_bbu_a[k] <= w_kcu_a[k] * 1.025 and w_bbd_a[k] >= w_kcd_a[k] * 0.975:
                w_sq_vals[k] = True

    w_sq_on = bool(w_sq_vals[-1])
    w_sq_run = 0
    if w_sq_on:
        for k in range(n_w - 1, -1, -1):
            if w_sq_vals[k]:
                w_sq_run += 1
            else:
                break
    else:
        for back in (1, 2, 3):
            if n_w > back and w_sq_vals[-1 - back]:
                cnt = 0
                for k in range(n_w - 1 - back, -1, -1):
                    if w_sq_vals[k]:
                        cnt += 1
                    else:
                        break
                w_sq_run = cnt
                break

    w_mom_now = _safe_float(w_sq_mom_s.iloc[-1], 0.0)
    w_mom_prev = _safe_float(w_sq_mom_s.iloc[-2], 0.0) if n_w >= 2 else 0.0
    w_sq_mom_up = bool(w_mom_now > w_mom_prev)
    w_recent_hi = _safe_float(wdf["close"].iloc[-min(8, n_w):-1].max(), cur_wc) if n_w >= 3 else cur_wc
    w_bb_u_last = _safe_float(w_bb_up.iloc[-1], cur_wc * 1.1)
    w_kc_u_last = _safe_float(w_kc_up.iloc[-1], cur_wc * 1.1)
    w_sq_fired = bool(
        (not w_sq_on) and w_sq_run >= 3 and (w_sq_mom_up or w_mom_now > 0)
        and (w_mom_now > 0 or (v_w20 > 0 and cur_wc > v_w20))
        and cur_wc > prev_wc and (cur_wc >= cur_wo or (cur_wc / max(prev_wc, 1) - 1.0) >= 0.025)
        and (cur_wc >= w_kc_u_last * 0.98 or _safe_float(wdf["high"].iloc[-1]) >= w_bb_u_last * 0.975 or cur_wc >= w_recent_hi * 1.01)
    )

    # Weekly Ichimoku Cloud — v9.0 distinguishes firm settlement vs weak "빼꼼" peek!
    _, _, w_sa, w_sb, _, _ = calc_ichimoku(wdf)
    w_sa_now, w_sb_now = _safe_float(w_sa.iloc[-1], 0.0), _safe_float(w_sb.iloc[-1], 0.0)
    w_above_cloud, w_cloud_peek, w_in_cloud, w_cloud_breakout = False, False, False, False
    if w_sa_now > 0 and w_sb_now > 0:
        wct, wcb = max(w_sa_now, w_sb_now), min(w_sa_now, w_sb_now)
        ctype = "양운" if w_sa_now >= w_sb_now else "음운"
        if cur_wc > wct:
            dist_wct = (cur_wc / wct - 1.0) * 100.0
            # Barely peeking (< +1.8% above cloud top AND bearish/flat week) -> do NOT reward as confirmed breakout!
            if dist_wct < 1.8 and (cur_wc < cur_wo or cur_wc < prev_wc):
                w_cloud_peek = True
                w_cloud_status = f"주봉 구름 위 걸침 ({ctype}, +{dist_wct:.1f}% 미안착)"
            else:
                w_above_cloud = True
                w_cloud_status = f"주봉 구름 위 ({ctype}, +{dist_wct:.1f}%)"
                wct_s = pd.concat([w_sa, w_sb], axis=1).max(axis=1)
                if (wclose.iloc[-7:-1] <= wct_s.iloc[-7:-1]).any() and dist_wct >= 1.8 and dist_wct <= 11.0 and cur_wc >= prev_wc:
                    w_cloud_breakout = True
        elif cur_wc < wcb:
            w_cloud_status = f"주봉 구름 아래 ({ctype}, {(cur_wc/wcb-1)*100:.1f}%)"
        else:
            w_in_cloud = True
            w_cloud_status = f"주봉 구름 내부 ({ctype})"
    else:
        w_cloud_status = "주봉 구름 계산 중"

    wpdi_s, wmdi_s, wadx_s = calc_dmi(wdf, 14)
    w_pdi, w_mdi, w_adx = _safe_float(wpdi_s.iloc[-1], 0.0), _safe_float(wmdi_s.iloc[-1], 0.0), _safe_float(wadx_s.iloc[-1], 0.0)
    w_pdi_prev = _safe_float(wpdi_s.iloc[-2], w_pdi) if n_w >= 2 else w_pdi
    w_mdi_prev = _safe_float(wmdi_s.iloc[-2], w_mdi) if n_w >= 2 else w_mdi
    w_pdi_3 = _safe_float(wpdi_s.iloc[-3], w_pdi_prev) if n_w >= 3 else w_pdi_prev
    w_mdi_3 = _safe_float(wmdi_s.iloc[-3], w_mdi_prev) if n_w >= 3 else w_mdi_prev
    w_dmi_bull = bool(w_pdi > w_mdi)
    w_dmi_gc_imminent = bool(
        (not w_dmi_bull)
        and (w_mdi > 0)
        and ((w_mdi - w_pdi) <= 6.0 or (w_pdi >= w_mdi * 0.78))
        and (w_pdi > w_pdi_prev or w_pdi > w_pdi_3 + 0.6)
        and ((w_mdi - w_pdi) < (w_mdi_3 - w_pdi_3) - 0.4)
    )
    w_rsi14 = _safe_float(calc_rsi(wclose, 14).iloc[-1], 50.0)
    w_atr = _safe_float(calc_atr(wdf, 14).iloc[-1], cur_wc * 0.05)

    sub16 = wdf.iloc[-min(16, n_w):]
    w_box_hi = _safe_float(sub16["high"].max(), cur_wc)
    w_box_lo = _safe_float(sub16["low"].min(), cur_wc)
    w_range_16w = (w_box_hi - w_box_lo) / w_box_lo * 100.0 if w_box_lo > 0 else 99.0

    w_damage_pen, w_damage_severity, w_damage_reasons = 0, "none", []
    has_w120 = n_w >= 120 and pd.notna(wma120.iloc[-1])
    has_w200 = n_w >= 200 and pd.notna(wma200.iloc[-1])

    if has_w120 or has_w200:
        below_w120_now = bool(has_w120 and cur_wc < v_w120 * 0.985)
        below_w200_now = bool(has_w200 and cur_wc < v_w200 * 0.985)

        if below_w120_now and below_w200_now:
            w_damage_pen, w_damage_severity = 18, "critical"
            w_damage_reasons.append(f"주봉 현재 120주선({v_w120:,.0f})·200주선({v_w200:,.0f}) 동시 하단 이탈")
        elif below_w200_now:
            w_damage_pen, w_damage_severity = 15, "high"
            w_damage_reasons.append(f"주봉 200주 장기 지지선({v_w200:,.0f}원) 하향 이탈")
        elif below_w120_now:
            if has_w200 and cur_wc >= v_w200 * 1.01 and (w_sq_on or w_range_16w <= 25.0):
                w_damage_pen, w_damage_severity = 6, "moderate"
                w_damage_reasons.append(f"주봉 120주선({v_w120:,.0f}) 소폭 하단 횡보 (200주선 방어 중)")
            else:
                w_damage_pen, w_damage_severity = 11, "moderate"
                w_damage_reasons.append(f"주봉 120주선({v_w120:,.0f}원) 하단 위치")

        look_w = min(16, n_w - 2)
        if look_w >= 3:
            last_2wk_break_ago, break_detail = None, ""
            for i in range(n_w - look_w, n_w):
                if i < 1:
                    continue
                c_i, c_p = _safe_float(wclose.iloc[i]), _safe_float(wclose.iloc[i - 1])
                m120_i = _safe_float(wma120.iloc[i], 0.0) if has_w120 else 0.0
                m120_p = _safe_float(wma120.iloc[i - 1], 0.0) if has_w120 else 0.0
                m200_i = _safe_float(wma200.iloc[i], 0.0) if has_w200 else 0.0
                m200_p = _safe_float(wma200.iloc[i - 1], 0.0) if has_w200 else 0.0
                both_below_2w = (m120_i > 0 and m200_i > 0 and m120_p > 0 and m200_p > 0 and c_i < min(m120_i, m200_i) * 0.985 and c_p < min(m120_p, m200_p) * 0.985)
                deep_w200_2w = (m200_i > 0 and m200_p > 0 and c_i < m200_i * 0.97 and c_p < m200_p * 0.97)
                deep_w120_2w = (m120_i > 0 and m120_p > 0 and c_i < m120_i * 0.955 and c_p < m120_p * 0.955)
                if both_below_2w or deep_w200_2w or deep_w120_2w:
                    last_2wk_break_ago = (n_w - 1) - i
                    break_detail = "주봉 120·200주선 동시 2주 연속 하향 이탈" if both_below_2w else ("주봉 200주선(-3%↑) 2주 연속 이탈" if deep_w200_2w else "주봉 120주선(-4.5%↑) 2주 연속 이탈")

            if last_2wk_break_ago is not None:
                reclaimed_weeks = 0
                for k in range(n_w - 1, -1, -1):
                    ck = _safe_float(wclose.iloc[k])
                    top_l = max(_safe_float(wma120.iloc[k], 0.0) if has_w120 else 0.0, _safe_float(wma200.iloc[k], 0.0) if has_w200 else 0.0)
                    if top_l > 0 and ck > top_l * 1.005:
                        reclaimed_weeks += 1
                    else:
                        break
                if reclaimed_weeks < 4:
                    w_damage_pen = max(w_damage_pen, 16)
                    if w_damage_severity != "critical":
                        w_damage_severity = "high"
                    ago_str = "이번 주" if last_2wk_break_ago == 0 else f"{last_2wk_break_ago}주 전"
                    w_damage_reasons.append(f"{ago_str} {break_detail} 마감 (안착 {reclaimed_weeks}주, 미검증)")
                elif reclaimed_weeks < 7:
                    w_damage_pen = max(w_damage_pen, 8)
                    if w_damage_severity == "none":
                        w_damage_severity = "moderate"
                    w_damage_reasons.append(f"{last_2wk_break_ago}주 전 {break_detail} 이력 (매물 소화 경계)")

            for i in range(max(1, n_w - 8), n_w):
                c_i, o_i, c_p = _safe_float(wclose.iloc[i]), _safe_float(wopen.iloc[i]), _safe_float(wclose.iloc[i - 1])
                wk_ret = (c_i - c_p) / c_p * 100.0 if c_p > 0 else 0.0
                if wk_ret <= -4.0 and c_i < o_i:
                    m120_i = _safe_float(wma120.iloc[i], 0.0) if has_w120 else 0.0
                    m200_i = _safe_float(wma200.iloc[i], 0.0) if has_w200 else 0.0
                    b120 = m120_i > 0 and c_p >= m120_i * 0.99 and c_i < m120_i * 0.97
                    b200 = m200_i > 0 and c_p >= m200_i * 0.99 and c_i < m200_i * 0.97
                    if b120 or b200:
                        w_damage_pen = max(w_damage_pen, 14)
                        if w_damage_severity in ("none", "moderate"):
                            w_damage_severity = "high"
                        which = "120·200주선" if (b120 and b200) else ("200주선" if b200 else "120주선")
                        w_damage_reasons.append(f"{(n_w-1)-i}주 전 주봉 장대음봉({wk_ret:.1f}%)으로 {which} 관통")
                        break

    above_w_long = ((v_w200 > 0 and cur_wc >= v_w200 * 0.98) or (v_w120 > 0 and cur_wc >= v_w120 * 0.98) or (v_w60 > 0 and cur_wc >= v_w60 * 0.96))
    w_base_ok = bool(w_damage_severity not in ("critical", "high") and 6.0 <= w_range_16w <= 28.0 and above_w_long)

    if w_damage_severity in ("critical", "high"):
        regime, regime_label, is_healthy = "BREAKDOWN", f"💥 주봉 120·200주 훼손 (-{w_damage_pen}점)", False
    elif (w_sq_on and w_sq_run >= 3) or w_sq_fired or (w_base_ok and w_range_16w <= 24.0):
        regime, is_healthy = "SQUEEZE_BASE", True
        if w_sq_fired:
            regime_label = f"🚀 주봉 스퀴즈 상방 돌파 ({w_sq_run}주 응축)"
        elif w_sq_on and w_sq_run >= 3:
            regime_label = f"🟧 주봉 스퀴즈·횡보 응축 ({w_sq_run}주째)"
        else:
            regime_label = f"📦 주봉 횡보 박스 응축 (16주 진폭 {w_range_16w:.1f}%)"
    elif (cur_wc > v_w20 > 0 and (v_w60 == 0 or cur_wc > v_w60)) and (w_above_cloud or w_dmi_bull):
        regime, regime_label, is_healthy = "UPTREND", "🚀 주봉 상승 추세", True
    elif w_rsi14 <= 36.0 or (v_w200 > 0 and abs(cur_wc - v_w200) / v_w200 <= 0.06):
        regime, regime_label, is_healthy = "BOTTOM_REVERSAL", "💎 주봉 장기 바닥 탐색", True
    else:
        regime, regime_label, is_healthy = "NEUTRAL", "⚪ 주봉 중립 횡보", bool(w_damage_severity == "none")

    return {
        "regime": regime, "regime_label": regime_label, "is_healthy": is_healthy,
        "is_squeeze_or_base": bool(regime == "SQUEEZE_BASE" or (w_sq_on and w_sq_run >= 3) or w_sq_fired),
        "w_sq_on": w_sq_on, "w_sq_run": int(w_sq_run), "w_sq_fired": w_sq_fired, "w_sq_mom_up": w_sq_mom_up,
        "w_dmi_gc_imminent": w_dmi_gc_imminent,
        "w_base_ok": w_base_ok, "w_range_16w": round(w_range_16w, 1),
        "w_box_hi": _round_krx_tick(w_box_hi), "w_box_lo": _round_krx_tick(w_box_lo),
        "w_above_cloud": w_above_cloud, "w_cloud_peek": w_cloud_peek, "w_in_cloud": w_in_cloud,
        "w_cloud_breakout": w_cloud_breakout, "w_cloud_status": w_cloud_status,
        "w_pdi": round(w_pdi, 1), "w_mdi": round(w_mdi, 1), "w_adx": round(w_adx, 1), "w_dmi_bull": w_dmi_bull,
        "w_rsi14": round(w_rsi14, 1), "wma20": round(v_w20), "wma60": round(v_w60), "wma120": round(v_w120), "wma200": round(v_w200),
        "w_damage_severity": w_damage_severity, "w_damage_pen": int(w_damage_pen), "w_damage_reasons": w_damage_reasons,
        "w_atr": round(w_atr),
    }


def evaluate_mtf_ma_damage(df, ma120, ma200, weekly_ctx, double_ma_info=None, m240_ctx=None, daily_health=None):
    w_sev = weekly_ctx["w_damage_severity"]
    w_pen = weekly_ctx["w_damage_pen"]
    reasons = list(weekly_ctx["w_damage_reasons"])

    d_down = bool(double_ma_info and double_ma_info.get("state") == "down")
    d_down_pen = int(double_ma_info.get("penalty", 0)) if d_down else 0
    if d_down:
        reasons.insert(0, double_ma_info.get("detail", "일봉 120·200일선 동시 이중하락돌파"))

    close = df["close"]
    n_d = len(df)
    has_d120 = n_d >= 120 and pd.notna(ma120.iloc[-1])
    has_d200 = n_d >= 200 and pd.notna(ma200.iloc[-1])

    daily_below_both, daily_recent_run = False, 0
    if has_d120 and has_d200:
        cur_c = _safe_float(close.iloc[-1])
        d120, d200 = _safe_float(ma120.iloc[-1]), _safe_float(ma200.iloc[-1])
        daily_below_both = bool(cur_c < d120 * 0.985 and cur_c < d200 * 0.985)
        sub_n = min(40, n_d - 1)
        below_mask = ((close.iloc[-sub_n:] < ma120.iloc[-sub_n:] * 0.975) & (close.iloc[-sub_n:] < ma200.iloc[-sub_n:] * 0.975)).values
        cur_r = 0
        for fl in below_mask:
            cur_r = (cur_r + 1) if fl else 0
            if cur_r > daily_recent_run:
                daily_recent_run = cur_r

    # v9.0: Only waive daily 120/200 dip if Weekly is healthy AND 240m is NOT broken down AND Daily is NOT below cloud!
    short_term_ok = bool(
        (not m240_ctx or m240_ctx.get("severity") != "breakdown")
        and (not daily_health or daily_health.get("cloud_state") != "below")
    )

    daily_pen = 0
    daily_waived = False
    if d_down:
        daily_pen = d_down_pen
    elif daily_below_both or daily_recent_run >= 6:
        if weekly_ctx["is_healthy"] and weekly_ctx["regime"] in ("SQUEEZE_BASE", "UPTREND", "BOTTOM_REVERSAL") and short_term_ok:
            daily_pen = 0
            daily_waived = True
        else:
            daily_pen = 11 if daily_below_both else 7
            reasons.append("일봉 120·200일선 동시 하단 이탈")

    total_pen = min(22, max(w_pen, daily_pen) + 3) if (w_pen > 0 and daily_pen > 0) else max(w_pen, daily_pen)

    severity = w_sev
    if d_down and severity != "critical":
        severity = "high"
    elif severity == "none" and daily_pen >= 10:
        severity = "moderate"

    if severity == "critical":
        status = f"🔴 주봉 120·200 심각 훼손 (-{total_pen}점)"
    elif d_down:
        status = f"💀 일봉 120·200 이중하락 (-{total_pen}점)"
    elif severity == "high":
        status = f"🟠 주봉 장기이평 이탈 (-{total_pen}점)"
    elif severity == "moderate":
        status = f"🟡 일봉 장기이평 이탈 (-{total_pen}점)"
    elif daily_waived:
        status = "🟢 주봉·240분 건전 → 일봉 흔들림 면제"
    elif double_ma_info and double_ma_info.get("state") == "up":
        status = "🔥 120·200 이중상승돌파!"
    else:
        status = "🟢 주봉·일봉 120/200선 건전"

    return {
        "severity": severity, "penalty": int(total_pen), "weekly_pen": int(w_pen), "daily_pen": int(daily_pen),
        "daily_waived": daily_waived, "double_down": d_down, "status": status, "reasons": reasons,
    }


def compute_realistic_target_and_stop(df, cur_close, atr14, ma200, span_a, span_b, signals, weekly_ctx, is_stage2=False, dmi_bull=False):
    cur_close = _safe_float(cur_close)
    atr_v = _safe_float(atr14.iloc[-1], cur_close * 0.028)
    recent_low20 = _safe_float(df["low"].iloc[-20:].min(), cur_close * 0.93)

    stop_loss = max(recent_low20 * 0.985, cur_close - 2.0 * atr_v)
    stop_loss = min(stop_loss, cur_close * 0.96)
    stop_loss = max(stop_loss, cur_close * 0.905)
    stop_loss = _round_krx_tick(stop_loss)

    prev_hi_60 = _safe_float(df["high"].iloc[-63:-3].max(), cur_close)
    prev_hi_250 = _safe_float(df["high"].iloc[-min(len(df), 253):-3].max(), cur_close)
    ma200_v = _safe_float(ma200.iloc[-1], 0.0) if len(df) >= 200 else 0.0
    sa_v, sb_v = _safe_float(span_a.iloc[-1], 0.0), _safe_float(span_b.iloc[-1], 0.0)
    cloud_top = max(sa_v, sb_v) if (sa_v > 0 and sb_v > 0) else 0.0

    sig_keys = {s["key"] for s in signals}
    is_breakout_momentum = bool(sig_keys & {"MA120_200_DOUBLE_UP", "MA240_120_200_UP", "TTM_SQUEEZE", "WEEKLY_SQUEEZE", "CUP_HANDLE", "HIGH_TIGHT_FLAG", "EPISODIC_PIVOT", "VCP"})
    is_new_high_trend = bool(is_stage2 and dmi_bull and cur_close >= prev_hi_250 * 0.985)

    atr_target = min(cur_close + max(3.2 * atr_v, cur_close * 0.09), cur_close * 1.28)
    w_atr_target = min(cur_close + max(2.0 * weekly_ctx.get("w_atr", cur_close * 0.05), cur_close * 0.11), cur_close * 1.30)

    if weekly_ctx.get("regime") == "SQUEEZE_BASE":
        w_box_hi = float(weekly_ctx.get("w_box_hi") or 0)
        if w_box_hi > cur_close * 1.05:
            target_price, target_basis = min(max(w_box_hi, prev_hi_250 * 0.98), w_atr_target), "주봉 횡보 박스 상단 · 돌파 목표"
        elif prev_hi_250 > cur_close * 1.05:
            target_price, target_basis = min(prev_hi_250, w_atr_target), "주봉 스퀴즈 · 52주 고점 목표"
        else:
            target_price, target_basis = w_atr_target, "주봉 스퀴즈 돌파 · 주봉 ATR 목표"
    elif cur_close >= prev_hi_250 * 0.999 or is_new_high_trend:
        target_price, target_basis = atr_target, "52주 신고가 돌파 · ATR 추세 목표"
    elif ma200_v > cur_close * 1.003 and ma200_v <= cur_close * 1.18 and not weekly_ctx.get("is_healthy"):
        target_price, target_basis = ma200_v, "200일선 1차 저항"
    elif cloud_top > cur_close * 1.003 and cloud_top <= cur_close * 1.14:
        target_price, target_basis = cloud_top, "일봉 구름대 상단 1차 저항"
    elif prev_hi_60 > cur_close * 1.003:
        gap_60 = (prev_hi_60 / cur_close - 1.0) * 100.0
        if gap_60 < 2.5 and is_breakout_momentum:
            target_price = min(prev_hi_250, atr_target) if prev_hi_250 > prev_hi_60 * 1.04 else atr_target
            target_basis = "전고점 돌파 · 52주 고점 목표" if prev_hi_250 > prev_hi_60 * 1.04 else "전고점 돌파 · ATR 추세 목표"
        else:
            target_price, target_basis = min(prev_hi_60, atr_target), "60일 전고점 저항"
    elif prev_hi_250 > cur_close * 1.003:
        gap_250 = (prev_hi_250 / cur_close - 1.0) * 100.0
        target_price = atr_target if (gap_250 < 2.5 and is_breakout_momentum) else min(prev_hi_250, atr_target)
        target_basis = "52주 고점 돌파 · ATR 목표" if (gap_250 < 2.5 and is_breakout_momentum) else "52주 전고점 저항"
    else:
        target_price, target_basis = atr_target, "ATR 스윙 1차 목표"

    target_price = _round_krx_tick(target_price)
    upside_pct = round((target_price / cur_close - 1.0) * 100.0, 1) if cur_close > 0 else 0.0
    stop_pct = round((stop_loss / cur_close - 1.0) * 100.0, 1) if cur_close > 0 else 0.0
    risk = max(cur_close - stop_loss, cur_close * 0.01)
    reward = max(target_price - cur_close, 0.0)
    rr_ratio = round(reward / risk, 2)

    return stop_loss, target_price, target_basis, upside_pct, stop_pct, rr_ratio


def compute_bottom_forecast(
    df, wdf, cur_close, ma20, ma60, ma120, ma200, wma200,
    span_a, span_b, avwap, rsi14, cur_rsi2, cur_wrsi, obv, signals, investor_flow=None
):
    cur_close = _safe_float(cur_close)
    cur_rsi14 = _safe_float(rsi14.iloc[-1], 50.0)
    prev_rsi14 = _safe_float(rsi14.iloc[-2], 50.0) if len(rsi14) >= 2 else 50.0
    cur_rsi2_val, cur_wrsi_val = _safe_float(cur_rsi2, 50.0), _safe_float(cur_wrsi, 50.0)

    support_candidates = []
    def add_sup(label, val, strength):
        v = _safe_float(val, 0.0)
        if v > 0 and v <= cur_close * 1.008:
            gap = (v - cur_close) / cur_close * 100.0 if cur_close > 0 else 0.0
            if gap >= -28.0:
                support_candidates.append({"label": label, "price": _round_krx_tick(v), "gap_pct": round(gap, 1), "strength": strength})

    add_sup("20일 이동평균선", ma20.iloc[-1], 2)
    add_sup("60일 이동평균선", ma60.iloc[-1], 3)
    add_sup("120일 이동평균선", ma120.iloc[-1], 3)
    if len(df) >= 200:
        add_sup("200일 이동평균선", ma200.iloc[-1], 4)
    if len(wdf) >= 200 and not np.isnan(wma200.iloc[-1]):
        add_sup("200주 장기 지지선", wma200.iloc[-1], 5)
    sa, sb = _safe_float(span_a.iloc[-1], 0.0), _safe_float(span_b.iloc[-1], 0.0)
    if sa > 0 and sb > 0:
        add_sup("일목 구름대 상단", max(sa, sb), 3)
        add_sup("일목 구름대 하단", min(sa, sb), 4)
    add_sup("Anchored VWAP", avwap.iloc[-1], 3)
    add_sup("최근 60일 스윙 저점", df["low"].iloc[-60:].min(), 3)
    add_sup("최근 120일 바닥 저점", df["low"].iloc[-120:].min(), 4)

    support_candidates.sort(key=lambda x: (-x["price"], -x["strength"]))
    dedup = []
    for c in support_candidates:
        if not dedup:
            dedup.append(c)
        else:
            prev = dedup[-1]
            if abs(c["price"] - prev["price"]) / max(prev["price"], 1) < 0.015:
                if c["strength"] > prev["strength"]:
                    dedup[-1] = c
            else:
                dedup.append(c)

    primary = dedup[0] if dedup else {"label": "직전 저점권", "price": _round_krx_tick(cur_close * 0.94), "gap_pct": -6.0, "strength": 2}
    secondary = next((c for c in dedup[1:] if (primary["price"] - c["price"]) / max(primary["price"], 1) >= 0.03), None)
    if not secondary:
        secondary = dedup[1] if len(dedup) >= 2 else {"label": "심층 지지 구간", "price": _round_krx_tick(primary["price"] * 0.93), "gap_pct": round((primary["price"] * 0.93 / max(cur_close, 1) - 1) * 100, 1), "strength": 3}

    sig_keys = {s["key"] for s in signals}
    checklist, b_score = [], 0

    c1_ok = bool(cur_rsi14 <= 35.0 or (prev_rsi14 <= 33.0 and cur_rsi14 > prev_rsi14) or cur_wrsi_val <= 34.0 or "RSI2_PULLBACK" in sig_keys)
    if c1_ok:
        b_score += 20
    checklist.append({"name": "과매도 진입/반등", "ok": c1_ok, "detail": f"일봉RSI {cur_rsi14:.1f} · 주봉RSI {cur_wrsi_val:.1f} · RSI(2) {cur_rsi2_val:.1f}"})

    c2_ok, c2_detail = False, "강세 다이버전스 미포착"
    if len(df) >= 45:
        low_prev, low_rec = _safe_float(df["low"].iloc[-45:-15].min()), _safe_float(df["low"].iloc[-15:].min())
        if low_prev > 0 and low_rec <= low_prev * 1.02:
            rsi_div = _safe_float(rsi14.iloc[-15:].min()) >= _safe_float(rsi14.iloc[-45:-15].min()) + 3.0 and _safe_float(rsi14.iloc[-45:-15].min()) <= 42.0
            obv_div = _safe_float(obv.iloc[-15:].min()) > _safe_float(obv.iloc[-45:-15].min())
            if rsi_div or obv_div:
                c2_ok = True
                c2_detail = f"가격 저점권에서 {'+'.join([t for t, fl in [('RSI 저점상승', rsi_div), ('OBV 매집유지', obv_div)] if fl])} 확인"
    if "DOUBLE_BOTTOM" in sig_keys or "INV_HNS" in sig_keys:
        c2_ok, c2_detail = True, "이중바닥/역헤드앤숄더 바닥 구조 형성"
    if c2_ok:
        b_score += 25
    checklist.append({"name": "다이버전스/바닥구조", "ok": c2_ok, "detail": c2_detail})

    strong_near = [c for c in dedup if c["strength"] >= 3 and abs(c["gap_pct"]) <= 4.5]
    c3_ok = bool(strong_near or "W200_SUPPORT" in sig_keys)
    c3_detail = f"{strong_near[0]['label']}({strong_near[0]['price']:,}원, {strong_near[0]['gap_pct']:+.1f}%) 인접 방어" if strong_near else f"1차 지지({primary['label']} {primary['gap_pct']:+.1f}%)와 이격 존재"
    if c3_ok:
        b_score += 20
    checklist.append({"name": "핵심 지지선 방어", "ok": c3_ok, "detail": c3_detail})

    c4_ok, c4_detail = False, "뚜렷한 투매 소진/반전 캔들 없음"
    if len(df) >= 25:
        v20 = _safe_float(df["volume"].iloc[-25:-5].mean(), 1.0)
        for k in range(-5, 0):
            h_k, l_k, o_k, c_k, v_k = _safe_float(df["high"].iloc[k]), _safe_float(df["low"].iloc[k]), _safe_float(df["open"].iloc[k]), _safe_float(df["close"].iloc[k]), _safe_float(df["volume"].iloc[k])
            rng_k = max(h_k - l_k, 1e-6)
            lwick, cpos = (min(o_k, c_k) - l_k) / rng_k, (c_k - l_k) / rng_k
            if v20 > 0 and v_k >= v20 * 1.8 and lwick >= 0.40 and cpos >= 0.52:
                c4_ok, c4_detail = True, f"거래량 {v_k/v20:.1f}배 동반 긴 아래꼬리 반전 포착"
                break
            if k > -5:
                o_p, c_p = _safe_float(df["open"].iloc[k - 1]), _safe_float(df["close"].iloc[k - 1])
                if c_p < o_p and c_k > o_p and o_k <= c_p * 1.005 and v20 > 0 and v_k >= v20 * 1.3:
                    c4_ok, c4_detail = True, f"거래량 {v_k/v20:.1f}배 상승 장악형 반전 캔들"
                    break
    if c4_ok:
        b_score += 15
    checklist.append({"name": "투매소진/반전캔들", "ok": c4_ok, "detail": c4_detail})

    c5_ok, c5_detail = False, "외국인 수급 데이터 대기"
    if investor_flow:
        f5, fs = _safe_float(investor_flow.get("foreign_5d_eok"), 0.0), int(investor_flow.get("foreign_streak", 0))
        if investor_flow.get("is_foreign_buying") or fs >= 1 or f5 > 0:
            c5_ok, c5_detail = True, f"외국인 유입/전환 (5일 {f5:+.1f}억, {fs:+d}일 연속)"
        elif investor_flow.get("is_foreign_dumping"):
            c5_detail, b_score = f"⚠️ 외국인 실질 이탈 지속 (5일 {f5:+.1f}억)", max(0, b_score - 15)
        elif investor_flow.get("is_foreign_trimming"):
            c5_ok = True
            b_score -= 10  # Net +10 (partial credit: dominant foreign stake gently rebalancing is NOT a red flag)
            c5_detail = f"고비중 외인 자연축소 (지분 {investor_flow.get('foreign_hold_pct', 0):.1f}%, 정상 리밸런싱)"
        else:
            c5_detail = f"외국인 관망/소폭 조정 (5일 {f5:+.1f}억)"
    if c5_ok:
        b_score += 20
    checklist.append({"name": "외국인 수급 전환", "ok": c5_ok, "detail": c5_detail})

    b_score = max(0, min(100, b_score))
    passed_cnt = sum(1 for item in checklist if item["ok"])
    ma200_v = _safe_float(ma200.iloc[-1], 0.0)

    if b_score >= 65 and passed_cnt >= 3:
        stage, confidence, is_near_bottom = "💎 고신뢰 바닥 통과 구간 (다중 근거 일치)", f"높음 ({b_score}점)", True
    elif b_score >= 45 and passed_cnt >= 2:
        stage, confidence, is_near_bottom = "🟢 바닥 다지기 / 지지 테스트 구간", f"중상 ({b_score}점)", True
    elif cur_close < ma200_v and (investor_flow and investor_flow.get("is_foreign_dumping")):
        stage, confidence, is_near_bottom = "🔴 하락 추세 + 외국인 이탈 (떨어지는 칼날 경계)", f"위험 ({b_score}점)", False
    elif cur_close >= ma200_v > 0:
        stage, confidence, is_near_bottom = "📈 상승 추세 유지 (조정 시 1차 지지 대기)", f"추세중 ({b_score}점)", False
    else:
        stage, confidence, is_near_bottom = "⚠️ 바닥 미확인 (다이버전스·외인 수급 대기)", f"대기 ({b_score}점)", False

    return {
        "stage": stage, "confidence": confidence, "bottom_score": int(b_score), "is_near_bottom": is_near_bottom,
        "checklist": checklist, "primary_support": primary, "secondary_support": secondary, "all_supports": dedup[:4],
    }


def compute_pullback_plan(cur_close, disp20, cur_rsi14, bottom_forecast, target_price, stop_loss, signals, weekly_ctx=None):
    cur_close = _safe_float(cur_close)
    sig_keys = {s["key"] for s in signals}
    immediate_triggers = {
        "MA120_200_DOUBLE_UP", "MA240_120_200_UP", "TTM_SQUEEZE", "EPISODIC_PIVOT",
        "POCKET_PIVOT", "RSI2_PULLBACK", "W200_SUPPORT", "DOUBLE_BOTTOM",
    }
    has_immediate_trigger = bool(sig_keys & immediate_triggers) or bool(weekly_ctx and weekly_ctx.get("w_sq_fired"))

    best_sup = next((s for s in (bottom_forecast.get("all_supports") or []) if -6.2 <= s.get("gap_pct", 0.0) <= -1.4), None)
    if best_sup:
        limit_p = _round_krx_tick(min(cur_close * 0.985, best_sup["price"] * 1.003))
        limit_basis = f"{best_sup['label']} 눌림 지지"
    else:
        limit_p = _round_krx_tick(cur_close * 0.972)
        limit_basis = "단기 -2.8% 눌림목 지정가"

    limit_gap_pct = round((limit_p / cur_close - 1.0) * 100.0, 1) if cur_close > 0 else -2.8
    lim_stop = min(stop_loss, _round_krx_tick(limit_p * 0.94))
    lim_upside = round((target_price / limit_p - 1.0) * 100.0, 1) if limit_p > 0 else 0.0
    lim_rr = round(max(target_price - limit_p, 0) / max(limit_p - lim_stop, limit_p * 0.01), 2)

    should_wait, wait_reason = False, ""
    if disp20 >= 4.5 or cur_rsi14 >= 63.0:
        should_wait, wait_reason = True, f"20일선 이격({disp20:+.1f}%)·RSI({cur_rsi14:.1f}) 단기 부담 → {limit_basis}({limit_p:,}원) 눌림 대기"
    elif weekly_ctx and weekly_ctx.get("regime") == "SQUEEZE_BASE" and not weekly_ctx.get("w_sq_fired") and disp20 > 1.5 and "MA120_200_DOUBLE_UP" not in sig_keys:
        should_wait, wait_reason = True, f"주봉 스퀴즈·횡보 구간 → 지지선({limit_p:,}원) 눌림 대기 유리"
    elif (not has_immediate_trigger) and best_sup is not None and best_sup["gap_pct"] <= -1.8:
        should_wait, wait_reason = True, f"{limit_basis}({limit_p:,}원) 눌림 대기 (손익비 1:{lim_rr})"

    return {
        "should_wait": should_wait, "wait_reason": wait_reason, "limit_price": limit_p,
        "limit_basis": limit_basis, "limit_gap_pct": limit_gap_pct,
        "limit_stop": lim_stop, "limit_upside_pct": lim_upside, "limit_rr": lim_rr,
    }


def analyze_stock(code, name, sector, revenue_eok, df, investor_flow=None, kospi_df=None, df_240m=None, valuation=None):
    if df is None or len(df) < 120:
        return None

    # Compute weekly structure on full history (needs >=200 weeks for 200w MA),
    # then run daily indicators on recent 360 bars (~1.5 years: 4x faster with identical results!)
    wdf = resample_weekly(df)
    weekly_ctx = analyze_weekly_structure(wdf)

    df = df.iloc[-360:] if len(df) > 360 else df
    close, open_s, high, low, vol = df["close"], df["open"], df["high"], df["low"], df["volume"]

    cur_close = _safe_float(close.iloc[-1])
    cur_open = _safe_float(open_s.iloc[-1])
    cur_high = _safe_float(high.iloc[-1])
    prev_close = _safe_float(close.iloc[-2]) if len(close) >= 2 else cur_close
    change_pct = ((cur_close - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0

    recent_5d = []
    tail_n = min(5, len(df))
    for k in range(len(df) - tail_n, len(df)):
        dt_k = df.index[k].strftime("%m/%d")
        o_k, h_k, l_k, c_k = _safe_float(open_s.iloc[k]), _safe_float(high.iloc[k]), _safe_float(low.iloc[k]), _safe_float(close.iloc[k])
        pc_k = _safe_float(close.iloc[k - 1], o_k) if k > 0 else o_k
        recent_5d.append({
            "date": dt_k, "open": round(o_k), "high": round(h_k), "low": round(l_k), "close": round(c_k),
            "chg_prev_pct": round(((c_k - pc_k) / pc_k * 100.0) if pc_k > 0 else 0.0, 2),
            "chg_open_pct": round(((c_k - o_k) / o_k * 100.0) if o_k > 0 else 0.0, 2),
            "is_up_prev": bool(c_k >= pc_k),
            "candle_type": "양봉" if c_k > o_k else ("음봉" if c_k < o_k else "도지"),
        })

    ma10, ma20, ma50, ma60 = close.rolling(10).mean(), close.rolling(20).mean(), close.rolling(50).mean(), close.rolling(60).mean()
    ma120, ma150, ma200 = close.rolling(120).mean(), close.rolling(150).mean(), close.rolling(200).mean()

    atr14 = calc_atr(df, 14)
    atr_pct = _safe_float(atr14.iloc[-1] / cur_close * 100.0) if cur_close > 0 else 0.0
    atr60_pct = _safe_float((atr14 / close * 100.0).iloc[-60:].mean())

    rsi14, rsi2 = calc_rsi(close, 14), calc_rsi(close, 2)
    cur_rsi14, cur_rsi2 = _safe_float(rsi14.iloc[-1], 50.0), _safe_float(rsi2.iloc[-1], 50.0)

    pdi_s, mdi_s, adx_s = calc_dmi(df, 14)
    dmi_info = analyze_dmi_dynamics(pdi_s, mdi_s, adx_s, weekly_healthy=bool(weekly_ctx.get("is_healthy")))
    cur_pdi, cur_mdi, cur_adx = dmi_info["pdi"], dmi_info["mdi"], dmi_info["adx"]
    prev_adx = _safe_float(adx_s.iloc[-2], cur_adx) if len(adx_s) >= 2 else cur_adx

    obv = calc_obv(df)
    obv_ma20 = obv.rolling(20).mean()
    obv_cur = _safe_float(obv.iloc[-1])
    obv_ma20_cur = _safe_float(obv_ma20.iloc[-1], obv_cur)
    obv_ma20_prev5 = _safe_float(obv_ma20.iloc[-6], obv_ma20_cur) if len(obv_ma20) >= 6 else obv_ma20_cur
    obv_above_ma20 = bool(obv_cur > obv_ma20_cur)
    obv_rising = bool(obv_above_ma20 and obv_ma20_cur >= obv_ma20_prev5)

    dmi_bull = bool(dmi_info["is_bull"] and cur_adx >= 16.0)
    dmi_bear_warning = bool(dmi_info["is_bear"] or dmi_info["is_imminent_dc"] or dmi_info["is_dead_cross"])
    dmi_status = dmi_info["status"]

    obv_prev_hi60 = _safe_float(obv.iloc[-61:-1].max()) if len(obv) >= 65 else obv_cur
    obv_status = (
        "🟢 60일 신고가 돌파 · 강한 매집" if (obv_cur > obv_prev_hi60 and obv_rising)
        else ("🟢 OBV 20이평 상향 유지 (매집 우위)" if obv_rising
              else ("🟡 OBV 20이평 위 중립" if obv_above_ma20 else "🔴 OBV 20이평 하단 (매물 출회)"))
    )

    tenkan, kijun, span_a, span_b, _, _ = calc_ichimoku(df)
    avwap, avwap_anchor = calc_anchored_vwap(df, lookback=120)

    # ---------------------------------------------------------
    # v13.0 3-Timeframe + Valuation/Overheat Analysis (주봉 · 일봉 · 240분봉 · 밸류)
    # ---------------------------------------------------------
    daily_health = analyze_daily_health(
        df, ma20, ma60, ma120, ma200, span_a, span_b, pdi_s, mdi_s, adx_s,
        dmi_info=dmi_info, weekly_healthy=bool(weekly_ctx.get("is_healthy")),
    )
    _m20_v = _safe_float(ma20.iloc[-1], cur_close)
    _m60_v = _safe_float(ma60.iloc[-1], cur_close)
    _m120_v = _safe_float(ma120.iloc[-1], cur_close)
    _m200_v = _safe_float(ma200.iloc[-1], _m120_v) if len(df) >= 200 else _m120_v
    val_heat = analyze_valuation_and_overheat(df, sector, valuation=valuation, pre_vals=(_m20_v, _m60_v, _m120_v, _m200_v, cur_rsi14))
    m240_ctx = analyze_240m_structure(df_240m, df, pre_daily=(span_a, span_b, pdi_s, mdi_s, adx_s))
    double_ma_info = check_double_ma_cross(df, ma120, ma200)
    rs_info = compute_relative_strength(df, kospi_df)
    long_ma_damage = evaluate_mtf_ma_damage(df, ma120, ma200, weekly_ctx, double_ma_info=double_ma_info, m240_ctx=m240_ctx, daily_health=daily_health)

    wclose = wdf["close"]
    wma200 = wclose.rolling(200).mean() if len(wdf) >= 200 else pd.Series(np.nan, index=wdf.index)
    wrsi14 = calc_rsi(wclose, 14)
    cur_wrsi = _safe_float(wrsi14.iloc[-1], 50.0)
    prev_wrsi = _safe_float(wrsi14.iloc[-2], 50.0) if len(wrsi14) >= 2 else 50.0
    wmacd, wsig, _ = calc_macd(wclose)

    cloud_status = daily_health["cloud_status"]
    ret_5d = ((cur_close - _safe_float(close.iloc[-6])) / _safe_float(close.iloc[-6]) * 100.0) if len(close) >= 6 and _safe_float(close.iloc[-6]) > 0 else 0.0
    avg_tv_20d = _safe_float((close * vol).iloc[-20:].mean())
    range_60d_pct = ((_safe_float(high.iloc[-60:].max()) - _safe_float(low.iloc[-60:].min())) / _safe_float(low.iloc[-60:].min()) * 100.0) if _safe_float(low.iloc[-60:].min()) > 0 else 0.0

    filter_flags, is_pump_blocked, is_ultra_safe_blocked = [], False, False
    if cur_close < 2000:
        is_pump_blocked = True
        filter_flags.append("동전/저가주 제외(2,000원 미만)")
    if avg_tv_20d < 2_000_000_000:
        is_pump_blocked = True
        filter_flags.append(f"저유동성 제외(일거래대금 {avg_tv_20d/1e8:.1f}억)")
    if ret_5d > 38.0:
        is_pump_blocked = True
        filter_flags.append(f"단기 급등과열 제외(5일 +{ret_5d:.1f}%)")
    if atr60_pct < 1.15 and range_60d_pct < 9.0:
        is_ultra_safe_blocked = True
        filter_flags.append(f"초저변동 안정주 제외(일평균 ATR {atr60_pct:.2f}%)")

    signals = []
    def add_sig(key, detail, short_override=None, imminent_override=None, pts_override=None, rarity_override=None):
        meta = SIGNAL_META[key]
        rrank = int(rarity_override if rarity_override is not None else meta.get("rarity_rank", 50))
        signals.append({
            "key": key, "label": meta["label"], "short": short_override or meta["short"],
            "win_rate": meta["win_rate"], "pat_pts": pts_override if pts_override is not None else meta["pat_pts"],
            "rarity_rank": rrank, "is_rare": bool(rrank >= 80),
            "cat": meta["cat"], "is_imminent": meta["imminent"] if imminent_override is None else bool(imminent_override),
            "detail": detail,
        })

    # 120·200 이중상승돌파 (일봉 / 240분봉)
    if double_ma_info["state"] == "up":
        add_sig("MA120_200_DOUBLE_UP", double_ma_info["detail"], pts_override=16 if (double_ma_info["converged"] or double_ma_info["vol_ratio"] >= 1.3) else 14)
    if m240_ctx["double_up"]:
        add_sig("MA240_120_200_UP", m240_ctx["detail"])
    if rs_info["tier"] == "leader":
        add_sig("RS_LEADER", f"코스피 대비 3개월 {rs_info['rs_60d']:+.1f}% · 6개월 {rs_info['rs_120d']:+.1f}% 초과 강세")

    # 주봉 신호 (일봉 구름 하단 이탈 + 240분 훼손 상태에서는 허위 '주봉 구름 돌파' 억제!)
    if weekly_ctx["w_sq_fired"]:
        add_sig("WEEKLY_SQUEEZE", f"🚀 주봉 {weekly_ctx['w_sq_run']}주 스퀴즈 응축 후 상방 돌파", short_override=f"🚀주봉스퀴즈돌파({weekly_ctx['w_sq_run']}주)", imminent_override=True, pts_override=16, rarity_override=88)
    elif weekly_ctx["w_sq_on"] and weekly_ctx["w_sq_run"] >= 3:
        is_long_sq = weekly_ctx["w_sq_run"] >= 8
        wsq_short = f"🟧주봉롱스퀴즈({weekly_ctx['w_sq_run']}주)" if is_long_sq else f"🟧주봉스퀴즈({weekly_ctx['w_sq_run']}주)"
        wsq_pts = 14 if (is_long_sq and (weekly_ctx["w_sq_mom_up"] or weekly_ctx.get("w_dmi_gc_imminent"))) else (13 if is_long_sq else (12 if weekly_ctx["w_sq_mom_up"] else 10))
        wsq_rar = 78 if is_long_sq else 67
        dmi_hint = " · 주봉DMI골든임박" if weekly_ctx.get("w_dmi_gc_imminent") else ""
        add_sig("WEEKLY_SQUEEZE", f"🟧 주봉 {weekly_ctx['w_sq_run']}주 연속 TTM 스퀴즈 응축{dmi_hint}", short_override=wsq_short, imminent_override=True, pts_override=wsq_pts, rarity_override=wsq_rar)

    if weekly_ctx["w_cloud_breakout"] and weekly_ctx["w_damage_severity"] not in ("critical", "high") and daily_health["cloud_state"] != "below" and m240_ctx["severity"] != "breakdown":
        add_sig("WEEKLY_CLOUD", f"{weekly_ctx['w_cloud_status']} — 주봉 구름 안착 돌파")

    if weekly_ctx["w_base_ok"] and not (weekly_ctx["w_sq_on"] and weekly_ctx["w_sq_run"] >= 3):
        add_sig("WEEKLY_BASE", f"주봉 16주 횡보 박스권(진폭 {weekly_ctx['w_range_16w']:.1f}%, 상단 {weekly_ctx['w_box_hi']:,}원)")

    # 200주선 지지
    if len(wdf) >= 200 and not np.isnan(wma200.iloc[-1]):
        w200_val = _safe_float(wma200.iloc[-1])
        dist_w200 = (cur_close - w200_val) / w200_val * 100.0
        if (wdf["low"].iloc[-3:] <= wma200.iloc[-3:] * 1.03).any() and -2.5 <= dist_w200 <= 6.5:
            add_sig("W200_SUPPORT", f"200주선({w200_val:,.0f}원) 대비 {dist_w200:+.1f}% 지지")

    # 주봉 MACD 0선 아래 골든크로스
    if len(wdf) >= 40:
        for idx in [-1, -2, -3]:
            if len(wmacd) > abs(idx) + 1:
                if (_safe_float(wmacd.iloc[idx - 1]) - _safe_float(wsig.iloc[idx - 1])) <= 0 and (_safe_float(wmacd.iloc[idx]) - _safe_float(wsig.iloc[idx])) > 0 and _safe_float(wmacd.iloc[idx]) < 0:
                    add_sig("WMACD_DEEP_GC", f"주봉 MACD({_safe_float(wmacd.iloc[-1]):,.0f}) 0선 아래 골든크로스")
                    break

    # 주봉 RSI 30 이하
    if cur_wrsi <= 32.0 or (prev_wrsi <= 30.0 and cur_wrsi <= 36.0 and cur_wrsi > prev_wrsi):
        add_sig("WRSI_OVERSOLD", f"주봉 RSI(14) {cur_wrsi:.1f} 과매도 반등권")

    # 일봉 TTM Squeeze
    bb_up, bb_dn, kc_up, kc_dn, squeeze_on, sq_mom = calc_ttm_squeeze(df)
    ma120_val = _safe_float(ma120.iloc[-1])
    ma200_val = _safe_float(ma200.iloc[-1]) if len(df) >= 200 else ma120_val
    vol20_val = _safe_float(vol.iloc[-20:].mean(), 1.0)
    cur_sq_mom = _safe_float(sq_mom.iloc[-1])
    prev_sq_mom = _safe_float(sq_mom.iloc[-2]) if len(sq_mom) >= 2 else 0.0
    recent_sq_cnt = int(squeeze_on.iloc[-16:-1].sum()) if len(squeeze_on) >= 18 else (int(squeeze_on.iloc[-12:-1].sum()) if len(squeeze_on) >= 14 else 0)
    fired_now = (not bool(squeeze_on.iloc[-1])) and bool(squeeze_on.iloc[-2] or squeeze_on.iloc[-3] or (len(squeeze_on) >= 4 and squeeze_on.iloc[-4]))
    prev_pdi_val = _safe_float(pdi_s.iloc[-2], cur_pdi) if len(pdi_s) >= 2 else cur_pdi
    dmi_sq_ok = bool((cur_pdi >= cur_mdi * 0.88) or (cur_pdi > prev_pdi_val + 0.5 and cur_pdi >= cur_mdi * 0.78))
    if recent_sq_cnt >= 4 and (not daily_health["is_falling"]) and double_ma_info["state"] != "down" and (cur_sq_mom > prev_sq_mom or cur_sq_mom > 0) and dmi_sq_ok:
        sq_box_hi = _safe_float(high.iloc[-10:-1].max())
        sq_close_hi = _safe_float(close.iloc[-10:-1].max())
        bb_u_now, kc_u_now = _safe_float(bb_up.iloc[-1], cur_close * 1.1), _safe_float(kc_up.iloc[-1], cur_close * 1.1)
        bullish_break_bar = (cur_close > prev_close) and (cur_close >= cur_open or change_pct >= 2.0)
        is_real_breakout = (
            fired_now and bullish_break_bar and (cur_sq_mom > 0 or cur_close > _safe_float(ma20.iloc[-1]))
            and (cur_close >= sq_close_hi * 0.995 or cur_high >= bb_u_now * 0.985 or cur_close >= kc_u_now * 0.992)
            and (_safe_float(vol.iloc[-1]) >= vol20_val * 1.10 or obv_rising)
        )
        near_breakout_live = (
            bool(squeeze_on.iloc[-1])
            and (cur_close >= _safe_float(ma20.iloc[-1]) * 0.995)
            and (obv_rising or cur_high >= bb_u_now * 0.98 or cur_close >= sq_close_hi * 0.985)
        )
        if is_real_breakout:
            add_sig("TTM_SQUEEZE", f"🚀 일봉 {recent_sq_cnt}봉 응축 후 상단 밴드/박스 돌파 (+DI {cur_pdi:.0f}/-DI {cur_mdi:.0f})", short_override="🚀스퀴즈돌파", imminent_override=True, pts_override=15)
        elif near_breakout_live:
            add_sig("TTM_SQUEEZE", f"🟧 일봉 {recent_sq_cnt}봉 응축·돌파 임박 (모멘텀↑ · 상단 근접)", short_override=f"🟧스퀴즈({recent_sq_cnt}봉)", imminent_override=True, pts_override=12 if cur_high >= bb_u_now * 0.98 else 10, rarity_override=60)

    # 일봉 일목 구름대 돌파 후 안착
    if not np.isnan(span_a.iloc[-1]) and not np.isnan(span_b.iloc[-1]):
        cloud_top_s = pd.concat([span_a, span_b], axis=1).max(axis=1)
        ct_now = _safe_float(cloud_top_s.iloc[-1])
        above_now = cur_close > ct_now
        held_2d = len(df) >= 3 and _safe_float(close.iloc[-2]) > _safe_float(cloud_top_s.iloc[-2])
        was_inside_or_below = (close.iloc[-18:-2] <= cloud_top_s.iloc[-18:-2]).any()
        dist_cloud = (cur_close - ct_now) / ct_now * 100.0 if ct_now > 0 else 99
        if above_now and held_2d and was_inside_or_below and 0.0 <= dist_cloud <= 8.5:
            add_sig("ICHIMOKU_CLOUD", f"일봉 구름 상단({ct_now:,.0f}원) 돌파 후 +{dist_cloud:.1f}% 안착")

    # 장기 박스권 돌파 후 리테스트
    if len(df) >= 100:
        box_slice = df.iloc[-95:-15]
        box_hi, box_lo = _safe_float(box_slice["high"].max()), _safe_float(box_slice["low"].min())
        box_height = (box_hi - box_lo) / box_lo * 100.0 if box_lo > 0 else 99
        if 5.0 <= box_height <= 23.0 and _safe_float(high.iloc[-15:].max()) > box_hi * 1.015:
            dist_box = (cur_close - box_hi) / box_hi * 100.0
            if -1.5 <= dist_box <= 4.5:
                add_sig("RECTANGLE_RETEST", f"박스 상단({box_hi:,.0f}원, 폭 {box_height:.1f}%) 돌파 후 리테스트")

    # Stage 2 + 52주 신고가 근처
    is_stage2 = False
    if len(df) >= 240 and not np.isnan(ma200.iloc[-1]) and not np.isnan(ma150.iloc[-1]):
        m50, m150, m200 = _safe_float(ma50.iloc[-1]), _safe_float(ma150.iloc[-1]), _safe_float(ma200.iloc[-1])
        hi_52w, lo_52w = _safe_float(high.iloc[-250:].max()), _safe_float(low.iloc[-250:].min())
        if cur_close > m50 > m150 > m200 and m200 > _safe_float(ma200.iloc[-21]) and cur_close >= lo_52w * 1.25 and cur_close >= hi_52w * 0.86:
            is_stage2 = True
            add_sig("STAGE2_HIGH", f"이평 정배열 Stage 2 & 52주 고점({hi_52w:,.0f}원) 대비 {(cur_close-hi_52w)/hi_52w*100:.1f}%")

    # Cup & Handle
    if len(df) >= 140:
        win = df.iloc[-140:]
        left_hi, cup_lo = _safe_float(win["high"].iloc[:35].max()), _safe_float(win["low"].iloc[25:105].min())
        right_hi, handle_lo = _safe_float(win["high"].iloc[100:128].max()), _safe_float(win["low"].iloc[122:].min())
        cup_depth = (left_hi - cup_lo) / left_hi * 100.0 if left_hi > 0 else 0
        handle_depth = (right_hi - handle_lo) / right_hi * 100.0 if right_hi > 0 else 99
        rim_ratio = right_hi / left_hi if left_hi > 0 else 0
        vol_handle, vol_cup = _safe_float(win["volume"].iloc[125:].mean()), _safe_float(win["volume"].iloc[60:125].mean())
        if 16.0 <= cup_depth <= 48.0 and 0.90 <= rim_ratio <= 1.08 and 2.5 <= handle_depth <= 13.5 and right_hi * 0.95 <= cur_close <= right_hi * 1.06 and (vol_cup == 0 or vol_handle <= vol_cup * 1.05):
            add_sig("CUP_HANDLE", f"컵 -{cup_depth:.1f}% / 핸들 -{handle_depth:.1f}% 피벗({right_hi:,.0f}원)")

    # Inverse Head & Shoulders
    if len(wdf) >= 35:
        wsub = wdf.iloc[-32:]
        ls, hd, rs = _safe_float(wsub["low"].iloc[0:10].min()), _safe_float(wsub["low"].iloc[10:21].min()), _safe_float(wsub["low"].iloc[21:30].min())
        neckline = max(_safe_float(wsub["high"].iloc[6:15].max()), _safe_float(wsub["high"].iloc[17:27].max()))
        shoulder_diff = abs(ls - rs) / max(ls, rs) * 100.0 if max(ls, rs) > 0 else 99
        if hd < ls * 0.94 and hd < rs * 0.94 and shoulder_diff <= 9.0:
            dist_neck = (cur_close - neckline) / neckline * 100.0 if neckline > 0 else -99
            if -3.0 <= dist_neck <= 6.5:
                add_sig("INV_HNS", f"주봉 역헤드앤숄더 넥라인({neckline:,.0f}원) 대비 {dist_neck:+.1f}%")

    # High Tight Flag
    if len(df) >= 75:
        surge_win, flag_win = df.iloc[-65:-15], df.iloc[-18:]
        s_lo, s_hi = _safe_float(surge_win["low"].min()), _safe_float(surge_win["high"].max())
        surge_pct = (s_hi - s_lo) / s_lo * 100.0 if s_lo > 0 else 0
        f_hi, f_lo = _safe_float(flag_win["high"].max()), _safe_float(flag_win["low"].min())
        flag_pullback = (f_hi - f_lo) / f_hi * 100.0 if f_hi > 0 else 99
        vol_flag, vol_surge = _safe_float(flag_win["volume"].mean()), _safe_float(surge_win["volume"].mean())
        if surge_pct >= 60.0 and flag_pullback <= 18.0 and cur_close >= f_hi * 0.94 and not is_pump_blocked and (vol_surge == 0 or vol_flag < vol_surge * 0.85):
            add_sig("HIGH_TIGHT_FLAG", f"선행 상승 +{surge_pct:.0f}% 후 타이트 조정(-{flag_pullback:.1f}%)")

    # Double Bottom + Undercut
    if len(df) >= 85:
        low1, mid_hi, low2 = _safe_float(df.iloc[-80:-35]["low"].min()), _safe_float(df.iloc[-45:-18]["high"].max()), _safe_float(df.iloc[-30:-3]["low"].min())
        if low1 > 0 and low1 * 0.93 <= low2 < low1 * 0.995 and mid_hi > low1 * 1.08 and cur_close > low1 * 1.02 and mid_hi * 0.93 <= cur_close <= mid_hi * 1.07:
            add_sig("DOUBLE_BOTTOM", f"2차 언더컷({low2:,.0f}원) 회복, 넥라인({mid_hi:,.0f}원) 테스트")

    # VCP
    if len(df) >= 200 and not np.isnan(ma50.iloc[-1]) and not np.isnan(ma200.iloc[-1]):
        r60 = (_safe_float(high.iloc[-60:].max()) - _safe_float(low.iloc[-60:].min())) / _safe_float(low.iloc[-60:].min()) * 100.0
        r25 = (_safe_float(high.iloc[-25:].max()) - _safe_float(low.iloc[-25:].min())) / _safe_float(low.iloc[-25:].min()) * 100.0
        r10 = (_safe_float(high.iloc[-10:].max()) - _safe_float(low.iloc[-10:].min())) / _safe_float(low.iloc[-10:].min()) * 100.0
        v10, v50 = _safe_float(vol.iloc[-10:].mean()), _safe_float(vol.iloc[-50:].mean())
        if cur_close > _safe_float(ma50.iloc[-1]) > _safe_float(ma200.iloc[-1]) and r60 > r25 > r10 and r10 <= 9.5 and r60 >= 14.0 and v50 > 0 and v10 < v50 * 0.82:
            add_sig("VCP", f"진폭 축소({r60:.0f}%→{r25:.0f}%→{r10:.1f}%) + 거래량 건조({v10/v50*100:.0f}%)")

    # Episodic Pivot
    if len(df) >= 30:
        vol20 = vol.rolling(20).mean()
        for idx in range(-10, 0):
            c_prev, c_idx, v20_prev = _safe_float(close.iloc[idx - 1]), _safe_float(close.iloc[idx]), _safe_float(vol20.iloc[idx - 1])
            day_ret = (c_idx - c_prev) / c_prev * 100.0 if c_prev > 0 else 0
            v_ratio = _safe_float(vol.iloc[idx]) / v20_prev if v20_prev > 0 else 0
            if day_ret >= 6.5 and v_ratio >= 2.8 and cur_close >= _safe_float(low.iloc[idx]) and cur_close >= ((_safe_float(open_s.iloc[idx]) + c_idx) / 2.0) * 0.97:
                add_sig("EPISODIC_PIVOT", f"거래량 {v_ratio:.1f}배 동반 +{day_ret:.1f}% 급등 후 지지 유지")
                break

    # Pocket Pivot
    if len(df) >= 60:
        down_mask = close.diff() < 0
        prev10_down_vols = vol.iloc[-11:-1][down_mask.iloc[-11:-1]]
        max_down_vol = _safe_float(prev10_down_vols.max()) if len(prev10_down_vols) > 0 else 0.0
        near_ma10 = abs(cur_close - _safe_float(ma10.iloc[-1])) / cur_close <= 0.045
        near_ma50 = abs(cur_close - _safe_float(ma50.iloc[-1])) / cur_close <= 0.055
        if change_pct > 0.8 and max_down_vol > 0 and _safe_float(vol.iloc[-1]) > max_down_vol * 1.05 and (near_ma10 or near_ma50) and cur_close >= _safe_float(ma50.iloc[-1]) * 0.97:
            add_sig("POCKET_PIVOT", f"이평 지지권 10일 최대 하락거래량 대비 {_safe_float(vol.iloc[-1])/max_down_vol:.1f}배 상승")

    # 200일선 위 RSI(2) 과매도
    if len(df) >= 200 and not np.isnan(ma200.iloc[-1]):
        if cur_close > _safe_float(ma200.iloc[-1]) * 1.01 and cur_rsi2 <= 10.0:
            add_sig("RSI2_PULLBACK", f"200일선({_safe_float(ma200.iloc[-1]):,.0f}원) 위 RSI(2)={cur_rsi2:.1f} 과매도")

    # OBV 신고가 돌파
    obv_breakout_hit = False
    if len(df) >= 70:
        price_hi60 = _safe_float(high.iloc[-61:-1].max())
        if obv_cur > obv_prev_hi60 and price_hi60 > 0:
            if price_hi60 * 0.80 < cur_close < price_hi60 * 0.985:
                obv_breakout_hit = True
                add_sig("OBV_BREAKOUT", f"주가 60일 고점 대비 {(cur_close-price_hi60)/price_hi60*100:.1f}%이나 OBV 선행 신고가 돌파", imminent_override=True)
            elif obv_rising and cur_pdi > cur_mdi:
                obv_breakout_hit = True
                add_sig("OBV_BREAKOUT", "OBV 60일 신고가 동반 돌파 + 20이평 상향(강한 수급 유입)")

    # Anchored VWAP 지지
    cur_avwap = _safe_float(avwap.iloc[-1])
    if cur_avwap > 0 and len(df) >= 30:
        dist_av = (cur_close - cur_avwap) / cur_avwap * 100.0
        if 0.0 <= dist_av <= 4.5 and (close.iloc[-15:-1] < avwap.iloc[-15:-1]).any():
            anc_str = avwap_anchor.strftime("%Y-%m-%d") if avwap_anchor is not None else ""
            add_sig("AVWAP_SUPPORT", f"저점({anc_str}) 기준 AVWAP({cur_avwap:,.0f}원) 돌파 +{dist_av:.1f}% 지지")

    # DMI 강세 추세 (v12.0: 데드크로스 임박·탄력 둔화 시 절대 강세 신호 부여 금지!)
    dmi_gc_hit = False
    if len(df) >= 40 and dmi_info["state"] in ("golden_cross", "strong_bull"):
        is_gc = (dmi_info["state"] == "golden_cross")
        dmi_gc_hit = True
        add_sig(
            "DMI_TREND_GC",
            f"+DI({cur_pdi:.1f}) > -DI({cur_mdi:.1f}) {'골든크로스' if is_gc else '강세 확산'} · ADX {cur_adx:.1f}",
            short_override="📊DMI골든" if is_gc else "📊DMI강세",
            imminent_override=is_gc,
            rarity_override=72 if is_gc else 50,
        )

    # 외국인 / 기관 수급
    foreign_warning = False
    if investor_flow:
        f5_eok = _safe_float(investor_flow.get("foreign_5d_eok"), 0.0)
        i5_eok = _safe_float(investor_flow.get("inst_5d_eok"), 0.0)
        r5_eok = _safe_float(investor_flow.get("retail_5d_eok"), 0.0)
        f_streak = int(investor_flow.get("foreign_streak", 0))
        hold_chg = _safe_float(investor_flow.get("foreign_hold_chg_5d"), 0.0)
        if investor_flow.get("is_foreign_buying"):
            add_sig("FOREIGN_BUY", f"외국인 {f'{f_streak}일 연속' if f_streak >= 2 else '5일 우위'} 순매수 ({f5_eok:+,.1f}억, 지분 {hold_chg:+.2f}%p)")
        if investor_flow.get("is_double_buying"):
            add_sig("FOREIGN_INST_DOUBLE", f"외국인({f5_eok:+,.1f}억)+기관({i5_eok:+,.1f}억) 동시 매집 · 개인({r5_eok:+,.1f}억) 소화")
        if investor_flow.get("is_foreign_dumping") or investor_flow.get("is_retail_trapped"):
            foreign_warning = True

    signals.sort(key=lambda s: (s["rarity_rank"], 1 if s["is_imminent"] else 0, s["pat_pts"]), reverse=True)

    catalyst_info = evaluate_awakening_catalyst(
        df, cur_close, high, vol, dmi_bull, obv_rising,
        investor_flow, weekly_ctx, double_ma_info, m240_ctx, rs_info, signals,
    )

    stop_loss, target_price, target_basis, target_pct, stop_pct, rr_ratio = compute_realistic_target_and_stop(
        df, cur_close, atr14, ma200, span_a, span_b, signals, weekly_ctx, is_stage2=is_stage2, dmi_bull=dmi_bull
    )

    ma20_val = _safe_float(ma20.iloc[-1], cur_close)
    disp20 = (cur_close - ma20_val) / ma20_val * 100.0 if ma20_val > 0 else 0.0

    bottom_forecast = compute_bottom_forecast(
        df, wdf, cur_close, ma20, ma60, ma120, ma200, wma200,
        span_a, span_b, avwap, rsi14, cur_rsi2, cur_wrsi, obv, signals,
        investor_flow=investor_flow,
    )

    # v16.5: 최근 강세 다이버전스 바닥 포착 시 정식 신호로 등록 (점수 누락 방지)
    div_chk = next((c for c in (bottom_forecast.get("checklist") or []) if "다이버전스" in str(c.get("name") or "")), None)
    if div_chk and div_chk.get("ok") and not daily_health["is_falling"]:
        add_sig("BOTTOM_DIV", f"최근 강세 다이버전스 바닥 확인 ({div_chk.get('detail', '')})")

    # ---------------------------------------------------------
    # v15.0 실전 스윙 100점 배점 (저PBR 편향 완전 제거 · 주도력/즉발돌파/거래활력 중심 · 고평가급등 방어)
    # ---------------------------------------------------------
    is_coiling_setup = bool(weekly_ctx.get("w_sq_on") or any(s["key"] in ("VCP", "TTM_SQUEEZE", "WEEKLY_SQUEEZE") for s in signals))
    liquidity_info = analyze_liquidity(df, revenue_eok, is_coiling=is_coiling_setup)

    deep_bottom_keys = {"W200_SUPPORT", "WRSI_OVERSOLD", "DOUBLE_BOTTOM", "INV_HNS", "WMACD_DEEP_GC", "BOTTOM_DIV"}
    has_deep_bottom = bool({s["key"] for s in signals} & deep_bottom_keys) or bottom_forecast["bottom_score"] >= 55

    is_bottom_value_play = bool(
        daily_health["cloud_state"] == "below"
        and has_deep_bottom
        and not daily_health["is_falling"]
        and not dmi_info["is_dead_cross"]
        and not dmi_info["is_imminent_dc"]
        and double_ma_info["state"] != "down"
        and not foreign_warning
    )

    # v16.2: 주봉은 과거 하락으로 훼손돼 있더라도, 현재 스퀴즈/돌파 반등이 살아있는 종목 판별!
    # -> 객관적 점수는 정상 부여하고, 롱롱이 매수 여부만 보수적 룰로 분리합니다.
    imm_cnt = sum(1 for s in signals if s.get('is_imminent'))
    has_active_rebound_breakout = bool(
        not daily_health["is_falling"]
        and double_ma_info["state"] != "down"
        and not dmi_info["is_imminent_dc"]
        and not dmi_info["is_dead_cross"]
        and (
            is_coiling_setup
            or weekly_ctx.get("w_sq_on")
            or weekly_ctx.get("w_sq_fired")
            or imm_cnt >= 1
            or daily_health["trend_state"] in ("uptrend", "healthy_pullback")
            or m240_ctx["severity"] in ("breakout", "healthy")
        )
    )

    # ---------------------------------------------------------
    # Pillar 1: 🏆 추세 · 상대강도(RS) 주도력 (Max 25점)
    # ---------------------------------------------------------
    p1_score, p1_tags = 0, []
    reg = weekly_ctx["regime"]
    if reg == "UPTREND":
        p1_score += 11 if weekly_ctx["w_dmi_bull"] else 10
        p1_tags.append("주봉상승")
    elif reg == "SQUEEZE_BASE":
        p1_score += 12 if weekly_ctx["w_sq_fired"] else (9 if weekly_ctx["w_sq_on"] else 7)
        p1_tags.append(f"주봉스퀴즈({weekly_ctx['w_sq_run']}주)" if weekly_ctx["w_sq_run"] >= 3 else "주봉횡보")
    elif reg == "BOTTOM_REVERSAL":
        p1_score += 9 if has_deep_bottom else 7
        p1_tags.append("주봉바닥권")
    elif reg == "NEUTRAL":
        p1_score += 5
        p1_tags.append("주봉중립")
    else:
        if has_active_rebound_breakout:
            if weekly_ctx.get("w_sq_on") and weekly_ctx.get("w_sq_run", 0) >= 8:
                p1_score += 10
                p1_tags.append(f"주봉롱스퀴즈({weekly_ctx['w_sq_run']}주)")
            elif is_coiling_setup and imm_cnt >= 1:
                p1_score += 9
                p1_tags.append("주봉약세·스퀴즈돌파")
            else:
                p1_score += 7
                p1_tags.append("주봉약세·단기돌파")
            if weekly_ctx.get("w_dmi_gc_imminent"):
                p1_score += 2
                p1_tags.append("주봉DMI골든임박")
        else:
            p1_score += 2 if weekly_ctx["w_damage_severity"] == "moderate" else 0
            p1_tags.append("주봉훼손")

    if weekly_ctx["w_above_cloud"]:
        p1_score += 3
        p1_tags.append("구름위")
    elif weekly_ctx["w_cloud_peek"] or weekly_ctx["w_in_cloud"]:
        p1_score += 1
    if weekly_ctx["w_damage_severity"] == "none":
        p1_score += 1
    if is_stage2 and not val_heat["is_parabolic"]:
        p1_score += 1

    # 코스피 대비 RS 주도력 (Max 9점 — 시장 주도주에 확실한 변별력 부여!)
    if rs_info["tier"] == "leader":
        p1_score += 6 if val_heat["is_parabolic"] else 9
        p1_tags.append(f"RS+{rs_info['rs_60d']:.0f}%")
    elif rs_info["tier"] == "outperform":
        p1_score += 6
        p1_tags.append(f"RS+{rs_info['rs_60d']:.0f}%")
    elif rs_info["tier"] == "inline":
        p1_score += 3
    else:
        p1_score += 2 if (reg == "BOTTOM_REVERSAL" or is_bottom_value_play or has_active_rebound_breakout) else 0
        p1_tags.append(f"RS{rs_info['rs_60d']:+.0f}%")

    p1_score = min(25, p1_score)
    p1_note = " · ".join(p1_tags)

    # ---------------------------------------------------------
    # Pillar 2: 🎯 즉발 돌파 · 핵심 패턴 · 손익비 (Max 25점 = 패턴/촉매 17 + 목표손익비 8)
    # ---------------------------------------------------------
    pat_list = sorted([s["pat_pts"] for s in signals if s["pat_pts"] > 0], reverse=True)
    if len(pat_list) >= 2:
        sig_pts = min(16, pat_list[0] + min(5, int(round(pat_list[1] * 0.38))))
    elif len(pat_list) == 1:
        sig_pts = min(14, pat_list[0])
    else:
        sig_pts = 2 if (dmi_info["is_post_dc_pullback"] or weekly_ctx["is_squeeze_or_base"]) else 0

    if catalyst_info["has_catalyst"]:
        sig_pts = min(17, sig_pts + 2)
    elif catalyst_info["is_quiet_sideways"] and not is_bottom_value_play:
        sig_pts = max(0, sig_pts - 3)  # 촉매 없는 지루한 횡보주는 패턴 점수 절제

    if daily_health["is_falling"] and not is_bottom_value_play:
        sig_pts = int(round(sig_pts * 0.5))

    active_crash_no_bottom = bool(daily_health["is_falling"] and not is_bottom_value_play)
    if active_crash_no_bottom or target_pct < 3.0 or rr_ratio < 0.8:
        rr_pts = 0
    elif target_pct >= 12.0 and rr_ratio >= 2.3:
        rr_pts = 8
    elif target_pct >= 8.0 and rr_ratio >= 1.8:
        rr_pts = 6
    elif target_pct >= 5.0 and rr_ratio >= 1.3:
        rr_pts = 4
    elif target_pct >= 3.5 and rr_ratio >= 1.0:
        rr_pts = 2
    else:
        rr_pts = 1

    p2_score = min(25, sig_pts + rr_pts)
    imminent_names = [s["short"] for s in signals if s["is_imminent"]][:2]
    p2_sig_txt = ", ".join(imminent_names) if imminent_names else ("눌림관찰" if dmi_info["is_post_dc_pullback"] else "돌파대기")
    p2_note = f"{p2_sig_txt} · 목표 +{target_pct:.1f}% (1:{rr_ratio})"

    # ---------------------------------------------------------
    # Pillar 3: 📊 일봉 · 240분 진입 타점 (Max 20점 = 일봉 13 + 240분 7)
    # ---------------------------------------------------------
    p3_daily = int(round(daily_health["score"] * (13.0 / 16.0)))
    if is_bottom_value_play and p3_daily < 9:
        p3_daily = min(10, p3_daily + 2)

    m240_sev = m240_ctx["severity"]
    if m240_sev == "breakout":
        p3_240 = 7
    elif m240_sev == "healthy":
        p3_240 = 6 if m240_ctx["dmi_bull"] else 5
    elif m240_sev == "neutral":
        p3_240 = 4
    elif m240_sev == "weak":
        p3_240 = 2
    else:
        p3_240 = 2 if (weekly_ctx["is_healthy"] and not m240_ctx["double_down"]) else (2 if is_bottom_value_play else 0)

    p3_score = min(20, p3_daily + p3_240)
    p3_note = f"일봉 {p3_daily}/13({daily_health['status'].split(' ', 1)[-1]}) · 240분 {p3_240}/7"

    # ---------------------------------------------------------
    # Pillar 4: 🌐 수급 · 거래량 활력 · 유동성 (Max 18점 = 수급 7 + OBV 4 + 거래활력/유동성 7)
    # ---------------------------------------------------------
    fl_pts, p4_tags = 3, []
    if investor_flow:
        if investor_flow.get("is_double_buying"):
            fl_pts = 7
            p4_tags.append("외인+기관 양매수")
        elif investor_flow.get("is_foreign_buying"):
            fl_pts = 6
            p4_tags.append(f"외인 +{investor_flow['foreign_5d_eok']:.0f}억")
        elif investor_flow.get("is_foreign_trimming"):
            fl_pts = 4
            p4_tags.append(f"고비중외인({investor_flow.get('foreign_hold_pct', 0):.0f}%)리밸런싱")
        elif investor_flow.get("is_retail_trapped"):
            fl_pts = 0
            p4_tags.append("외인이탈·개인물림")
        elif investor_flow.get("is_foreign_dumping"):
            fl_pts = 1
            p4_tags.append(f"외인이탈 {investor_flow['foreign_5d_eok']:.0f}억")
        elif investor_flow.get("foreign_5d_eok", 0) > 0:
            fl_pts = 5
            p4_tags.append("외인+")
        else:
            fl_pts = 3
            p4_tags.append("수급중립")
    else:
        p4_tags.append("수급대기")

    obv_pts = 4 if obv_breakout_hit else (3 if obv_rising else (2 if obv_above_ma20 else 1))

    # 유동성 체급(0~5) + 최근 5일 거래량 활력(0~2) = 최대 7점 (한산한 종목 상위권 독점 방지!)
    liq_base_map = {"rich": 5, "normal": 3, "thin": 1, "low": 0, "blocked": 0}
    liq_base = liq_base_map.get(liquidity_info["grade"], 2)
    v5_rat = float(liquidity_info.get("vol_5d_ratio", 1.0))
    vol_vital_pts = 2 if v5_rat >= 1.25 else (1 if v5_rat >= 0.90 else 0)
    liq_pts = min(7, liq_base + vol_vital_pts)
    p4_tags.append(f"거래 {liquidity_info['avg_tv_20d_eok']:.0f}억({int(round(v5_rat*100))}%)")

    p4_score = min(18, fl_pts + obv_pts + liq_pts)
    p4_note = " · ".join(p4_tags)

    # ---------------------------------------------------------
    # Pillar 5: 🛡️ 밸류 적정 · 급등과열 안전성 (Max 12점 = 밸류적정 5 + 과열안전 7)
    #   ★ 핵심 개편: 저PBR이라고 성장주보다 가산점을 더 주지 않음!
    #      적정 밸류(PER 5~35배 성장/우량주 공통) 모두 4~5점, 오직 거품 고평가만 0~1점!
    # ---------------------------------------------------------
    if not val_heat["available"]:
        val_fair_pts = 4
    elif val_heat["val_pts"] >= 5:
        val_fair_pts = 5   # 가치주든 적정 성장주든 동등 만점!
    elif val_heat["val_pts"] >= 3:
        val_fair_pts = 4
    elif val_heat["val_pts"] == 2:
        val_fair_pts = 2
    else:
        val_fair_pts = 0 if val_heat["is_overvalued"] else 1

    overheat_safe_pts = int(round(val_heat["overheat_pts"] * 0.7))  # 0~7
    p5_score = min(12, val_fair_pts + overheat_safe_pts)
    p5_note = f"밸류적정 {val_fair_pts}/5({val_heat['val_text']}) · 비과열 {overheat_safe_pts}/7"

    # ---------------------------------------------------------
    # ★ v15.0 Clean Risk Guardrails (중복 감점 없음! 진짜 위험 자리만 상한 + 보류)
    # ---------------------------------------------------------
    raw_total = p1_score + p2_score + p3_score + p4_score + p5_score
    penalties = []
    cap_candidates = []
    block_reasons = []

    if val_heat["is_crash_risk"]:
        c_val = val_heat["cap"] or 50
        cap_candidates.append((c_val, val_heat["status"]))
        block_reasons.append(val_heat["badge"] or "고평가·급등 낙폭 위험")
        penalties.append({"label": val_heat["status"], "pts": 0})
    elif val_heat["cap"] is not None:
        cap_candidates.append((val_heat["cap"], val_heat["status"]))
        penalties.append({"label": val_heat["status"], "pts": 0})

    if dmi_info["is_imminent_dc"]:
        cap_candidates.append((56, "고점 DMI 데드크로스 임박"))
        block_reasons.append("DMI 데드크로스 임박 (추격 위험)")
        penalties.append({"label": dmi_info["reason"], "pts": 0})
    elif dmi_info["is_dead_cross"] and not weekly_ctx["is_healthy"]:
        cap_candidates.append((56, "DMI 데드크로스 직후 매도 가속"))
        block_reasons.append("DMI 데드크로스 매도 가속")
        penalties.append({"label": dmi_info["reason"], "pts": 0})

    if double_ma_info["state"] == "down":
        cap_candidates.append((50, "일봉 120·200선 이중하락돌파"))
        block_reasons.append("일봉 120·200선 이중하락돌파")
        penalties.append({"label": double_ma_info["detail"], "pts": 0})
    if m240_ctx["double_down"] and not is_bottom_value_play and not dmi_info["is_post_dc_pullback"]:
        cap_candidates.append((54, f"{m240_ctx['source']} 120·200선 하락돌파"))
        block_reasons.append(f"{m240_ctx['source']} 120·200선 하락돌파")
    if daily_health["trend_state"] == "active_breakdown" and not is_bottom_value_play:
        cap_candidates.append((54, "일봉 구름 하단 급락 진행"))
        block_reasons.append("일봉 구름 하단 급락 진행")
    weekly_only_skip = False
    if weekly_ctx["w_damage_severity"] in ("critical", "high") and not is_bottom_value_play:
        if has_active_rebound_breakout:
            # v16.2: 단기 스퀴즈·돌파가 살아있으면 객관적 점수에 52점 강제 상한을 걸지 않음!
            # 롱롱이만 보수적 룰로 매수를 보류(패스)합니다.
            block_reasons.append("주봉 120·200주선 훼손 (롱롱이 보수적 패스)")
            weekly_only_skip = True
        else:
            cap_candidates.append((52, "주봉 120·200주선 훼손"))
            block_reasons.append("주봉 120·200주선 훼손")
    if foreign_warning:
        cap_candidates.append((58, "외국인 실질 이탈·수급 악화"))
        block_reasons.append("외국인 실질 이탈")
    if liquidity_info["grade"] == "low" and not (catalyst_info["has_catalyst"] and liquidity_info["today_vol_ratio"] >= 1.8):
        if is_coiling_setup or has_active_rebound_breakout:
            block_reasons.append(f"저유동성({liquidity_info['avg_tv_20d_eok']:.0f}억 · 롱롱이 보수적 패스)")
        else:
            cap_candidates.append((60, f"저유동성({liquidity_info['avg_tv_20d_eok']:.0f}억)"))
            block_reasons.append(f"저유동성({liquidity_info['avg_tv_20d_eok']:.0f}억)")

    cap_applied = None
    cap_reasons = []
    score = max(10, min(100, raw_total))

    if cap_candidates:
        min_cap = min(c[0] for c in cap_candidates)
        cap_reasons = [c[1] for c in cap_candidates]
        if score > min_cap:
            score = min_cap
            cap_applied = min_cap
        elif min_cap <= 58:
            cap_applied = min_cap

    # ★ v16.5 핵심: 롱롱이 기초 필터(저유동성 <20억, 초저변동, 단기급등 등)에 걸려도
    #    객관적 차트 점수를 35점으로 강제 삭감하지 않습니다! (롱롱이 매매금지 여부만 분리)
    if is_pump_blocked or is_ultra_safe_blocked:
        for ff in filter_flags:
            if ff not in block_reasons:
                block_reasons.insert(0, ff)

    grade = "S" if score >= 80 else ("A" if score >= 70 else ("B" if score >= 55 else ("C" if score >= 40 else "D")))
    allow_buy = bool(len(block_reasons) == 0 and not is_pump_blocked and not is_ultra_safe_blocked)

    if allow_buy and is_bottom_value_play:
        gate_mode, gate_status = "bottom_long", "💎 바닥반전 장기형 (매수 가능)"
    elif allow_buy and dmi_info["is_post_dc_pullback"]:
        gate_mode, gate_status = "pullback_watch", "🔄 주봉긍정 · 일봉 눌림조정 (지지선 대기)"
    elif allow_buy:
        gate_mode, gate_status = "trend", "✅ 5대 영역 검증 통과 (매수 가능)"
    elif (is_pump_blocked or is_ultra_safe_blocked) and cap_applied is None:
        gate_mode, gate_status = "longlong_skip", f"🤖 롱롱이 매매금지 ({filter_flags[0] if filter_flags else '기초필터'} · 차트 점수 정상 반영)"
    elif (weekly_only_skip or is_coiling_setup) and cap_applied is None:
        gate_mode, gate_status = "longlong_skip", f"🤖 롱롱이 보수적 패스 ({' · '.join(block_reasons[:2])} · 차트 점수 정상 반영)"
    else:
        gate_mode, gate_status = "blocked", f"⛔ 진입 보류 ({' · '.join(block_reasons[:2])})"

    mtf_gate = {
        "allow_buy": allow_buy, "mode": gate_mode,
        "is_bottom_long": is_bottom_value_play, "is_post_dc_pullback": bool(dmi_info["is_post_dc_pullback"]),
        "cap_applied": cap_applied, "block_reasons": [] if allow_buy else block_reasons, "status": gate_status,
    }

    score_breakdown = {
        "total": int(score), "grade": grade, "raw_total": int(raw_total),
        "penalty_total": 0, "sector_bonus": 0, "cap_applied": cap_applied, "cap_reasons": cap_reasons,
        "pillars": [
            {"name": "추세·RS주도력", "pts": p1_score, "max": 25, "note": p1_note},
            {"name": "돌파패턴·손익비", "pts": p2_score, "max": 25, "note": p2_note},
            {"name": "일봉·240분타점", "pts": p3_score, "max": 20, "note": p3_note},
            {"name": "수급·거래활력", "pts": p4_score, "max": 18, "note": p4_note},
            {"name": "밸류적정·안전", "pts": p5_score, "max": 12, "note": p5_note},
        ],
        "penalties": penalties,
        "summary_line": (
            f"[{grade}급] 추세·RS {p1_score}/25 · 돌파 {p2_score}/25 · 타점 {p3_score}/20 · 수급활력 {p4_score}/18 · 안전 {p5_score}/12"
            + (f" · 상한 {cap_applied}점" if cap_applied is not None else "")
        ),
    }

    expected_period = estimate_holding_period(signals, weekly_ctx=weekly_ctx)
    pullback_plan = compute_pullback_plan(
        cur_close, disp20, cur_rsi14, bottom_forecast, target_price, stop_loss, signals, weekly_ctx=weekly_ctx
    )

    cautions = []
    if not allow_buy:
        cautions.append(f"⛔ [진입 보류] {' / '.join(block_reasons[:3])}")
    elif is_bottom_value_play:
        cautions.append("💎 [바닥반전 장기형] 일봉 구름 아래 저점권 — 분할 매수 및 중장기(1~3개월) 호흡 권장")
    if val_heat["is_crash_risk"] or val_heat["is_overvalued"]:
        cautions.append(f"💎 {val_heat['status']}")
    if dmi_info["reason"]:
        cautions.append(f"📊 {dmi_info['reason']}")
    if liquidity_info["reason"]:
        cautions.append(f"💧 {liquidity_info['reason']}")
    if m240_ctx["reasons"] and not is_bottom_value_play:
        cautions.append(f"⏱️ {m240_ctx['reasons'][0]}")
    if daily_health["reasons"]:
        cautions.append(f"☁️ {daily_health['reasons'][0]}")
    if double_ma_info["state"] == "down":
        cautions.append(f"💀 {double_ma_info['detail']}")
    if disp20 >= 7.5:
        cautions.append(f"20일선 이격도 +{disp20:.1f}% — 추격보다 눌림목 대기 유리")
    cautions.append(f"손절선 {stop_loss:,.0f}원({stop_pct:.1f}%) 이탈 시 원칙 대응")

    sec_group = normalize_sector_group(sector)

    return {
        "code": code, "name": name, "sector": sector, "sector_group": sec_group,
        "sector_info": {
            "group": sec_group, "tier": "neutral", "bonus": 0, "label": f"⚪ {sec_group}",
            "strong_count": 0, "total_count": 1, "avg_rs_60d": rs_info["rs_60d"],
        },
        "revenue_eok": revenue_eok,
        "price": round(cur_close), "change_pct": round(change_pct, 2), "ret_5d": round(ret_5d, 2),
        "recent_5d": recent_5d, "atr_pct": round(atr_pct, 2), "disp20": round(disp20, 1),
        "avg_tv_eok": round(avg_tv_20d / 1e8, 1),
        "rsi14": round(cur_rsi14, 1), "rsi2": round(cur_rsi2, 1), "wrsi14": round(cur_wrsi, 1),
        "pdi": round(cur_pdi, 1), "mdi": round(cur_mdi, 1), "adx": round(cur_adx, 1),
        "dmi_bull": dmi_bull, "dmi_bear_warning": dmi_bear_warning, "dmi_status": dmi_status,
        "dmi_info": dmi_info, "liquidity_info": liquidity_info, "val_heat": val_heat, "grade": grade,
        "obv_rising": obv_rising, "obv_above_ma20": obv_above_ma20, "obv_status": obv_status,
        "ma20": round(ma20_val), "ma60": round(_safe_float(ma60.iloc[-1], cur_close)),
        "ma120": round(ma120_val), "ma200": round(ma200_val),
        "wma120": weekly_ctx["wma120"], "wma200": weekly_ctx["wma200"],
        "weekly_ctx": weekly_ctx,
        "daily_health": daily_health,
        "m240_ctx": m240_ctx,
        "mtf_gate": mtf_gate,
        "double_ma_info": double_ma_info,
        "rs_info": rs_info,
        "catalyst_info": catalyst_info,
        "long_ma_damage": long_ma_damage,
        "avwap": round(cur_avwap),
        "cloud_status": cloud_status,
        "score": int(score),
        "score_breakdown": score_breakdown,
        "signal_count": len(signals),
        "imminent_count": sum(1 for s in signals if s["is_imminent"]),
        "max_rarity_rank": max((s["rarity_rank"] for s in signals), default=0),
        "signals": signals,
        "stop_loss": round(stop_loss), "target_price": round(target_price), "target_basis": target_basis,
        "target_pct": target_pct, "stop_pct": stop_pct, "rr_ratio": rr_ratio,
        "expected_period": expected_period,
        "bottom_forecast": bottom_forecast,
        "pullback_plan": pullback_plan,
        "investor_flow": investor_flow,
        "foreign_warning": foreign_warning,
        "is_blocked": bool(is_pump_blocked or is_ultra_safe_blocked),
        "is_pump_blocked": bool(is_pump_blocked),
        "is_ultra_safe_blocked": bool(is_ultra_safe_blocked),
        "filter_flags": filter_flags,
        "cautions": cautions,
    }


def apply_universe_cross_analysis(results):
    if not results:
        return results, []

    rs_vals = sorted([r["rs_info"]["rs_excess"] for r in results if r.get("rs_info", {}).get("available")])
    if len(rs_vals) >= 5:
        n_rs = len(rs_vals)
        for r in results:
            if r.get("rs_info", {}).get("available"):
                ex = r["rs_info"]["rs_excess"]
                rank_idx = sum(1 for v in rs_vals if v <= ex)
                r["rs_info"]["rs_rank"] = max(1, min(99, int(round(rank_idx / n_rs * 99))))

    groups = {}
    for r in results:
        g = r.get("sector_group") or normalize_sector_group(r.get("sector", ""))
        groups.setdefault(g, []).append(r)

    sector_board = []
    for g, items in groups.items():
        valid = [x for x in items if not x["is_blocked"]]
        cnt = len(valid)
        if cnt == 0:
            continue
        strong_cnt = sum(1 for x in valid if x["score"] >= 60 and x.get("mtf_gate", {}).get("allow_buy", True))
        for_buy_cnt = sum(1 for x in valid if (x.get("investor_flow") or {}).get("foreign_5d_eok", 0) > 0)
        for_ratio = for_buy_cnt / cnt
        avg_score = round(sum(x["score"] for x in valid) / cnt, 1)
        avg_rs60 = round(sum(x["rs_info"]["rs_60d"] for x in valid) / cnt, 1)
        tot_for_5d = round(sum((x.get("investor_flow") or {}).get("foreign_5d_eok", 0.0) for x in valid), 1)

        if cnt >= 2 and strong_cnt >= 2 and for_ratio >= 0.5 and avg_rs60 >= 1.5:
            tier, bonus, lbl = "leading", 5, f"🔥 주도섹터({g})"
        elif cnt >= 2 and (strong_cnt >= 2 or (avg_rs60 >= 3.5 and for_ratio >= 0.5)):
            tier, bonus, lbl = "strong", 3, f"🟢 강세섹터({g})"
        elif cnt >= 2 and for_ratio <= 0.25 and avg_rs60 <= -4.0:
            tier, bonus, lbl = "weak", -3, f"❄️ 소외섹터({g})"
        else:
            tier, bonus, lbl = "neutral", 0, f"⚪ {g}"

        sector_board.append({
            "group": g, "tier": tier, "bonus": bonus, "label": lbl,
            "strong_count": strong_cnt, "total_count": cnt, "foreign_buy_ratio": round(for_ratio * 100),
            "avg_score": avg_score, "avg_rs_60d": avg_rs60, "foreign_5d_eok": tot_for_5d,
        })

        for x in items:
            x["sector_info"] = {
                "group": g, "tier": tier, "bonus": bonus, "label": lbl,
                "strong_count": strong_cnt, "total_count": cnt, "foreign_buy_ratio": round(for_ratio * 100), "avg_rs_60d": avg_rs60,
            }
            if bonus != 0:
                # v16.6: Allow sector bonus on valid trend AND longlong_skip (when no hard risk cap), matching /api/chart 100%!
                gate_m = x.get("mtf_gate", {})
                if bonus > 0 and ((not gate_m.get("allow_buy", True) and gate_m.get("mode") != "longlong_skip") or x["score_breakdown"].get("cap_applied") is not None):
                    continue
                adj = 3 if bonus >= 5 else (2 if bonus > 0 else -2)
                x["score"] = max(10, min(100, x["score"] + adj))
                g_new = "S" if x["score"] >= 80 else ("A" if x["score"] >= 70 else ("B" if x["score"] >= 55 else ("C" if x["score"] >= 40 else "D")))
                x["grade"] = g_new
                sb = x["score_breakdown"]
                sb["total"] = x["score"]
                sb["grade"] = g_new
                sb["sector_bonus"] = adj
                if adj > 0:
                    sb["summary_line"] += f" · 주도섹터 +{adj}"
                else:
                    sb["summary_line"] += f" · 소외섹터 {adj}"

    sector_board.sort(key=lambda s: (s["bonus"], s["strong_count"], s["avg_rs_60d"]), reverse=True)
    return results, sector_board


def analyze_market_breadth(ohlcv_map, kospi_df=None, kosdaq_df=None, vix_df=None, market_investor=None, breadth_agg=None):
    signals, stats = [], {}

    adv_counts, tot_counts, up_vols, tot_vols = {}, {}, {}, {}
    sample_n = 0
    if ohlcv_map and len(ohlcv_map) >= 15:
        sample_n = len(ohlcv_map)
        for code, df in ohlcv_map.items():
            if len(df) < 30:
                continue
            sub = df.iloc[-35:]
            chg = sub["close"].diff()
            for dt, c_val in chg.items():
                if pd.isna(c_val):
                    continue
                d_str = dt.strftime("%Y-%m-%d")
                tot_counts[d_str] = tot_counts.get(d_str, 0) + 1
                v_val = _safe_float(sub.loc[dt, "volume"]) * _safe_float(sub.loc[dt, "close"])
                tot_vols[d_str] = tot_vols.get(d_str, 0.0) + v_val
                if c_val > 0:
                    adv_counts[d_str] = adv_counts.get(d_str, 0) + 1
                    up_vols[d_str] = up_vols.get(d_str, 0.0) + v_val
    elif breadth_agg and isinstance(breadth_agg, dict):
        for d_str, vals in breadth_agg.items():
            if isinstance(vals, (list, tuple)) and len(vals) >= 4:
                adv_counts[d_str] = int(vals[0])
                tot_counts[d_str] = int(vals[1])
                up_vols[d_str] = float(vals[2])
                tot_vols[d_str] = float(vals[3])
        if tot_counts:
            sample_n = max(tot_counts.values())

    if tot_counts and sample_n >= 15:
        dates = sorted(tot_counts.keys())
        dates = [d for d in dates if tot_counts[d] >= max(10, int(sample_n * 0.5))]
        if len(dates) >= 15:
            ratios = pd.Series([adv_counts.get(d, 0) / tot_counts[d] for d in dates], index=dates)
            zbt_ema = ratios.ewm(span=10, adjust=False).mean()
            cur_zbt = _safe_float(zbt_ema.iloc[-1])
            min_10d = _safe_float(zbt_ema.iloc[-11:-1].min())
            stats["zbt_ema"] = round(cur_zbt * 100.0, 1)
            stats["adv_ratio_today"] = round(_safe_float(ratios.iloc[-1]) * 100.0, 1)
            signals.append({
                "key": "ZBT", "name": "Zweig Breadth Thrust", "win_rate": "90~100%",
                "active": bool((min_10d < 0.40) and (cur_zbt > 0.615)),
                "value": f"10일 EMA {cur_zbt*100:.1f}% (10일 최저 {min_10d*100:.1f}%)",
                "desc": "40% 미만에서 10거래일 내 61.5% 돌파 시 초강력 강세장 신호",
            })

            up_vol_ratios = [up_vols.get(d, 0.0) / tot_vols[d] if tot_vols[d] > 0 else 0.5 for d in dates[-10:]]
            high_up_days = sum(1 for r in up_vol_ratios if r >= 0.85)
            cur_up_vol = up_vol_ratios[-1] * 100.0
            adv_5d = sum(adv_counts.get(d, 0) for d in dates[-5:])
            dec_5d = sum(tot_counts.get(d, 0) - adv_counts.get(d, 0) for d in dates[-5:])
            whaley_ratio = adv_5d / max(dec_5d, 1)
            signals.append({
                "key": "WHALEY_90", "name": "Whaley Thrust / 90% 상승거래대금", "win_rate": "85~95%",
                "active": bool((high_up_days >= 2) or (whaley_ratio >= 2.0)),
                "value": f"5일 상승/하락비 {whaley_ratio:.2f}x · 당일 상승대금 {cur_up_vol:.0f}%",
                "desc": "5일 상승종목이 하락의 2배 이상 또는 85~90% 상승거래대금일 연속 출현",
            })

    ftd_active, ftd_details = False, []
    for idx_name, idf in [("KOSPI", kospi_df), ("KOSDAQ", kosdaq_df)]:
        if idf is None or len(idf) < 30:
            continue
        sub = idf.iloc[-25:]
        cur_p = _safe_float(sub["close"].iloc[-1])
        stats[idx_name.lower()] = round(cur_p, 2)
        low_pos = int(np.argmin(sub["low"].values))
        days_since_low = (len(sub) - 1) - low_pos
        found_idx_ftd = False
        if 3 <= days_since_low <= 12:
            for k in range(max(low_pos + 3, 1), len(sub)):
                ret = (_safe_float(sub["close"].iloc[k]) - _safe_float(sub["close"].iloc[k - 1])) / _safe_float(sub["close"].iloc[k - 1]) * 100.0
                if ret >= 1.25 and _safe_float(sub["volume"].iloc[k]) > _safe_float(sub["volume"].iloc[k - 1]):
                    found_idx_ftd, ftd_active = True, True
                    ftd_details.append(f"{idx_name} FTD 포착 (+{ret:.2f}%, 저점+{k-low_pos}일)")
                    break
        if not found_idx_ftd:
            ret_last = (_safe_float(sub["close"].iloc[-1]) - _safe_float(sub["close"].iloc[-2])) / _safe_float(sub["close"].iloc[-2]) * 100.0
            ftd_details.append(f"{idx_name} {cur_p:,.1f} ({ret_last:+.2f}%)")

    signals.append({
        "key": "FTD", "name": "Follow-Through Day (추세추종일)", "win_rate": "65~75%",
        "active": bool(ftd_active), "value": " / ".join(ftd_details) if ftd_details else "지수 데이터 대기",
        "desc": "저점 반등 4일차 이후 지수 +1.25%↑ + 거래량 증가 시 바닥 전환 확인",
    })

    vix_active, vix_val_str = False, "VIX 연결 대기"
    if vix_df is not None and len(vix_df) >= 25:
        vc = vix_df["close"]
        vup = vc.rolling(20).mean() + 2.0 * vc.rolling(20).std()
        cur_vix = _safe_float(vc.iloc[-1])
        recent_spike = ((vc.iloc[-10:-1] > vup.iloc[-10:-1]) | (vc.iloc[-10:-1] >= 28.0)).any()
        back_inside = cur_vix < _safe_float(vup.iloc[-1]) and cur_vix < _safe_float(vc.iloc[-10:-1].max()) * 0.92
        vix_active = bool(recent_spike and back_inside)
        stats["vix"] = round(cur_vix, 2)
        vix_val_str = f"VIX {cur_vix:.2f} (20일 상단 {_safe_float(vup.iloc[-1]):.2f})"

    signals.append({
        "key": "VIX_RETURN", "name": "VIX 극단치 돌파 후 밴드 복귀", "win_rate": "75~85%",
        "active": bool(vix_active), "value": vix_val_str,
        "desc": "공포지수 급등(상단밴드/28↑) 후 밴드 내부 복귀 시 투매 정점 통과",
    })

    mi = market_investor or {}
    kp, kd = mi.get("KOSPI"), mi.get("KOSDAQ")
    if kp or kd:
        kp_f, kd_f = (kp["foreign"] if kp else 0), (kd["foreign"] if kd else 0)
        val_parts = []
        if kp:
            val_parts.append(f"코스피 외인 {kp_f:+,}억 · 기관 {kp['inst']:+,}억 · 개인 {kp['retail']:+,}억")
        if kd:
            val_parts.append(f"코스닥 외인 {kd_f:+,}억 · 기관 {kd['inst']:+,}억")
        signals.append({
            "key": "KR_FOREIGN_FLOW", "name": "🌐 한국장 외국인·기관 당일 수급", "win_rate": "핵심수급",
            "active": bool((kp_f >= 1500) or (kp_f > 0 and kd_f > 0)),
            "value": " / ".join(val_parts), "desc": "코스피·코스닥 외국인 동반 순매수 시 추세 돌파 신뢰도 대폭 상승",
        })

    active_cnt = sum(1 for s in signals if s["active"])
    regime = "강세 전환/우호" if active_cnt >= 1 else "중립/선별 대응"
    if stats.get("vix", 18) >= 30 and not vix_active:
        regime = "변동성 경계(현금 우선)"

    return {"regime": regime, "active_count": active_cnt, "signals": signals, "stats": stats, "market_investor": mi}


def resample_monthly(df):
    if df is None or df.empty:
        return df
    tmp = df.copy()
    tmp["_ym"] = tmp.index.to_period("M")
    g = tmp.groupby("_ym", sort=True)
    m = pd.DataFrame({
        "open": g["open"].first(),
        "high": g["high"].max(),
        "low": g["low"].min(),
        "close": g["close"].last(),
        "volume": g["volume"].sum(),
    }).dropna(subset=["close"])
    m.index = [p.to_timestamp(how="end").normalize() for p in m.index]
    m.index.name = "date"
    return m


def build_chart_payload(df, timeframe="day", df_240m=None, df_month=None):
    """
    Supports timeframe in ("240m", "day", "week", "month").
    """
    if timeframe == "240m":
        if df_240m is not None and len(df_240m) >= 30:
            full_df = df_240m.copy()
            is_intraday = True
        else:
            return build_chart_payload(df, timeframe="day", df_240m=None)
    elif timeframe == "month":
        if df_month is not None and len(df_month) >= 12:
            full_df = df_month.copy()
        elif df is not None and not df.empty:
            full_df = resample_monthly(df)
        else:
            return {}
        is_intraday = False
    else:
        if df is None or df.empty:
            return {}
        full_df = resample_weekly(df) if timeframe == "week" else df.copy()
        is_intraday = False

    close, high, low, vol = full_df["close"], full_df["high"], full_df["low"], full_df["volume"]

    ma5 = close.rolling(5).mean()
    ma20, ma60, ma120, ma200 = close.rolling(20).mean(), close.rolling(60).mean(), close.rolling(120).mean(), close.rolling(200).mean()
    bb_up, bb_dn, kc_up, kc_dn, squeeze_on, sq_mom = calc_ttm_squeeze(full_df)
    pdi_s, mdi_s, adx_s = calc_dmi(full_df, 14)
    tenkan, kijun, span_a, span_b, span_a_raw, span_b_raw = calc_ichimoku(full_df)
    avwap, _ = calc_anchored_vwap(full_df, lookback=min(120, len(full_df)))
    rsi14, obv = calc_rsi(close, 14), calc_obv(full_df)

    vis_n = 260 if is_intraday else (220 if timeframe == "day" else (200 if timeframe == "week" else 160))
    cdf = full_df.iloc[-vis_n:]
    vis_idx = cdf.index
    prev_close_series = close.shift(1).reindex(vis_idx)
    sa_vis, sb_vis = span_a.reindex(vis_idx), span_b.reindex(vis_idx)

    def fmt_t(dt):
        return _to_pseudo_utc_ts(dt) if is_intraday else dt.strftime("%Y-%m-%d")

    def fmt_lbl(dt):
        return dt.strftime("%Y-%m-%d %H:%M") if is_intraday else dt.strftime("%Y-%m-%d")

    def to_line(series):
        sub = series.reindex(vis_idx)
        out = []
        for dt, val in sub.items():
            if pd.notna(val) and not np.isinf(val):
                out.append({"time": fmt_t(dt), "value": round(float(val), 2)})
        return out

    pdi_s_vis = pdi_s.reindex(vis_idx)
    mdi_s_vis = mdi_s.reindex(vis_idx)
    adx_s_vis = adx_s.reindex(vis_idx)

    candles, volumes = [], []
    for dt, row in cdf.iterrows():
        t, lbl = fmt_t(dt), fmt_lbl(dt)
        o, h, l, c, v = _safe_float(row["open"]), _safe_float(row["high"]), _safe_float(row["low"]), _safe_float(row["close"]), _safe_float(row["volume"])
        pc = _safe_float(prev_close_series.loc[dt], o)
        sa_v = round(float(sa_vis.loc[dt]), 0) if pd.notna(sa_vis.loc[dt]) else None
        sb_v = round(float(sb_vis.loc[dt]), 0) if pd.notna(sb_vis.loc[dt]) else None
        pv = round(float(pdi_s_vis.loc[dt]), 1) if pd.notna(pdi_s_vis.loc[dt]) else None
        mv = round(float(mdi_s_vis.loc[dt]), 1) if pd.notna(mdi_s_vis.loc[dt]) else None
        av = round(float(adx_s_vis.loc[dt]), 1) if pd.notna(adx_s_vis.loc[dt]) else None
        is_bull_std = (c > o) or (c == o and c >= pc)
        candles.append({
            "time": t, "label_time": lbl, "open": o, "high": h, "low": l, "close": c,
            "prev_close": pc, "volume": v, "span_a": sa_v, "span_b": sb_v,
            "pdi": pv, "mdi": mv, "adx": av,
        })
        volumes.append({"time": t, "value": v, "color": "rgba(220, 38, 38, 0.35)" if is_bull_std else "rgba(37, 99, 235, 0.35)"})

    cloud_points = []
    for dt in vis_idx:
        a, b = sa_vis.loc[dt], sb_vis.loc[dt]
        if pd.notna(a) and pd.notna(b):
            cloud_points.append({"time": fmt_t(dt), "spanA": round(float(a), 2), "spanB": round(float(b), 2)})

    # v11.0 Future 25-bar Ichimoku Cloud projection (exact match to shift(25)!)
    last_dt = vis_idx[-1]
    if is_intraday:
        hrs_all = full_df.index.hour
        has_nxt = bool(((hrs_all == 8) | (hrs_all >= 16)).any())
        sess_hours = [8, 12, 16] if has_nxt else [9, 11, 13]
        chart_mode_label = "240분봉 · 통합 3봉/일 (일목 25봉선행)" if has_nxt else "240분봉 · 토스 3봉/일 주기보정 (일목 25봉선행)"

        future_dates = []
        cur_d = pd.Timestamp(last_dt)
        while len(future_dates) < 25:
            next_h = next((sh for sh in sess_hours if sh > cur_d.hour), None)
            if next_h is not None:
                cur_d = cur_d.normalize() + pd.Timedelta(hours=next_h)
            else:
                next_bd = cur_d.normalize() + pd.Timedelta(days=1)
                while next_bd.weekday() >= 5:
                    next_bd += pd.Timedelta(days=1)
                cur_d = next_bd + pd.Timedelta(hours=sess_hours[0])
            future_dates.append(cur_d)
    elif timeframe == "week":
        chart_mode_label = "주봉 · 일목(9,26,52 · 25봉선행)"
        future_dates = list(pd.date_range(last_dt + pd.Timedelta(days=7), periods=25, freq="W-FRI"))
    elif timeframe == "month":
        chart_mode_label = "월봉 · 일목(9,26,52 · 25봉선행)"
        base_ts = pd.Timestamp(last_dt).normalize()
        future_dates = [base_ts + pd.DateOffset(months=k) for k in range(1, 26)]
    else:
        chart_mode_label = "일봉 · 일목(9,26,52 · 25봉선행)"
        future_dates = list(pd.bdate_range(last_dt + pd.Timedelta(days=1), periods=25))

    tail_a, tail_b = span_a_raw.iloc[-25:].values, span_b_raw.iloc[-25:].values
    for i in range(min(len(future_dates), len(tail_a))):
        if pd.notna(tail_a[i]) and pd.notna(tail_b[i]):
            cloud_points.append({"time": fmt_t(future_dates[i]), "spanA": round(float(tail_a[i]), 2), "spanB": round(float(tail_b[i]), 2)})

    sq_vis = squeeze_on.reindex(vis_idx).fillna(False).values
    mom_vis = sq_mom.reindex(vis_idx).fillna(0.0).values
    bb_up_vis, bb_dn_vis = bb_up.reindex(vis_idx).values, bb_dn.reindex(vis_idx).values
    kc_up_vis, kc_dn_vis = kc_up.reindex(vis_idx).values, kc_dn.reindex(vis_idx).values
    pdi_vis, mdi_vis = pdi_s.reindex(vis_idx).fillna(0.0).values, mdi_s.reindex(vis_idx).fillna(0.0).values
    rsi14_vis, obv_vis = rsi14.reindex(vis_idx).fillna(50.0).values, obv.reindex(vis_idx).fillna(0.0).values
    ma20_vis, ma120_vis, ma200_vis = ma20.reindex(vis_idx).values, ma120.reindex(vis_idx).values, ma200.reindex(vis_idx).values
    vol20_vis = vol.rolling(20).mean().reindex(vis_idx).values
    c_vis, o_vis, h_vis, l_vis, v_vis = cdf["close"].values, cdf["open"].values, cdf["high"].values, cdf["low"].values, cdf["volume"].values
    sa_arr, sb_arr = sa_vis.values, sb_vis.values

    # v16.4 Timeframe-Aware Squeeze, Double-Cross, Bottom & Cloud Marker Engine
    # (Fixes missed Weekly/Monthly squeeze breakouts like Celltrion 2nd monthly breakout!)
    ma60_vis = ma60.reindex(vis_idx).values
    is_wm = timeframe in ("week", "month")

    # v16.6 Unified Multi-Timeframe Squeeze Engine (240m · 일봉 · 주봉 · 월봉 전체 보정)
    sq_eff = sq_vis.copy()
    blip_hi_tol = 1.03 if is_wm else 1.02
    blip_lo_tol = 0.97 if is_wm else 0.98
    for i in range(1, len(vis_idx) - 1):
        if (not sq_eff[i]) and sq_eff[i - 1] and sq_eff[i + 1]:
            if pd.notna(bb_up_vis[i]) and pd.notna(kc_up_vis[i]) and bb_up_vis[i] <= kc_up_vis[i] * blip_hi_tol and bb_dn_vis[i] >= kc_dn_vis[i] * blip_lo_tol:
                sq_eff[i] = True

    min_sq_bars = 2 if timeframe == "month" else 3
    squeeze_spans, run_start = [], None
    for i in range(len(vis_idx)):
        if sq_eff[i]:
            if run_start is None:
                run_start = i
        else:
            if run_start is not None:
                if i - run_start >= min_sq_bars:
                    squeeze_spans.append((run_start, i - 1))
                run_start = None
    if run_start is not None and len(vis_idx) - run_start >= min_sq_bars:
        squeeze_spans.append((run_start, len(vis_idx) - 1))

    in_valid_sq, sq_run_len = np.zeros(len(vis_idx), dtype=bool), np.zeros(len(vis_idx), dtype=int)
    for st, ed in squeeze_spans:
        in_valid_sq[st:ed + 1] = True
        for k in range(st, ed + 1):
            sq_run_len[k] = k - st + 1

    squeeze_zones = [
        {"time": fmt_t(dt), "inSqueeze": bool(in_valid_sq[i]), "runLen": int(sq_run_len[i]), "momUp": bool(mom_vis[i] >= 0), "refPrice": round(float(c_vis[i]), 2)}
        for i, dt in enumerate(vis_idx)
    ]

    unit_lbl = "개월" if timeframe == "month" else ("주" if timeframe == "week" else "봉")
    squeeze_markers = []
    marked_sq_times = set()

    for st, ed in squeeze_spans:
        span_len = ed - st + 1
        recent_st = max(st, ed - (6 if is_wm else 10))
        sq_box_hi = float(np.max(h_vis[recent_st:ed + 1]))
        sq_box_lo = float(np.min(l_vis[recent_st:ed + 1]))
        sq_close_hi = float(np.max(c_vis[recent_st:ed + 1]))

        if ed == len(vis_idx) - 1:
            # v16.6: Check live upward breakout on ALL 4 timeframes (240m/day/week/month) when latest bar breaks recent close box & BB upper
            c_cur, o_cur, h_cur = c_vis[ed], o_vis[ed], h_vis[ed]
            c_prv = c_vis[ed - 1] if ed > 0 else c_cur
            chg_cur = (c_cur - c_prv) / max(c_prv, 1) * 100.0
            prev_close_hi = float(np.max(c_vis[recent_st:ed])) if ed > recent_st else sq_close_hi
            bb_u_cur, kc_u_cur = bb_up_vis[ed], kc_up_vis[ed]
            mom_ok_cur = (ed > 0) and (mom_vis[ed] > 0 or mom_vis[ed] > mom_vis[ed - 1])
            bull_cur = (c_cur > c_prv) and (c_cur >= o_cur or chg_cur >= 2.0)
            min_chg_live = 4.0 if timeframe == "month" else (2.5 if timeframe == "week" else (1.2 if is_intraday else 1.8))
            broke_recent_cur = (c_cur >= prev_close_hi * 1.004) and (chg_cur >= min_chg_live)
            pierced_bb_cur = (pd.notna(bb_u_cur) and c_cur >= bb_u_cur * 0.992) or (pd.notna(kc_u_cur) and c_cur >= kc_u_cur * 0.985)
            live_fire_up = (ed > 0) and mom_ok_cur and bull_cur and (broke_recent_cur or (c_cur >= prev_close_hi * 0.99 and pierced_bb_cur))
            t_ed = fmt_t(vis_idx[ed])
            if live_fire_up:
                squeeze_markers.append({"time": t_ed, "position": "belowBar", "color": "#dc2626", "shape": "arrowUp", "text": f"🚀스퀴즈돌파({span_len}{unit_lbl})"})
            else:
                squeeze_markers.append({"time": t_ed, "position": "belowBar", "color": "#d97706", "shape": "circle", "text": f"🟧응축중({span_len}{unit_lbl})"})
            marked_sq_times.add(t_ed)
            continue

        max_rel_win = 6 if timeframe == "month" else (5 if timeframe == "week" else 4)
        for rel_idx in range(ed + 1, min(ed + max_rel_win, len(vis_idx))):
            if rel_idx <= 0:
                continue
            t_rel = fmt_t(vis_idx[rel_idx])
            if t_rel in marked_sq_times:
                continue
            bb_u, bb_d, kc_u, kc_d, v20 = bb_up_vis[rel_idx], bb_dn_vis[rel_idx], kc_up_vis[rel_idx], kc_dn_vis[rel_idx], vol20_vis[rel_idx]
            m20_r = ma20_vis[rel_idx]
            chg_r = (c_vis[rel_idx] - c_vis[rel_idx - 1]) / max(c_vis[rel_idx - 1], 1) * 100.0
            is_live_last = (rel_idx == len(vis_idx) - 1)

            bull_candle = (c_vis[rel_idx] > c_vis[rel_idx - 1]) and (c_vis[rel_idx] >= o_vis[rel_idx] or chg_r >= (1.5 if is_intraday else 2.0))

            if is_wm:
                mom_rising_wm = (
                    mom_vis[rel_idx] > 0
                    or (mom_vis[rel_idx] > mom_vis[rel_idx - 1] and (
                        (pd.notna(m20_r) and c_vis[rel_idx] >= m20_r * 0.98)
                        or (chg_r >= 4.0 and c_vis[rel_idx] > o_vis[rel_idx])
                    ))
                )
                pierced_upper = (
                    (pd.notna(bb_u) and h_vis[rel_idx] >= bb_u * 0.955)
                    or (pd.notna(kc_u) and c_vis[rel_idx] >= kc_u * 0.975)
                    or (pd.notna(bb_u) and pd.notna(kc_u) and bb_u >= kc_u and c_vis[rel_idx] > o_vis[rel_idx])
                )
                broke_box_hi = (c_vis[rel_idx] >= sq_close_hi * 0.99) or (h_vis[rel_idx] >= sq_box_hi * 0.985)
                dmi_ok = (pdi_vis[rel_idx] >= mdi_vis[rel_idx] * 0.72) or (pdi_vis[rel_idx] > pdi_vis[rel_idx - 1] + 0.3)
                vol_or_obv_ok = (
                    is_live_last
                    or (pd.notna(v20) and v20 > 0 and v_vis[rel_idx] >= v20 * 0.85)
                    or (obv_vis[rel_idx] > obv_vis[rel_idx - 1])
                    or chg_r >= 3.0
                )
                if mom_rising_wm and bull_candle and (broke_box_hi or pierced_upper) and dmi_ok and vol_or_obv_ok:
                    squeeze_markers.append({"time": t_rel, "position": "belowBar", "color": "#dc2626", "shape": "arrowUp", "text": f"🚀스퀴즈돌파({span_len}{unit_lbl})"})
                    marked_sq_times.add(t_rel)
                    break
            else:
                # Daily & 240m: avoid false negatives from 1-bar momentum lag or slight dip in partial bar volume
                mom_ok_d = (
                    (mom_vis[rel_idx] > 0)
                    or (mom_vis[rel_idx] > mom_vis[rel_idx - 1] and pd.notna(m20_r) and c_vis[rel_idx] >= m20_r * 0.995)
                )
                pierced_upper = (
                    (pd.notna(bb_u) and h_vis[rel_idx] >= bb_u * 0.98)
                    or (pd.notna(kc_u) and c_vis[rel_idx] >= kc_u * 0.988)
                    or (pd.notna(bb_u) and pd.notna(kc_u) and bb_u >= kc_u and c_vis[rel_idx] >= sq_close_hi)
                )
                broke_box_hi = (c_vis[rel_idx] >= sq_close_hi * 0.995) or (h_vis[rel_idx] >= sq_box_hi * 0.99)
                vol_or_obv_ok = (
                    is_live_last
                    or (pd.notna(v20) and v20 > 0 and v_vis[rel_idx] >= v20 * 0.95)
                    or (obv_vis[rel_idx] > obv_vis[rel_idx - 1])
                    or chg_r >= (1.5 if is_intraday else 2.5)
                )
                dmi_d_ok = (pdi_vis[rel_idx] >= mdi_vis[rel_idx] * 0.85) or (pdi_vis[rel_idx] > pdi_vis[rel_idx - 1] + 0.4)
                if mom_ok_d and bull_candle and (broke_box_hi or pierced_upper) and vol_or_obv_ok and dmi_d_ok:
                    squeeze_markers.append({"time": t_rel, "position": "belowBar", "color": "#dc2626", "shape": "arrowUp", "text": f"🚀스퀴즈돌파({span_len}{unit_lbl})"})
                    marked_sq_times.add(t_rel)
                    break

            mom_dn_falling = (mom_vis[rel_idx] < 0) and (mom_vis[rel_idx] < mom_vis[rel_idx - 1])
            bear_candle = (c_vis[rel_idx] < c_vis[rel_idx - 1]) and (c_vis[rel_idx] < o_vis[rel_idx])
            pierced_lower = (pd.notna(bb_d) and l_vis[rel_idx] <= bb_d * 1.012) or (pd.notna(kc_d) and c_vis[rel_idx] <= kc_d * 1.005)
            broke_box_lo = c_vis[rel_idx] <= sq_box_lo * 1.008
            if mom_dn_falling and bear_candle and (broke_box_lo or pierced_lower):
                squeeze_markers.append({"time": t_rel, "position": "aboveBar", "color": "#2563eb", "shape": "arrowDown", "text": f"📉하방이탈({span_len}{unit_lbl})"})
                marked_sq_times.add(t_rel)
                break
    # Double-Cross & Long-MA Breakdown Markers (Monthly uses 120·200 if available, else 60·120!)
    ma_breakdown_markers, double_cross_markers = [], []
    last_mb_idx, last_dc_up_idx, last_dc_dn_idx = -15, -20, -20
    cooldown_mb = 4 if timeframe == "month" else (6 if timeframe == "week" else (20 if is_intraday else 18))
    look_dc = 4 if timeframe == "month" else (5 if timeframe == "week" else (20 if is_intraday else 12))
    dc_up_mult, dc_dn_mult = (1.006, 0.994) if is_intraday else (1.012, 0.988)

    use_m60_120 = (timeframe == "month") and (not np.any(pd.notna(ma200_vis)))
    ma_a_vis = ma60_vis if use_m60_120 else ma120_vis
    ma_b_vis = ma120_vis if use_m60_120 else ma200_vis
    pair_lbl = "60·120" if use_m60_120 else "120·200"
    long_lbl = "120선" if use_m60_120 else "200선"

    for i in range(2, len(vis_idx)):
        ma_a, ma_b = ma_a_vis[i], ma_b_vis[i]
        ma_a_p, ma_b_p = ma_a_vis[i - 1], ma_b_vis[i - 1]
        c_i, c_p = c_vis[i], c_vis[i - 1]
        t = fmt_t(vis_idx[i])

        if pd.notna(ma_a) and pd.notna(ma_b) and pd.notna(ma_a_p) and pd.notna(ma_b_p):
            hi_now, lo_now = max(ma_a, ma_b), min(ma_a, ma_b)
            hi_prev, lo_prev = max(ma_a_p, ma_b_p), min(ma_a_p, ma_b_p)

            if (i - last_dc_up_idx) >= cooldown_mb and c_i > hi_now * dc_up_mult and c_p <= hi_prev * 1.010:
                was_below_both = any(
                    pd.notna(ma_a_vis[bk]) and pd.notna(ma_b_vis[bk]) and c_vis[bk] < min(ma_a_vis[bk], ma_b_vis[bk]) * dc_dn_mult
                    for bk in range(max(0, i - look_dc), i)
                )
                if was_below_both:
                    double_cross_markers.append({"time": t, "position": "belowBar", "color": "#dc2626", "shape": "arrowUp", "text": "🔥이중상승돌파"})
                    last_dc_up_idx = i

            if (i - last_dc_dn_idx) >= cooldown_mb and c_i < lo_now * dc_dn_mult and c_p >= lo_prev * 0.990:
                was_above_both = any(
                    pd.notna(ma_a_vis[bk]) and pd.notna(ma_b_vis[bk]) and c_vis[bk] > max(ma_a_vis[bk], ma_b_vis[bk]) * dc_up_mult
                    for bk in range(max(0, i - look_dc), i)
                )
                if was_above_both:
                    double_cross_markers.append({"time": t, "position": "aboveBar", "color": "#7f1d1d", "shape": "arrowDown", "text": "💀이중하락돌파"})
                    last_dc_dn_idx = i
                    last_mb_idx = i
                    continue

        if (i - last_mb_idx) < cooldown_mb:
            continue
        if pd.notna(ma_a) and pd.notna(ma_b) and pd.notna(ma_a_p) and pd.notna(ma_b_p):
            min_now, min_prev = min(ma_a, ma_b), min(ma_a_p, ma_b_p)
            was_above = any(
                pd.notna(ma_a_vis[bk]) and pd.notna(ma_b_vis[bk]) and c_vis[bk] >= min(ma_a_vis[bk], ma_b_vis[bk]) * 0.985
                for bk in range(max(0, i - 4), i)
            )
            if c_i < min_now * 0.98 and c_p < min_prev * 0.98 and was_above:
                ma_breakdown_markers.append({"time": t, "position": "aboveBar", "color": "#991b1b", "shape": "arrowDown", "text": f"💥{pair_lbl}이탈"})
                last_mb_idx = i
                continue
        if pd.notna(ma_b) and pd.notna(ma_b_p) and c_p >= ma_b_p * 0.99 and c_i < ma_b * 0.97:
            ma_breakdown_markers.append({"time": t, "position": "aboveBar", "color": "#b91c1c", "shape": "arrowDown", "text": f"💥{long_lbl}이탈"})
            last_mb_idx = i
            continue

    # Adaptive Bottom Markers for Month / Week / Day
    bot_start = 14 if timeframe == "month" else (20 if timeframe == "week" else 25)
    bot_look = 12 if timeframe == "month" else (18 if timeframe == "week" else 25)
    bot_gap = 3 if timeframe == "month" else (4 if timeframe == "week" else 5)
    bot_cd = 5 if timeframe == "month" else (8 if timeframe == "week" else 18)
    climax_vol_mult = 1.55 if timeframe == "month" else (1.8 if timeframe == "week" else 2.3)
    climax_rsi = 40.0 if timeframe == "month" else (37.0 if timeframe == "week" else 34.0)
    div_rsi_lim = 42.0 if timeframe == "month" else (40.0 if timeframe == "week" else 38.0)

    bottom_markers, last_bot_idx = [], -bot_cd - 1
    for i in range(bot_start, len(vis_idx)):
        if (i - last_bot_idx) < bot_cd:
            continue
        t = fmt_t(vis_idx[i])
        m20, m_long, v20 = ma20_vis[i], ma_b_vis[i], vol20_vis[i]
        rng = max(h_vis[i] - l_vis[i], 1e-6)
        lwick, cpos = (min(o_vis[i], c_vis[i]) - l_vis[i]) / rng, (c_vis[i] - l_vis[i]) / rng

        prev_window_l = l_vis[max(0, i - bot_look):i - bot_gap]
        prev_window_r = rsi14_vis[max(0, i - bot_look):i - bot_gap]
        prev_window_o = obv_vis[max(0, i - bot_look):i - bot_gap]
        if len(prev_window_l) > 0:
            p_min_prev, r_min_prev, o_min_prev = float(np.min(prev_window_l)), float(np.min(prev_window_r)), float(np.min(prev_window_o))
            if (
                l_vis[i] <= p_min_prev * 1.015 and r_min_prev <= div_rsi_lim
                and rsi14_vis[i] >= r_min_prev + 3.0 and (c_vis[i] > o_vis[i] or c_vis[i] > c_vis[i - 1])
                and (obv_vis[i] >= o_min_prev or (pd.notna(v20) and v20 > 0 and v_vis[i] >= v20 * 1.15))
            ):
                bottom_markers.append({"time": t, "position": "belowBar", "color": "#059669", "shape": "arrowUp", "text": "💎다이버전스바닥"})
                last_bot_idx = i
                continue

        if (
            pd.notna(m20) and pd.notna(v20) and v20 > 0 and c_vis[i] < m20 * 0.96
            and rsi14_vis[i] <= climax_rsi and v_vis[i] >= v20 * climax_vol_mult
            and ((lwick >= 0.42 and cpos >= 0.52) or (c_vis[i - 1] < o_vis[i - 1] and c_vis[i] > o_vis[i - 1]))
        ):
            bottom_markers.append({"time": t, "position": "belowBar", "color": "#7c3aed", "shape": "arrowUp", "text": "🔥투매클라이맥스"})
            last_bot_idx = i
            continue

        if (
            pd.notna(m_long) and pd.notna(v20) and v20 > 0
            and l_vis[i] <= m_long * 1.02 and l_vis[i] >= m_long * 0.96
            and c_vis[i] > m_long and (c_vis[i] > o_vis[i] or c_vis[i] > c_vis[i - 1])
            and rsi14_vis[i] <= 48.0 and (v_vis[i] >= v20 * 1.05 or i == len(vis_idx) - 1)
        ):
            bottom_markers.append({"time": t, "position": "belowBar", "color": "#0d9488", "shape": "arrowUp", "text": f"🛡️{long_lbl}지지바닥"})
            last_bot_idx = i
            continue

    # Adaptive Cloud Breakout Markers for Month / Week / Day
    cld_cd = 4 if timeframe == "month" else (6 if timeframe == "week" else 12)
    cld_below_n = 2 if timeframe == "month" else (3 if timeframe == "week" else 5)
    cloud_markers, last_cld_idx = [], -cld_cd - 1
    for i in range(cld_below_n + 1, len(vis_idx)):
        if (i - last_cld_idx) < cld_cd:
            continue
        if pd.notna(sa_arr[i]) and pd.notna(sb_arr[i]) and pd.notna(sa_arr[i - 1]) and pd.notna(sb_arr[i - 1]):
            top_now, top_prev = max(sa_arr[i], sb_arr[i]), max(sa_arr[i - 1], sb_arr[i - 1])
            if c_vis[i] > top_now and c_vis[i - 1] <= top_prev:
                was_below = all(
                    c_vis[k] <= max(sa_arr[k], sb_arr[k])
                    for k in range(i - cld_below_n, i)
                    if pd.notna(sa_arr[k]) and pd.notna(sb_arr[k])
                )
                if was_below:
                    cloud_markers.append({"time": fmt_t(vis_idx[i]), "position": "belowBar", "color": "#16a34a", "shape": "arrowUp", "text": "☁️구름돌파"})
                    last_cld_idx = i
    return {
        "timeframe": timeframe,
        "is_intraday": is_intraday,
        "chart_mode_label": chart_mode_label,
        "candles": candles,
        "volumes": volumes,
        "ma5": to_line(ma5), "ma20": to_line(ma20), "ma60": to_line(ma60), "ma120": to_line(ma120), "ma200": to_line(ma200),
        "bb_up": to_line(bb_up), "bb_dn": to_line(bb_dn), "kc_up": to_line(kc_up), "kc_dn": to_line(kc_dn),
        "ichimoku_cloud": cloud_points, "avwap": to_line(avwap),
        "dmi_pdi": to_line(pdi_s), "dmi_mdi": to_line(mdi_s), "dmi_adx": to_line(adx_s),
        "squeeze_zones": squeeze_zones, "squeeze_markers": squeeze_markers,
        "bottom_markers": bottom_markers, "cloud_markers": cloud_markers,
        "ma_breakdown_markers": ma_breakdown_markers, "double_cross_markers": double_cross_markers,
    }
