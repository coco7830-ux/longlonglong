import re
import time
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/125.0.0.0 Safari/537.36"
    ),
    "Referer": "https://finance.naver.com/",
}

# v14.0 Pooled Keep-Alive HTTP Session (eliminates 400+ TLS handshakes per full scan!)
HTTP_SESSION = requests.Session()
_adapter = HTTPAdapter(pool_connections=36, pool_maxsize=36, max_retries=0)
HTTP_SESSION.mount("https://", _adapter)
HTTP_SESSION.mount("http://", _adapter)
HTTP_SESSION.headers.update(HEADERS)

# ETF/ETN 운용사 접두어 (종목명 시작 기준)
ETF_PREFIXES = (
    "KODEX", "TIGER", "KBSTAR", "RISE", "ACE ", "SOL ", "HANARO", "KOSEF",
    "ARIRANG", "PLUS ", "TIMEFOLIO", "WOORI", "BNK ", "KINDEX", "TREX",
    "FOCUS ", "SMART ", "HK ", "MASTER ", "1Q ", "WON ", "KIWOOM ",
    "삼성 ", "미래에셋 ", "신한 ", "하나 ", "메리츠 ", "KB ", "NH ", "대신 ", "한투 "
)

# 지수추종 / 스팩 / 리츠 / 채권형 원천 차단 키워드
BANNED_KEYWORDS = [
    "ETF", "ETN", "스팩", "SPAC", "REIT", "인버스", "레버리지",
    "S&P", "나스닥", "NASDAQ", "다우존스", "국고채", "회사채",
    "머니마켓", "CD금리", "KOFR", "배당귀족", "맥쿼리인프라", "신한알파리츠",
    "롯데리츠", "SK리츠", "ESR켄달스퀘어"
]

# 한국 대표 개별 상장사 유니버스 (전 종목 연매출 1,000억원 이상 검증)
DEFAULT_KR_UNIVERSE = [
    # 반도체 / IT 부품
    {"code": "005930", "name": "삼성전자", "market": "KOSPI", "sector": "반도체", "revenue_eok": 2589355},
    {"code": "000660", "name": "SK하이닉스", "market": "KOSPI", "sector": "반도체", "revenue_eok": 661930},
    {"code": "042700", "name": "한미반도체", "market": "KOSPI", "sector": "반도체장비", "revenue_eok": 5589},
    {"code": "007660", "name": "이수페타시스", "market": "KOSPI", "sector": "반도체기판", "revenue_eok": 8369},
    {"code": "058470", "name": "리노공업", "market": "KOSDAQ", "sector": "반도체부품", "revenue_eok": 2782},
    {"code": "403870", "name": "HPSP", "market": "KOSDAQ", "sector": "반도체장비", "revenue_eok": 1814},
    {"code": "039030", "name": "이오테크닉스", "market": "KOSDAQ", "sector": "반도체장비", "revenue_eok": 3180},
    {"code": "084370", "name": "유진테크", "market": "KOSDAQ", "sector": "반도체장비", "revenue_eok": 3020},
    {"code": "036930", "name": "주성엔지니어링", "market": "KOSDAQ", "sector": "반도체장비", "revenue_eok": 4094},
    {"code": "240810", "name": "원익IPS", "market": "KOSDAQ", "sector": "반도체장비", "revenue_eok": 7485},
    {"code": "095340", "name": "ISC", "market": "KOSDAQ", "sector": "반도체부품", "revenue_eok": 1745},
    {"code": "009150", "name": "삼성전기", "market": "KOSPI", "sector": "전자부품", "revenue_eok": 102941},
    {"code": "011070", "name": "LG이노텍", "market": "KOSPI", "sector": "전자부품", "revenue_eok": 212008},
    {"code": "066570", "name": "LG전자", "market": "KOSPI", "sector": "가전/전장", "revenue_eok": 877282},
    {"code": "000990", "name": "DB하이텍", "market": "KOSPI", "sector": "파운드리", "revenue_eok": 11310},
    {"code": "034220", "name": "LG디스플레이", "market": "KOSPI", "sector": "디스플레이", "revenue_eok": 266153},

    # 전력기기 / 원자력 / 에너지 인프라
    {"code": "267260", "name": "HD현대일렉트릭", "market": "KOSPI", "sector": "전력기기", "revenue_eok": 33223},
    {"code": "298040", "name": "효성중공업", "market": "KOSPI", "sector": "전력기기", "revenue_eok": 48950},
    {"code": "010120", "name": "LS ELECTRIC", "market": "KOSPI", "sector": "전력기기", "revenue_eok": 45518},
    {"code": "034020", "name": "두산에너빌리티", "market": "KOSPI", "sector": "원자력/에너지", "revenue_eok": 162331},
    {"code": "006260", "name": "LS", "market": "KOSPI", "sector": "전선/인프라", "revenue_eok": 275446},
    {"code": "001440", "name": "대한전선", "market": "KOSPI", "sector": "전선", "revenue_eok": 32913},
    {"code": "003670", "name": "포스코퓨처엠", "market": "KOSPI", "sector": "2차전지소재", "revenue_eok": 36999},

    # 방산 / 조선 / 우주항공
    {"code": "012450", "name": "한화에어로스페이스", "market": "KOSPI", "sector": "방산/우주", "revenue_eok": 112462},
    {"code": "064350", "name": "현대로템", "market": "KOSPI", "sector": "방산/철도", "revenue_eok": 43766},
    {"code": "079550", "name": "LIG넥스원", "market": "KOSPI", "sector": "방산", "revenue_eok": 32772},
    {"code": "047810", "name": "한국항공우주", "market": "KOSPI", "sector": "방산/항공", "revenue_eok": 36337},
    {"code": "272210", "name": "한화시스템", "market": "KOSPI", "sector": "방산/ICT", "revenue_eok": 28037},
    {"code": "329180", "name": "HD현대중공업", "market": "KOSPI", "sector": "조선", "revenue_eok": 144865},
    {"code": "042660", "name": "한화오션", "market": "KOSPI", "sector": "조선", "revenue_eok": 107760},
    {"code": "010140", "name": "삼성중공업", "market": "KOSPI", "sector": "조선", "revenue_eok": 99031},
    {"code": "009540", "name": "HD한국조선해양", "market": "KOSPI", "sector": "조선", "revenue_eok": 255386},
    {"code": "010620", "name": "HD현대미포", "market": "KOSPI", "sector": "조선", "revenue_eok": 46300},
    {"code": "082740", "name": "한화엔진", "market": "KOSPI", "sector": "조선기자재", "revenue_eok": 12022},

    # 바이오 / 헬스케어
    {"code": "207940", "name": "삼성바이오로직스", "market": "KOSPI", "sector": "바이오", "revenue_eok": 45473},
    {"code": "068270", "name": "셀트리온", "market": "KOSPI", "sector": "바이오", "revenue_eok": 35573},
    {"code": "000100", "name": "유한양행", "market": "KOSPI", "sector": "제약/바이오", "revenue_eok": 20678},
    {"code": "128940", "name": "한미약품", "market": "KOSPI", "sector": "제약/바이오", "revenue_eok": 14955},
    {"code": "249420", "name": "일동제약", "market": "KOSPI", "sector": "제약/바이오", "revenue_eok": 6149},
    {"code": "006280", "name": "녹십자", "market": "KOSPI", "sector": "제약/바이오", "revenue_eok": 16799},
    {"code": "185750", "name": "종근당", "market": "KOSPI", "sector": "제약", "revenue_eok": 15864},
    {"code": "069620", "name": "대웅제약", "market": "KOSPI", "sector": "제약", "revenue_eok": 14227},
    {"code": "214150", "name": "클래시스", "market": "KOSDAQ", "sector": "미용의료기기", "revenue_eok": 2429},
    {"code": "145020", "name": "휴젤", "market": "KOSDAQ", "sector": "바이오/미용", "revenue_eok": 3730},
    {"code": "214450", "name": "파마리서치", "market": "KOSDAQ", "sector": "바이오/미용", "revenue_eok": 3497},
    {"code": "196170", "name": "알테오젠", "market": "KOSDAQ", "sector": "바이오", "revenue_eok": 1028},
    {"code": "141080", "name": "리가켐바이오", "market": "KOSDAQ", "sector": "바이오", "revenue_eok": 1259},
    {"code": "326030", "name": "SK바이오팜", "market": "KOSPI", "sector": "바이오", "revenue_eok": 5476},

    # 자동차 / 모빌리티 / 로봇
    {"code": "005380", "name": "현대차", "market": "KOSPI", "sector": "자동차", "revenue_eok": 1752312},
    {"code": "000270", "name": "기아", "market": "KOSPI", "sector": "자동차", "revenue_eok": 1074488},
    {"code": "012330", "name": "현대모비스", "market": "KOSPI", "sector": "자동차부품", "revenue_eok": 572370},
    {"code": "086280", "name": "현대글로비스", "market": "KOSPI", "sector": "물류/자동차", "revenue_eok": 284074},
    {"code": "018880", "name": "한온시스템", "market": "KOSPI", "sector": "자동차부품", "revenue_eok": 100121},
    {"code": "204320", "name": "HL만도", "market": "KOSPI", "sector": "자동차부품", "revenue_eok": 88482},
    {"code": "000240", "name": "한국앤컴퍼니", "market": "KOSPI", "sector": "타이어/배터리", "revenue_eok": 13867},
    {"code": "161390", "name": "한국타이어앤테크놀로지", "market": "KOSPI", "sector": "타이어", "revenue_eok": 94119},

    # 2차전지 / 화학 / 소재
    {"code": "373220", "name": "LG에너지솔루션", "market": "KOSPI", "sector": "2차전지", "revenue_eok": 256196},
    {"code": "006400", "name": "삼성SDI", "market": "KOSPI", "sector": "2차전지", "revenue_eok": 165922},
    {"code": "051910", "name": "LG화학", "market": "KOSPI", "sector": "화학/소재", "revenue_eok": 489161},
    {"code": "247540", "name": "에코프로비엠", "market": "KOSDAQ", "sector": "2차전지소재", "revenue_eok": 27668},
    {"code": "086520", "name": "에코프로", "market": "KOSDAQ", "sector": "2차전지", "revenue_eok": 31103},
    {"code": "066970", "name": "엘앤에프", "market": "KOSPI", "sector": "2차전지소재", "revenue_eok": 19075},
    {"code": "278280", "name": "천보", "market": "KOSDAQ", "sector": "2차전지소재", "revenue_eok": 1410},
    {"code": "005490", "name": "POSCO홀딩스", "market": "KOSPI", "sector": "철강/소재", "revenue_eok": 726881},
    {"code": "010130", "name": "고려아연", "market": "KOSPI", "sector": "비철금속", "revenue_eok": 120529},
    {"code": "004020", "name": "현대제철", "market": "KOSPI", "sector": "철강", "revenue_eok": 232261},
    {"code": "009830", "name": "한화솔루션", "market": "KOSPI", "sector": "태양광/화학", "revenue_eok": 123940},
    {"code": "010950", "name": "S-Oil", "market": "KOSPI", "sector": "정유/화학", "revenue_eok": 366370},
    {"code": "096770", "name": "SK이노베이션", "market": "KOSPI", "sector": "에너지/배터리", "revenue_eok": 747170},

    # 인터넷 / 플랫폼 / 게임 / 엔터
    {"code": "035420", "name": "NAVER", "market": "KOSPI", "sector": "인터넷/AI", "revenue_eok": 107377},
    {"code": "035720", "name": "카카오", "market": "KOSPI", "sector": "인터넷/플랫폼", "revenue_eok": 78738},
    {"code": "259960", "name": "크래프톤", "market": "KOSPI", "sector": "게임", "revenue_eok": 27098},
    {"code": "036570", "name": "엔씨소프트", "market": "KOSPI", "sector": "게임", "revenue_eok": 15781},
    {"code": "251270", "name": "넷마블", "market": "KOSPI", "sector": "게임", "revenue_eok": 26638},
    {"code": "263750", "name": "펄어비스", "market": "KOSDAQ", "sector": "게임", "revenue_eok": 3424},
    {"code": "293490", "name": "카카오게임즈", "market": "KOSDAQ", "sector": "게임", "revenue_eok": 7388},
    {"code": "352820", "name": "하이브", "market": "KOSPI", "sector": "엔터", "revenue_eok": 22545},
    {"code": "035900", "name": "JYP Ent.", "market": "KOSDAQ", "sector": "엔터", "revenue_eok": 6018},
    {"code": "041510", "name": "에스엠", "market": "KOSDAQ", "sector": "엔터", "revenue_eok": 9897},
    {"code": "122870", "name": "와이지엔터테인먼트", "market": "KOSDAQ", "sector": "엔터", "revenue_eok": 3649},
    {"code": "018260", "name": "삼성에스디에스", "market": "KOSPI", "sector": "IT서비스/클라우드", "revenue_eok": 138282},
    {"code": "307950", "name": "현대오토에버", "market": "KOSPI", "sector": "차량SW", "revenue_eok": 37136},
    {"code": "053800", "name": "안랩", "market": "KOSDAQ", "sector": "보안SW", "revenue_eok": 2606},

    # K-푸드 / 화장품 / 소비재
    {"code": "003230", "name": "삼양식품", "market": "KOSPI", "sector": "식품", "revenue_eok": 17280},
    {"code": "004370", "name": "농심", "market": "KOSPI", "sector": "식품", "revenue_eok": 34387},
    {"code": "271560", "name": "오리온", "market": "KOSPI", "sector": "식품", "revenue_eok": 31043},
    {"code": "097950", "name": "CJ제일제당", "market": "KOSPI", "sector": "식품", "revenue_eok": 293591},
    {"code": "090430", "name": "아모레퍼시픽", "market": "KOSPI", "sector": "화장품", "revenue_eok": 38851},
    {"code": "192820", "name": "코스맥스", "market": "KOSPI", "sector": "화장품ODM", "revenue_eok": 21661},
    {"code": "257720", "name": "실리콘투", "market": "KOSDAQ", "sector": "화장품유통", "revenue_eok": 6915},
    {"code": "278470", "name": "에이피알", "market": "KOSPI", "sector": "뷰티테크", "revenue_eok": 7228},
    {"code": "161890", "name": "한국콜마", "market": "KOSPI", "sector": "화장품ODM", "revenue_eok": 24521},
    {"code": "051900", "name": "LG생활건강", "market": "KOSPI", "sector": "화장품/생활", "revenue_eok": 68119},
    {"code": "004170", "name": "신세계", "market": "KOSPI", "sector": "유통", "revenue_eok": 65704},
    {"code": "139480", "name": "이마트", "market": "KOSPI", "sector": "유통", "revenue_eok": 290286},
    {"code": "028260", "name": "삼성물산", "market": "KOSPI", "sector": "건설/상사", "revenue_eok": 421032},
    {"code": "000720", "name": "현대건설", "market": "KOSPI", "sector": "건설", "revenue_eok": 326944},

    # 운송 / 금융 / 증권
    {"code": "003490", "name": "대한항공", "market": "KOSPI", "sector": "항공", "revenue_eok": 178707},
    {"code": "011200", "name": "HMM", "market": "KOSPI", "sector": "해운", "revenue_eok": 117002},
    {"code": "105560", "name": "KB금융", "market": "KOSPI", "sector": "금융", "revenue_eok": 162000},
    {"code": "055550", "name": "신한지주", "market": "KOSPI", "sector": "금융", "revenue_eok": 148000},
    {"code": "086790", "name": "하나금융지주", "market": "KOSPI", "sector": "금융", "revenue_eok": 112000},
    {"code": "138040", "name": "메리츠금융지주", "market": "KOSPI", "sector": "금융", "revenue_eok": 124000},
    {"code": "006800", "name": "미래에셋증권", "market": "KOSPI", "sector": "증권", "revenue_eok": 222423},
    {"code": "039490", "name": "키움증권", "market": "KOSPI", "sector": "증권", "revenue_eok": 112800},
    {"code": "071050", "name": "한국금융지주", "market": "KOSPI", "sector": "증권/금융", "revenue_eok": 210000},
    {"code": "032830", "name": "삼성생명", "market": "KOSPI", "sector": "보험", "revenue_eok": 310000},
    {"code": "000810", "name": "삼성화재", "market": "KOSPI", "sector": "보험", "revenue_eok": 220000},
    {"code": "377300", "name": "카카오페이", "market": "KOSPI", "sector": "핀테크", "revenue_eok": 7662},
    {"code": "323410", "name": "카카오뱅크", "market": "KOSPI", "sector": "인터넷은행", "revenue_eok": 29456},
]

_OHLCV_CACHE = {}
_FLOW_CACHE = {}
_OHLCV_240M_CACHE = {}
_VALUATION_CACHE = {}
VALUATION_CACHE_TTL_SECONDS = 21600
_CACHE_LOCK = threading.Lock()
CACHE_TTL_SECONDS = 300
FLOW_CACHE_TTL_SECONDS = 600


def _parse_int(txt):
    if txt is None:
        return 0
    s = re.sub(r"[^\d\-+]", "", str(txt).replace(",", ""))
    try:
        return int(s) if s and s not in ("-", "+") else 0
    except Exception:
        return 0


def _parse_float(txt):
    if txt is None:
        return 0.0
    s = re.sub(r"[^\d.\-+]", "", str(txt).replace(",", ""))
    try:
        return float(s) if s and s not in ("-", "+", ".") else 0.0
    except Exception:
        return 0.0


def is_banned_product(name, code=""):
    clean = (name or "").strip()
    upper = clean.upper()
    for pref in ETF_PREFIXES:
        if upper.startswith(pref.upper()):
            return True, f"지수추종/ETF·ETN 상품 금지 규칙 위반 ('{pref.strip()}' 상품)"
    for kw in BANNED_KEYWORDS:
        if kw.upper() in upper:
            return True, f"지수추종/ETF·ETN·리츠·스팩 금지 규칙 위반 ('{kw}' 포함)"
    if "리츠" in clean and "메리츠" not in clean:
        return True, "리츠(REITs) 상품 금지 규칙 위반"
    if code and len(code) == 6 and code.isdigit():
        if code[-1] != "0" and (clean.endswith("우") or clean.endswith("우B") or clean.endswith("우(전환)")):
            return True, "우선주 제외 규칙 위반 (보통주만 허용)"
    return False, ""


def _sync_recent_naver_json(symbol, df, lookback_days=12):
    """
    Syncs the latest ~15 trading days from Naver Pay Securities modern JSON chart API
    (api.stock.naver.com) to prevent any stale/mismatched bars in legacy fchart XML.
    Only patches 6-digit domestic equity codes; safely no-ops on network errors.
    """
    if df is None or df.empty or not (len(str(symbol)) == 6 and str(symbol).isdigit()):
        return df
    try:
        end_dt = pd.Timestamp.now(tz="Asia/Seoul").normalize()
        start_dt = end_dt - pd.Timedelta(days=lookback_days)
        url = (
            f"https://api.stock.naver.com/chart/domestic/item/{symbol}/day"
            f"?startDateTime={start_dt.strftime('%Y%m%d')}0000"
            f"&endDateTime={end_dt.strftime('%Y%m%d')}2359"
        )
        resp = HTTP_SESSION.get(url, timeout=2.5)
        if resp.status_code != 200:
            return df
        arr = resp.json()
        if not isinstance(arr, list) or not arr:
            return df

        ref_close = float(df["close"].iloc[-1])
        patched = df.copy()
        for item in arr:
            dt_raw = str(item.get("localDate", ""))
            if len(dt_raw) != 8:
                continue
            c = _parse_float(item.get("closePrice", 0))
            o = _parse_float(item.get("openPrice", 0))
            h = _parse_float(item.get("highPrice", 0))
            l = _parse_float(item.get("lowPrice", 0))
            v = _parse_float(item.get("accumulatedTradingVolume", 0))
            if c <= 0:
                continue
            # Sanity guard against split-ratio mismatch
            if ref_close > 0 and not (0.65 <= (c / ref_close) <= 1.55):
                continue
            if o <= 0:
                o = c
            h = max(h, o, c) if h > 0 else max(o, c)
            l = min(l, o, c) if l > 0 else min(o, c)
            dt = pd.to_datetime(dt_raw, format="%Y%m%d")
            patched.loc[dt, ["open", "high", "low", "close", "volume"]] = [o, h, l, c, v]

        patched = patched[~patched.index.duplicated(keep="last")].sort_index()
        return patched
    except Exception:
        return df


def fetch_naver_fchart(symbol, count=1400, timeframe="day", use_cache=True, sync_recent=True):
    """
    Fetches OHLCV DataFrame from Naver Finance fchart XML API,
    and optionally cross-syncs the latest ~15 trading days from Naver's official JSON API
    so recent candles match Toss/Naver/KRX 100% accurately.
    """
    cache_key = f"{symbol}_{timeframe}_{count}_{int(bool(sync_recent))}"
    now = time.time()
    if use_cache:
        with _CACHE_LOCK:
            cached = _OHLCV_CACHE.get(cache_key)
            if cached and (now - cached[0] < CACHE_TTL_SECONDS):
                return cached[1].copy()

    url = (
        f"https://fchart.stock.naver.com/sise.nhn"
        f"?symbol={symbol}&timeframe={timeframe}&count={count}&requestType=0"
    )
    try:
        resp = HTTP_SESSION.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        rows = []
        for item in root.iter("item"):
            data_str = item.attrib.get("data", "")
            parts = data_str.split("|")
            if len(parts) < 6:
                continue
            dt_raw, o, h, l, c, v = parts[:6]
            if not dt_raw or c in ("null", "", "0"):
                continue
            try:
                dt = pd.to_datetime(dt_raw, format="%Y%m%d")
                close_v = float(c)
                open_v = float(o) if o not in ("null", "", "0") else close_v
                high_v = float(h) if h not in ("null", "", "0") else max(open_v, close_v)
                low_v = float(l) if l not in ("null", "", "0") else min(open_v, close_v)
                vol_v = float(v) if v not in ("null", "") else 0.0
                high_v = max(high_v, open_v, close_v)
                low_v = min(low_v, open_v, close_v)
                rows.append((dt, open_v, high_v, low_v, close_v, vol_v))
            except Exception:
                continue

        if not rows:
            return pd.DataFrame()

        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
        df = df.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
        df.set_index("date", inplace=True)

        if sync_recent and timeframe == "day" and count >= 20:
            df = _sync_recent_naver_json(symbol, df)

        with _CACHE_LOCK:
            _OHLCV_CACHE[cache_key] = (now, df.copy())
        return df
    except Exception:
        return pd.DataFrame()


def _summarize_investor_flow(daily_rows):
    """
    v12.1 정밀 수급 분석기:
    단순 외국인 순매도 금액/연속일수만으로 감점하지 않고,
    [외국인 보유 지분율 · 5일 누적 거래대금 대비 비중 · 주가 반응 · 기관/개인 수급 주체]를 종합 판별!
    - 고비중(40%+) 외국인의 완만한 차익실현/리밸런싱은 '자연 축소(중립)'로 분리해 불필요한 감점을 방지합니다.
    """
    if not daily_rows:
        return None

    rows = daily_rows[-20:]
    for r in rows:
        r["retail_est"] = -(r["inst_net"] + r["foreign_net"])
        r["foreign_eok"] = round(r["foreign_net"] * r["close"] / 1e8, 1)
        r["inst_eok"] = round(r["inst_net"] * r["close"] / 1e8, 1)
        r["retail_eok"] = round(r["retail_est"] * r["close"] / 1e8, 1)
        r["tv_eok"] = round(r["volume"] * r["close"] / 1e8, 1) if r.get("volume", 0) > 0 else 0.0

    last5 = rows[-5:]
    last10 = rows[-10:]

    f5_qty = sum(r["foreign_net"] for r in last5)
    i5_qty = sum(r["inst_net"] for r in last5)
    r5_qty = sum(r["retail_est"] for r in last5)

    f5_eok = round(sum(r["foreign_eok"] for r in last5), 1)
    i5_eok = round(sum(r["inst_eok"] for r in last5), 1)
    r5_eok = round(sum(r["retail_eok"] for r in last5), 1)

    f10_eok = round(sum(r["foreign_eok"] for r in last10), 1)
    i10_eok = round(sum(r["inst_eok"] for r in last10), 1)
    r10_eok = round(sum(r["retail_eok"] for r in last10), 1)

    tv5_eok = round(sum(r["tv_eok"] for r in last5), 1)
    if tv5_eok <= 0:
        tv5_eok = max(abs(f5_eok) + abs(i5_eok) + abs(r5_eok), 1.0)

    foreign_5d_tv_pct = round(f5_eok / tv5_eok * 100.0, 2)
    retail_5d_tv_pct = round(r5_eok / tv5_eok * 100.0, 2)

    def calc_streak(key):
        if not rows:
            return 0
        latest = rows[-1][key]
        if latest == 0:
            return 0
        sign = 1 if latest > 0 else -1
        cnt = 0
        for r in reversed(rows):
            if (r[key] > 0 and sign > 0) or (r[key] < 0 and sign < 0):
                cnt += 1
            else:
                break
        return cnt * sign

    f_streak = calc_streak("foreign_net")
    i_streak = calc_streak("inst_net")

    hold_now = float(rows[-1]["foreign_hold_pct"] or 0.0)
    hold_5d_ago = float(rows[-min(len(rows), 6)]["foreign_hold_pct"] or 0.0)
    hold_chg_5d = round(hold_now - hold_5d_ago, 2)
    # Relative change against foreign's own stake (e.g., -0.3%p on 70% stake is only -0.43% of their holdings!)
    rel_hold_chg_pct = round((hold_chg_5d / hold_5d_ago) * 100.0, 2) if hold_5d_ago > 0 else 0.0

    p_now = rows[-1]["close"]
    p_5ago = rows[-min(len(rows), 6)]["close"]
    p_chg_5d = ((p_now - p_5ago) / p_5ago * 100.0) if p_5ago > 0 else 0.0

    is_high_foreign_hold = bool(hold_now >= 40.0)

    # 1) Foreign Buying / Double Buying
    is_foreign_buying = bool(
        (f_streak >= 3 and f5_eok >= 5.0)
        or (f5_eok >= 15.0 and rows[-1]["foreign_net"] > 0 and hold_chg_5d >= -0.02)
        or (f5_eok >= 10.0 and f10_eok >= 15.0 and f_streak >= 1)
    )
    is_double_buying = bool(f5_eok >= 8.0 and i5_eok >= 8.0 and r5_eok < 0)

    # 2) Natural Foreign Trimming (고비중 외인 자연 축소 / 상승 중 완만한 차익실현 -> 감점 0점!)
    heavy_retail_trap_risk = bool(retail_5d_tv_pct >= 5.0 and r5_eok >= 15.0 and i5_eok <= 0 and p_chg_5d <= -0.5)
    is_foreign_trimming = bool(
        f5_eok < 0
        and not heavy_retail_trap_risk
        and (
            # Case A: Foreign holds 40%+ (e.g. 50~70% dominant stake) & trims gently while price holds up
            (
                is_high_foreign_hold
                and hold_chg_5d >= -0.35
                and rel_hold_chg_pct >= -1.0
                and foreign_5d_tv_pct > -6.0
                and p_chg_5d >= -2.0
            )
            # Case B: Moderate-high stake (25~40%) taking light profit during an active price rise (+1%+)
            or (
                hold_now >= 25.0
                and hold_chg_5d >= -0.25
                and foreign_5d_tv_pct > -5.0
                and p_chg_5d >= 1.0
            )
        )
    )

    # 3) True Foreign Dumping (실질 이탈: 거래대금 대비 큰 매도 + 지분 실질 감소 + 주가 약세 동반!)
    if is_foreign_trimming:
        is_foreign_dumping = False
    elif is_high_foreign_hold:
        # High foreign ownership requires meaningful relative exit + price weakness
        is_foreign_dumping = bool(
            (foreign_5d_tv_pct <= -6.0 and f5_eok <= -20.0 and p_chg_5d <= -1.0)
            or (hold_chg_5d <= -0.45 and rel_hold_chg_pct <= -1.2 and f5_eok <= -25.0 and p_chg_5d <= 0.5)
            or (f_streak <= -4 and foreign_5d_tv_pct <= -5.0 and f5_eok <= -20.0 and p_chg_5d <= -1.5)
        )
    else:
        # Normal/low foreign ownership (<40%): relative turnover + price weakness filter
        is_foreign_dumping = bool(
            (foreign_5d_tv_pct <= -5.5 and f5_eok <= -15.0 and p_chg_5d <= 0.5)
            or (f_streak <= -3 and f5_eok <= -15.0 and foreign_5d_tv_pct <= -4.0 and p_chg_5d <= 0.0)
            or (f5_eok <= -35.0 and f10_eok <= -50.0 and hold_chg_5d <= -0.20 and p_chg_5d <= 0.5)
        )

    # 4) Retail Trapped (실질 외인 이탈 + 개인 대량 유입 + 기관 미방어 + 주가 약세)
    is_retail_trapped = bool(
        is_foreign_dumping
        and retail_5d_tv_pct >= 4.5
        and r5_eok >= 15.0
        and i5_eok <= 0
        and p_chg_5d <= 1.0
    )

    # Human-readable one-line diagnosis
    if is_double_buying and f_streak >= 2:
        status_tone = "bull"
        status_label = f"🟢 외국인({f_streak}일연속)+기관 양매수 유입 (수급 최상)"
    elif is_foreign_buying:
        status_tone = "bull"
        streak_txt = f"{f_streak}일 연속 순매수" if f_streak >= 2 else f"5일 +{f5_eok:,.1f}억 순매수"
        status_label = f"🟢 외국인 수급 유입 ({streak_txt})"
    elif is_retail_trapped:
        status_tone = "dump"
        status_label = f"🔴 외국인 실질 이탈({f5_eok:,.1f}억, 거래비 {foreign_5d_tv_pct:+.1f}%) · 개인 물림 주의"
    elif is_foreign_dumping:
        status_tone = "dump"
        streak_txt = f"{abs(f_streak)}일 연속 순매도" if f_streak <= -2 else f"5일 {f5_eok:,.1f}억 이탈"
        status_label = f"🔴 외국인 실질 이탈 ({streak_txt}, 거래비 {foreign_5d_tv_pct:+.1f}%)"
    elif is_foreign_trimming:
        status_tone = "trim"
        status_label = f"⚪ 고비중 외인 자연축소 (지분 {hold_now:.1f}% · 5일 {f5_eok:+.1f}억 · 리밸런싱)"
    elif f5_eok > 0 and i5_eok < 0:
        status_tone = "neutral"
        status_label = f"🟡 외국인 소폭 매수(+{f5_eok:,.1f}억) · 기관 매도 혼조"
    elif f5_eok < 0 and i5_eok > 0:
        status_tone = "neutral"
        status_label = f"🟡 기관 유입(+{i5_eok:,.1f}억) · 외국인 소폭 조정({f5_eok:,.1f}억)"
    else:
        status_tone = "neutral"
        status_label = "⚪ 외국인·기관 수급 중립 (방향성 탐색)"

    return {
        "latest_date": rows[-1]["date"],
        "foreign_hold_pct": round(hold_now, 2),
        "foreign_hold_chg_5d": hold_chg_5d,
        "rel_hold_chg_pct": rel_hold_chg_pct,
        "is_high_foreign_hold": is_high_foreign_hold,
        "foreign_streak": f_streak,
        "inst_streak": i_streak,
        "foreign_5d_qty": int(f5_qty),
        "inst_5d_qty": int(i5_qty),
        "retail_5d_qty": int(r5_qty),
        "foreign_5d_eok": f5_eok,
        "inst_5d_eok": i5_eok,
        "retail_5d_eok": r5_eok,
        "foreign_10d_eok": f10_eok,
        "inst_10d_eok": i10_eok,
        "retail_10d_eok": r10_eok,
        "tv5_eok": tv5_eok,
        "foreign_5d_tv_pct": foreign_5d_tv_pct,
        "retail_5d_tv_pct": retail_5d_tv_pct,
        "is_foreign_buying": is_foreign_buying,
        "is_double_buying": is_double_buying,
        "is_foreign_trimming": is_foreign_trimming,
        "is_foreign_dumping": is_foreign_dumping,
        "is_retail_trapped": is_retail_trapped,
        "status_tone": status_tone,
        "status_label": status_label,
        "daily_recent": rows[-7:],
    }

def fetch_stock_investor_flow(code, use_cache=True):
    """
    v14.0 Fast Investor Flow Fetcher:
    Primary: Naver Mobile Stock Trend JSON API (lightweight JSON, zero HTML parsing!)
    Fallback: Naver Finance desktop frgn.naver HTML table
    """
    now = time.time()
    if use_cache:
        with _CACHE_LOCK:
            cached = _FLOW_CACHE.get(code)
            if cached and (now - cached[0] < FLOW_CACHE_TTL_SECONDS):
                return cached[1]

    daily_rows = []
    # Primary (FAST JSON): Naver Mobile Stock Trend API
    try:
        m_url = f"https://m.stock.naver.com/api/stock/{code}/trend?pageSize=20&page=1"
        resp = HTTP_SESSION.get(m_url, timeout=3.5)
        if resp.status_code == 200:
            arr = resp.json()
            if isinstance(arr, list):
                for item in arr:
                    dt_raw = str(item.get("bizdate", ""))
                    dt_fmt = f"{dt_raw[:4]}-{dt_raw[4:6]}-{dt_raw[6:]}" if len(dt_raw) == 8 else dt_raw
                    close_v = _parse_float(item.get("closePrice", 0))
                    inst_net = _parse_int(item.get("organPureBuyQuant", 0))
                    foreign_net = _parse_int(item.get("foreignerPureBuyQuant", 0))
                    hold_pct = _parse_float(item.get("foreignerHoldRatio", 0))
                    if close_v > 0:
                        daily_rows.append({
                            "date": dt_fmt,
                            "close": close_v,
                            "volume": _parse_int(item.get("accumulatedTradingVolume", 0)),
                            "inst_net": inst_net,
                            "foreign_net": foreign_net,
                            "foreign_hold_pct": hold_pct,
                        })
    except Exception:
        pass

    # Fallback (Desktop HTML): Naver Finance frgn.naver
    if not daily_rows:
        try:
            url = f"https://finance.naver.com/item/frgn.naver?code={code}"
            resp = HTTP_SESSION.get(url, timeout=5)
            resp.raise_for_status()
            resp.encoding = "euc-kr"
            soup = BeautifulSoup(resp.text, "html.parser")
            target_table = None
            for tbl in soup.select("table.type2"):
                head_txt = tbl.get_text(" ", strip=True)
                if "기관" in head_txt and "외국인" in head_txt and "보유율" in head_txt:
                    target_table = tbl
                    break
            if target_table:
                for tr in target_table.select("tr"):
                    tds = tr.select("td")
                    if len(tds) < 9:
                        continue
                    dt_txt = tds[0].get_text(strip=True)
                    if not re.match(r"^\d{4}\.\d{2}\.\d{2}$", dt_txt):
                        continue
                    close_v = _parse_float(tds[1].get_text(strip=True))
                    vol_v = _parse_int(tds[4].get_text(strip=True))
                    inst_net = _parse_int(tds[5].get_text(strip=True))
                    foreign_net = _parse_int(tds[6].get_text(strip=True))
                    hold_pct = _parse_float(tds[8].get_text(strip=True))
                    if close_v > 0:
                        daily_rows.append({
                            "date": dt_txt.replace(".", "-"),
                            "close": close_v,
                            "volume": vol_v,
                            "inst_net": inst_net,
                            "foreign_net": foreign_net,
                            "foreign_hold_pct": hold_pct,
                        })
        except Exception:
            pass

    if not daily_rows:
        return None

    daily_rows.sort(key=lambda x: x["date"])
    summary = _summarize_investor_flow(daily_rows)
    with _CACHE_LOCK:
        _FLOW_CACHE[code] = (now, summary)
    return summary

def fetch_multiple_investor_flows(codes, max_workers=10):
    results = {}
    if not codes:
        return results
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(fetch_stock_investor_flow, c, True): c for c in codes}
        for fut in as_completed(fut_map):
            c = fut_map[fut]
            try:
                res = fut.result()
                if res:
                    results[c] = res
            except Exception:
                pass
    return results


def fetch_market_investor_summary():
    """
    Fetches today's KOSPI & KOSDAQ Foreign / Institution / Retail net buy (억원) from Naver Finance.
    """
    out = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        try:
            url = f"https://finance.naver.com/sise/sise_index.naver?code={mkt}"
            resp = HTTP_SESSION.get(url, headers=HEADERS, timeout=7)
            resp.raise_for_status()
            resp.encoding = "euc-kr"
            soup = BeautifulSoup(resp.text, "html.parser")
            box = soup.select_one("dl.lst_kos_info")
            if box:
                txt = box.get_text(" ", strip=True)
                m_per = re.search(r"개인\s*([+\-]?[\d,]+)억", txt)
                m_for = re.search(r"외국인\s*([+\-]?[\d,]+)억", txt)
                m_ins = re.search(r"기관\s*([+\-]?[\d,]+)억", txt)
                if m_per or m_for or m_ins:
                    out[mkt] = {
                        "retail": _parse_int(m_per.group(1)) if m_per else 0,
                        "foreign": _parse_int(m_for.group(1)) if m_for else 0,
                        "inst": _parse_int(m_ins.group(1)) if m_ins else 0,
                    }
        except Exception:
            pass
    return out


def fetch_vix_ohlcv():
    cache_key = "VIX_day_1y"
    now = time.time()
    with _CACHE_LOCK:
        cached = _OHLCV_CACHE.get(cache_key)
        if cached and (now - cached[0] < CACHE_TTL_SECONDS):
            return cached[1].copy()

    url = "https://query1.finance.yahoo.com/v8/finance/chart/%5EVIX?range=1y&interval=1d"
    try:
        resp = HTTP_SESSION.get(url, headers=HEADERS, timeout=8)
        resp.raise_for_status()
        data = resp.json()
        res = data["chart"]["result"][0]
        timestamps = res["timestamp"]
        quote = res["indicators"]["quote"][0]
        rows = []
        for i, ts in enumerate(timestamps):
            c = quote["close"][i]
            if c is None:
                continue
            dt = pd.to_datetime(ts, unit="s").normalize()
            o = quote["open"][i] if quote["open"][i] is not None else c
            h = quote["high"][i] if quote["high"][i] is not None else c
            l = quote["low"][i] if quote["low"][i] is not None else c
            rows.append((dt, float(o), float(h), float(l), float(c), 0.0))
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
        df = df.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")
        with _CACHE_LOCK:
            _OHLCV_CACHE[cache_key] = (now, df.copy())
        return df
    except Exception:
        return pd.DataFrame()




def fetch_monthly_ohlcv(code, daily_df=None, count=260, use_cache=True):
    """
    v15.1: Fetches up to 15 years (180 months) of monthly OHLCV from Naver fchart
    and syncs the current (latest) month bar with daily_df so today's price is always exact.
    """
    mdf = fetch_naver_fchart(code, count=count, timeframe="month", use_cache=use_cache, sync_recent=False)
    if (mdf is None or mdf.empty) and daily_df is not None and not daily_df.empty:
        # Fallback: resample daily_df to calendar month-end (pandas 1.x/2.x/3.x safe!)
        tmp = daily_df.copy()
        tmp["_ym"] = tmp.index.to_period("M")
        g = tmp.groupby("_ym", sort=True)
        mdf = pd.DataFrame({
            "open": g["open"].first(),
            "high": g["high"].max(),
            "low": g["low"].min(),
            "close": g["close"].last(),
            "volume": g["volume"].sum(),
        })
        mdf.index = [p.to_timestamp(how="end").normalize() for p in mdf.index]
        mdf.index.name = "date"
        return mdf

    if mdf is None or mdf.empty:
        return pd.DataFrame()

    # Sync current month bar with latest daily_df if available
    if daily_df is not None and not daily_df.empty:
        try:
            last_d_ts = daily_df.index[-1]
            cur_ym = last_d_ts.to_period("M")
            cur_m_daily = daily_df[daily_df.index.to_period("M") == cur_ym]
            if not cur_m_daily.empty:
                m_open = float(cur_m_daily["open"].iloc[0])
                m_high = float(cur_m_daily["high"].max())
                m_low = float(cur_m_daily["low"].min())
                m_close = float(cur_m_daily["close"].iloc[-1])
                m_vol = float(cur_m_daily["volume"].sum())
                if mdf.index[-1].to_period("M") == cur_ym:
                    idx_last = mdf.index[-1]
                    mdf.loc[idx_last, "high"] = max(float(mdf.loc[idx_last, "high"]), m_high)
                    mdf.loc[idx_last, "low"] = min(float(mdf.loc[idx_last, "low"]), m_low)
                    mdf.loc[idx_last, "close"] = m_close
                    if m_vol > float(mdf.loc[idx_last, "volume"]):
                        mdf.loc[idx_last, "volume"] = m_vol
                elif cur_ym > mdf.index[-1].to_period("M"):
                    new_row = pd.DataFrame(
                        [{"open": m_open, "high": m_high, "low": m_low, "close": m_close, "volume": m_vol}],
                        index=[last_d_ts.normalize()],
                    )
                    mdf = pd.concat([mdf, new_row])
        except Exception:
            pass
    return mdf


def fetch_multiple_ohlcv(codes, count=1400, max_workers=10):
    results = {}
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(fetch_naver_fchart, code, count, "day", True): code for code in codes}
        for fut in as_completed(fut_map):
            code = fut_map[fut]
            try:
                df = fut.result()
                if df is not None and not df.empty:
                    results[code] = df
            except Exception:
                pass
    return results


def fetch_latest_prices(codes):
    price_map = {}
    if not codes:
        return price_map
    with ThreadPoolExecutor(max_workers=8) as ex:
        fut_map = {ex.submit(fetch_naver_fchart, c, 5, "day", True): c for c in codes}
        for fut in as_completed(fut_map):
            code = fut_map[fut]
            try:
                df = fut.result()
                if df is not None and not df.empty:
                    price_map[code] = float(df["close"].iloc[-1])
            except Exception:
                pass
    return price_map




def _lookup_stock_basic_mobile(code):
    """Fast Naver Mobile JSON lookup for a 6-digit domestic stock code."""
    code_s = re.sub(r"\D", "", str(code or ""))
    if len(code_s) != 6:
        return None
    try:
        resp = HTTP_SESSION.get(f"https://m.stock.naver.com/api/stock/{code_s}/basic", timeout=4.0)
        if resp.status_code != 200:
            return None
        data = resp.json()
        name = str(data.get("stockName") or "").strip()
        if not name:
            return None
        ex_info = data.get("stockExchangeType") or {}
        ex_name = str(ex_info.get("name") or data.get("stockExchangeName") or "").upper()
        if "KOSDAQ" in ex_name or "코스닥" in ex_name:
            market = "KOSDAQ"
        elif "KONEX" in ex_name or "코넥스" in ex_name:
            return None
        else:
            market = "KOSPI"
        end_type = str(data.get("stockEndType") or "").lower()
        if end_type in ("etf", "etn"):
            return {"code": code_s, "name": name, "market": "ETF", "sector": "ETF", "is_etf": True}
        sector = str(data.get("industryName") or "").strip() or "개별기업"
        return {"code": code_s, "name": name, "market": market, "sector": sector, "is_etf": False}
    except Exception:
        return None


def _lookup_annual_revenue_mobile(code):
    """Fetches confirmed annual revenue (억원) from Naver Mobile Finance JSON API."""
    code_s = re.sub(r"\D", "", str(code or ""))
    if len(code_s) != 6:
        return None
    try:
        resp = HTTP_SESSION.get(f"https://m.stock.naver.com/api/stock/{code_s}/finance/annual", timeout=4.5)
        if resp.status_code != 200:
            return None
        data = resp.json()
        fin = data.get("financeInfo") or {}
        # Column titles to detect (E) estimates
        col_titles = fin.get("trTitleList") or []
        est_keys = set()
        for ct in col_titles:
            if isinstance(ct, dict):
                k = str(ct.get("key") or "")
                is_e = str(ct.get("isConsensus") or "").upper() == "Y" or "(E)" in str(ct.get("title") or "").upper()
                if is_e and k:
                    est_keys.add(k)

        for row in (fin.get("rowList") or []):
            title = str(row.get("title") or "")
            if "매출액" in title or "영업수익" in title:
                cols = row.get("columns") or {}
                confirmed, all_v = [], []
                for k in sorted(cols.keys()):
                    cell = cols.get(k) or {}
                    v = _parse_float(cell.get("value", 0))
                    if v > 0:
                        all_v.append(v)
                        if k not in est_keys:
                            confirmed.append(v)
                if confirmed:
                    return confirmed[-1]
                if all_v:
                    return all_v[-1]
                break
    except Exception:
        pass
    return None


def search_kr_stocks_by_name(query, limit=12):
    """
    v16.1: Searches Korean KOSPI/KOSDAQ individual stocks by name OR 6-digit code.
    Uses Naver Stock Autocomplete + legacy autocomplete + direct 6-digit Mobile Basic API fallback
    so stocks like 249420 (일동제약) are ALWAYS found reliably on both PC and Vercel!
    """
    q = str(query or "").strip()
    if not q:
        return []

    found = []
    seen = set()

    def _add_item(code, name, market):
        code_s = re.sub(r"\D", "", str(code or ""))
        name_s = str(name or "").strip()
        if len(code_s) != 6 or not name_s or code_s in seen:
            return
        mkt_raw = str(market or "KOSPI")
        mkt_u = mkt_raw.upper()
        if "KONEX" in mkt_u or "코넥스" in mkt_raw or "ETF" in mkt_u or "ETN" in mkt_u:
            return
        if "코스닥" in mkt_raw or "KOSDAQ" in mkt_u:
            mkt_clean = "KOSDAQ"
        else:
            mkt_clean = "KOSPI"
        banned, _ = is_banned_product(name_s, code_s)
        if banned:
            return
        seen.add(code_s)
        found.append({"code": code_s, "name": name_s, "market": mkt_clean})

    # 1) Direct 6-digit code check via Naver Mobile Basic API (100% reliable for codes like 249420!)
    digits_only = re.sub(r"\D", "", q)
    if len(digits_only) == 6:
        basic = _lookup_stock_basic_mobile(digits_only)
        if basic and not basic.get("is_etf"):
            _add_item(basic["code"], basic["name"], basic["market"])

    # 2) Naver Pay Stock Autocomplete JSON API
    try:
        resp = HTTP_SESSION.get(
            "https://ac.stock.naver.com/ac",
            params={"q": q, "target": "stock"},
            timeout=3.5,
        )
        if resp.status_code == 200:
            data = resp.json()
            for item in (data.get("items") or []):
                nation = str(item.get("nationCode") or "").upper()
                if nation and nation != "KOR":
                    continue
                tp = str(item.get("typeCode") or "").upper()
                tn = str(item.get("typeName") or "")
                if tp and not any(k in tp for k in ("KOSPI", "KOSDAQ")) and not any(k in tn for k in ("코스피", "코스닥")):
                    continue
                _add_item(item.get("code") or item.get("reutersCode"), item.get("name"), tp or tn or "KOSPI")
                if len(found) >= limit:
                    break
    except Exception:
        pass

    # 3) Naver Finance legacy autocomplete API fallback
    if len(found) < 3:
        try:
            resp = HTTP_SESSION.get(
                "https://ac.finance.naver.com/ac",
                params={
                    "q": q, "q_enc": "utf-8", "st": "111", "frm": "stock",
                    "r_format": "json", "r_enc": "utf-8", "r_unicode": "0",
                    "t_koreng": "1", "r_lt": "111",
                },
                timeout=3.5,
            )
            if resp.status_code == 200:
                data = resp.json()
                groups = data.get("items") or []
                rows = groups[0] if (groups and isinstance(groups[0], list)) else []
                for row in rows:
                    if isinstance(row, list) and len(row) >= 3:
                        c_val = row[0][0] if isinstance(row[0], list) and row[0] else row[0]
                        n_val = row[1][0] if isinstance(row[1], list) and row[1] else row[1]
                        m_val = row[2][0] if isinstance(row[2], list) and row[2] else row[2]
                        _add_item(c_val, n_val, m_val)
                        if len(found) >= limit:
                            break
        except Exception:
            pass

    return found[:limit]


def validate_and_lookup_kr_stock(code):
    code = re.sub(r"\D", "", str(code or ""))
    if len(code) != 6:
        raise ValueError("종목코드는 6자리 숫자여야 합니다. (예: 005930)")

    name = None
    market = "KOSPI"
    sector = "개별기업"
    revenue_eok = None

    # 1) Primary fast JSON lookup via Naver Mobile API (works reliably on both PC & overseas Vercel servers!)
    mob_basic = _lookup_stock_basic_mobile(code)
    if mob_basic:
        if mob_basic.get("is_etf"):
            raise ValueError(f"[{mob_basic['name']}] ETF/ETN 상품은 대결 규칙상 투자할 수 없습니다.")
        name = mob_basic["name"]
        market = mob_basic["market"]
        sector = mob_basic["sector"]
        revenue_eok = _lookup_annual_revenue_mobile(code)

    # 2) Desktop Naver Finance HTML lookup (fills missing name, sector, or revenue)
    if not name or revenue_eok is None or sector == "개별기업":
        try:
            url = f"https://finance.naver.com/item/main.naver?code={code}"
            resp = HTTP_SESSION.get(url, headers=HEADERS, timeout=8)
            if resp.status_code == 200:
                resp.encoding = "euc-kr"
                soup = BeautifulSoup(resp.text, "html.parser")
                if not name:
                    title_el = soup.select_one(".wrap_company h2 a") or soup.select_one(".wrap_company h2")
                    if title_el:
                        name = title_el.get_text(strip=True)
                img_el = soup.select_one(".wrap_company .description img")
                if img_el:
                    alt = (img_el.get("alt") or "").upper()
                    if "KOSDAQ" in alt or "코스닥" in alt:
                        market = "KOSDAQ"
                    elif "ETF" in alt or "ETN" in alt:
                        raise ValueError(f"[{name or code}] ETF/ETN 상품은 대결 규칙상 투자할 수 없습니다.")
                sector_el = soup.select_one(".section.trade_compare h4 em a")
                if sector_el:
                    sec_t = sector_el.get_text(strip=True)
                    if sec_t:
                        sector = sec_t

                if revenue_eok is None:
                    table = soup.select_one("div.section.cop_analysis table.tb_type1")
                    if table:
                        annual_headers = []
                        thead_rows = table.select("thead tr")
                        if len(thead_rows) >= 2:
                            annual_headers = [th.get_text(strip=True) for th in thead_rows[1].select("th")[:4]]
                        for tr in table.select("tbody tr"):
                            th = tr.select_one("th")
                            if th and ("매출액" in th.get_text() or "영업수익" in th.get_text()):
                                tds = tr.select("td")[:4]
                                confirmed_vals, all_vals = [], []
                                for idx_c, td in enumerate(tds):
                                    txt = td.get_text(strip=True).replace(",", "")
                                    try:
                                        val = float(txt)
                                        if val > 0:
                                            all_vals.append(val)
                                            hdr = annual_headers[idx_c] if idx_c < len(annual_headers) else ""
                                            if "(E)" not in hdr.upper():
                                                confirmed_vals.append(val)
                                    except Exception:
                                        pass
                                if confirmed_vals:
                                    revenue_eok = confirmed_vals[-1]
                                elif all_vals:
                                    revenue_eok = all_vals[-1]
                                break
        except ValueError:
            raise
        except Exception:
            pass

    if not name:
        raise ValueError(f"종목코드 {code}를 네이버 금융에서 찾을 수 없습니다.")

    banned, reason = is_banned_product(name, code)
    if banned:
        raise ValueError(f"[{name}] {reason}")

    if revenue_eok is None:
        raise ValueError(
            f"[{name}] 최근 연간 매출액 정보를 확인할 수 없습니다. "
            "(ETF·스팩·신규상장·비정상 종목은 추가가 제한됩니다)"
        )
    if revenue_eok < 1000.0:
        raise ValueError(
            f"[{name}] 최근 연매출이 약 {revenue_eok:,.0f}억원으로, "
            "대결 규칙(연매출 1,000억원 이상)을 충족하지 못합니다."
        )

    df = fetch_naver_fchart(code, count=30, use_cache=False)
    if df.empty:
        raise ValueError(f"[{name}] 차트 데이터를 불러올 수 없습니다.")

    return {
        "code": code,
        "name": name,
        "market": market,
        "sector": sector,
        "revenue_eok": round(revenue_eok, 1),
        "current_price": float(df["close"].iloc[-1]),
    }

def _resample_krx_240m(df_60m):
    """
    v11.0 Toss 240-minute 3-bars/day Parity Resampler (방식 A):
    - If raw data contains NXT extended hours (08:xx or >= 16:xx):
        Uses exact Toss integrated 240m buckets: 08:00 (08~11), 12:00 (12~15), 16:00 (16~19)
    - If raw data covers KRX regular hours only (09:00~15:59, e.g., Yahoo 60m):
        Splits each trading day into 3 balanced sessions: 09:00 (09~10), 11:00 (11~12), 13:00 (13~15)
        so that 3 bars/day EXACTLY matches Toss 240m's calendar window for Ichimoku (9,26,52),
        120MA (40d), 200MA (67d), Bollinger(20), and DMI(14)!
    """
    if df_60m is None or df_60m.empty:
        return pd.DataFrame()
    tmp = df_60m.copy()
    hours = tmp.index.hour
    has_nxt = bool(((hours == 8) | (hours >= 16)).any())

    bucket_ts = []
    if has_nxt:
        for ts in tmp.index:
            h = ts.hour
            base_d = ts.normalize()
            if h < 12:
                bucket_ts.append(base_d + pd.Timedelta(hours=8))
            elif h < 16:
                bucket_ts.append(base_d + pd.Timedelta(hours=12))
            else:
                bucket_ts.append(base_d + pd.Timedelta(hours=16))
    else:
        for ts in tmp.index:
            h = ts.hour
            base_d = ts.normalize()
            if h < 11:
                bucket_ts.append(base_d + pd.Timedelta(hours=9))
            elif h < 13:
                bucket_ts.append(base_d + pd.Timedelta(hours=11))
            else:
                bucket_ts.append(base_d + pd.Timedelta(hours=13))

    tmp["bucket"] = bucket_ts
    agg = tmp.groupby("bucket", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    ).dropna(subset=["close"])
    agg.index.name = "date"
    agg.attrs["session_mode"] = "nxt_3bar" if has_nxt else "krx_3bar_toss"
    return agg


def fetch_kr_240m_ohlcv(code, market="KOSPI", use_cache=True):
    """
    Fetches 1 year of 60-minute candles from Yahoo Finance and aggregates them
    into ~360-480 KRX 240-minute candles (enough for exact 240m 120MA & 200MA!).
    """
    now = time.time()
    if use_cache:
        with _CACHE_LOCK:
            cached = _OHLCV_240M_CACHE.get(code)
            if cached and (now - cached[0] < FLOW_CACHE_TTL_SECONDS):
                return cached[1].copy()

    suffixes = [".KQ", ".KS"] if str(market).upper() == "KOSDAQ" else [".KS", ".KQ"]
    for suf in suffixes:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{code}{suf}?range=1y&interval=60m"
        try:
            resp = HTTP_SESSION.get(url, timeout=5.0)
            if resp.status_code != 200:
                continue
            data = resp.json()
            chart_res = (data.get("chart") or {}).get("result") or []
            if not chart_res:
                continue
            res = chart_res[0]
            timestamps = res.get("timestamp") or []
            quote = ((res.get("indicators") or {}).get("quote") or [{}])[0]
            opens = quote.get("open") or []
            highs = quote.get("high") or []
            lows = quote.get("low") or []
            closes = quote.get("close") or []
            vols = quote.get("volume") or []

            rows = []
            for i, ts in enumerate(timestamps):
                c = closes[i] if i < len(closes) else None
                if c is None or c <= 0:
                    continue
                dt_kst = pd.to_datetime(ts, unit="s", utc=True).tz_convert("Asia/Seoul").tz_localize(None)
                o = opens[i] if (i < len(opens) and opens[i] is not None and opens[i] > 0) else c
                h = highs[i] if (i < len(highs) and highs[i] is not None and highs[i] > 0) else max(o, c)
                l = lows[i] if (i < len(lows) and lows[i] is not None and lows[i] > 0) else min(o, c)
                v = vols[i] if (i < len(vols) and vols[i] is not None) else 0.0
                h = max(float(h), float(o), float(c))
                l = min(float(l), float(o), float(c))
                rows.append((dt_kst, float(o), h, l, float(c), float(v)))

            if len(rows) < 60:
                continue

            df_60 = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
            df_60 = df_60.drop_duplicates(subset=["date"]).sort_values("date").set_index("date")
            df_240 = _resample_krx_240m(df_60)
            if not df_240.empty:
                with _CACHE_LOCK:
                    _OHLCV_240M_CACHE[code] = (now, df_240.copy())
                return df_240
        except Exception:
            continue

    # Secondary fallback: Naver Pay Securities minute API (60m bars -> 240m KRX aggregation)
    try:
        end_dt = pd.Timestamp.now(tz="Asia/Seoul")
        start_dt = end_dt - pd.Timedelta(days=120)
        n_url = (
            f"https://api.stock.naver.com/chart/domestic/item/{code}/minute"
            f"?startDateTime={start_dt.strftime('%Y%m%d')}0900"
            f"&endDateTime={end_dt.strftime('%Y%m%d')}1600"
        )
        resp = HTTP_SESSION.get(n_url, timeout=4.5)
        if resp.status_code == 200:
            arr = resp.json()
            if isinstance(arr, list) and len(arr) >= 60:
                rows = []
                for item in arr:
                    dt_raw = str(item.get("localDateTime", ""))
                    if len(dt_raw) < 12:
                        continue
                    c = _parse_float(item.get("currentPrice") or item.get("closePrice") or 0)
                    if c <= 0:
                        continue
                    dt = pd.to_datetime(dt_raw[:12], format="%Y%m%d%H%M")
                    o = _parse_float(item.get("openPrice") or c) or c
                    h = max(_parse_float(item.get("highPrice") or c), o, c)
                    l = min(_parse_float(item.get("lowPrice") or c) or c, o, c)
                    v = _parse_float(item.get("accumulatedTradingVolume") or 0)
                    rows.append((dt, o, h, l, c, v))
                if len(rows) >= 40:
                    df_m = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"]).drop_duplicates(subset=["date"]).sort_values("date").set_index("date")
                    df_240 = _resample_krx_240m(df_m)
                    if not df_240.empty:
                        with _CACHE_LOCK:
                            _OHLCV_240M_CACHE[code] = (now, df_240.copy())
                        return df_240
    except Exception:
        pass

    return pd.DataFrame()


def fetch_multiple_240m_ohlcv(code_market_pairs, max_workers=16):
    """Concurrently fetches 240-minute OHLCV for a list of (code, market) tuples."""
    results = {}
    if not code_market_pairs:
        return results
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(fetch_kr_240m_ohlcv, c, m, True): c for c, m in code_market_pairs}
        for fut in as_completed(fut_map):
            c = fut_map[fut]
            try:
                df240 = fut.result()
                if df240 is not None and not df240.empty:
                    results[c] = df240
            except Exception:
                pass
    return results




def fetch_stock_valuation(code, use_cache=True):
    """
    v13.0: Fetches PER, PBR, Sector PER (동일업종 PER) from Naver Finance.
    Primary: Naver Mobile Integration JSON API (fast, lightweight).
    Fallback: Naver Desktop main.naver HTML table.
    """
    now = time.time()
    if use_cache:
        with _CACHE_LOCK:
            cached = _VALUATION_CACHE.get(code)
            if cached and (now - cached[0] < VALUATION_CACHE_TTL_SECONDS):
                return dict(cached[1])

    per_val = None
    cns_per = None
    pbr_val = None
    sector_per = None
    div_yield = 0.0

    # Primary: Naver Mobile Integration JSON API
    try:
        m_url = f"https://m.stock.naver.com/api/stock/{code}/integration"
        resp = HTTP_SESSION.get(m_url, headers=HEADERS, timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            for item in (data.get("totalInfos") or []):
                k_code = str(item.get("code", "")).lower()
                k_name = str(item.get("key", "")).upper()
                val_s = str(item.get("value", "")).strip()
                if not val_s or "N/A" in val_s.upper() or val_s == "-":
                    continue
                num = _parse_float(val_s)
                if k_code == "per" or k_name == "PER":
                    per_val = num
                elif k_code == "cnsper" or "추정PER" in k_name:
                    cns_per = num
                elif k_code == "pbr" or k_name == "PBR":
                    pbr_val = num
                elif "배당수익률" in k_name:
                    div_yield = num
            # Estimate sector PER from industryCompareInfo if present
            peer_pers = []
            for peer in (data.get("industryCompareInfo") or []):
                pv = _parse_float(peer.get("per", 0))
                if 1.0 < pv < 150.0:
                    peer_pers.append(pv)
            if peer_pers:
                sector_per = round(float(np.median(peer_pers)), 2)
    except Exception:
        pass

    # Fallback / Supplement: Naver Desktop main.naver (provides exact 동일업종 PER + #_per/#_pbr)
    # Only fall back to heavy desktop HTML if mobile JSON returned neither PER nor PBR!
    if per_val is None and pbr_val is None:
        try:
            url = f"https://finance.naver.com/item/main.naver?code={code}"
            resp = HTTP_SESSION.get(url, timeout=3.5)
            if resp.status_code == 200:
                resp.encoding = "euc-kr"
                soup = BeautifulSoup(resp.text, "html.parser")
                if per_val is None:
                    el = soup.select_one("#_per")
                    if el:
                        v = _parse_float(el.get_text(strip=True))
                        if v != 0:
                            per_val = v
                if cns_per is None:
                    el = soup.select_one("#_cns_per")
                    if el:
                        v = _parse_float(el.get_text(strip=True))
                        if v != 0:
                            cns_per = v
                if pbr_val is None:
                    el = soup.select_one("#_pbr")
                    if el:
                        v = _parse_float(el.get_text(strip=True))
                        if v > 0:
                            pbr_val = v
                if sector_per is None:
                    txt = soup.get_text(" ", strip=True)
                    m_sp = re.search(r"동일업종\s*PER\s*([+\-]?[\d,.]+)배", txt)
                    if m_sp:
                        sv = _parse_float(m_sp.group(1))
                        if sv > 0:
                            sector_per = sv
        except Exception:
            pass

    eff_per = per_val if (per_val is not None and per_val != 0) else (cns_per if (cns_per is not None and cns_per != 0) else 0.0)
    eff_pbr = pbr_val if (pbr_val is not None and pbr_val > 0) else 0.0
    eff_sec_per = sector_per if (sector_per is not None and sector_per > 0) else 0.0
    available = bool(eff_per != 0 or eff_pbr > 0)

    res = {
        "available": available,
        "per": round(float(eff_per), 2),
        "pbr": round(float(eff_pbr), 2),
        "sector_per": round(float(eff_sec_per), 2),
        "div_yield": round(float(div_yield), 2),
        "is_deficit": bool(available and eff_per <= 0),
    }
    if available:
        with _CACHE_LOCK:
            _VALUATION_CACHE[code] = (now, dict(res))
    return res


def fetch_multiple_valuations(codes, max_workers=12):
    results = {}
    if not codes:
        return results
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        fut_map = {ex.submit(fetch_stock_valuation, c, True): c for c in codes}
        for fut in as_completed(fut_map):
            c = fut_map[fut]
            try:
                res = fut.result()
                if res and res.get("available"):
                    results[c] = res
            except Exception:
                pass
    return results


def clear_cache():
    with _CACHE_LOCK:
        _OHLCV_CACHE.clear()
        _FLOW_CACHE.clear()
        _OHLCV_240M_CACHE.clear()
        _VALUATION_CACHE.clear()
