import os
import sys
import json
import time
import socket
import threading
import requests

import db

GIST_STATE_FILE = "longlong_battle_state.json"
GIST_SCAN_FILE = "longlong_scan_snapshot.json"

_SYNC_LOCK = threading.Lock()
_LAST_PULL_AT = 0.0
_LAST_SYNC_MSG = ""


def _get_config_path():
    if db.IS_SERVERLESS:
        return "/tmp/.sync_config.json"
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.dirname(sys.executable), ".sync_config.json")
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), ".sync_config.json")


def get_sync_credentials():
    """
    Loads GitHub Token + Gist ID securely from:
      1) Environment variables (GITHUB_TOKEN / GIST_ID — standard on Vercel!)
      2) Local gitignored `.sync_config.json` (used on Windows PC!)
    """
    env_token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    env_gist = (os.environ.get("GIST_ID") or "").strip()
    if env_token and env_gist:
        return env_token, env_gist, "env"

    cfg_path = _get_config_path()
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            tk = str(cfg.get("github_token") or "").strip()
            gid = str(cfg.get("gist_id") or "").strip()
            if tk and gid:
                return tk, gid, "local_file"
        except Exception:
            pass
    return env_token, env_gist, "none"


def is_configured():
    tk, gid, _ = get_sync_credentials()
    return bool(tk and gid)


def save_local_config(token, gist_id):
    if db.IS_SERVERLESS:
        raise ValueError("Vercel 환경에서는 Vercel 대시보드의 Environment Variables(GITHUB_TOKEN, GIST_ID)에 설정해 주세요.")
    cfg_path = _get_config_path()
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(
            {"github_token": str(token or "").strip(), "gist_id": str(gist_id or "").strip()},
            f,
            ensure_ascii=False,
            indent=2,
        )
    return True


def clear_local_config():
    cfg_path = _get_config_path()
    if os.path.exists(cfg_path):
        try:
            os.remove(cfg_path)
        except Exception:
            pass


def _gh_headers(token):
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def create_private_gist(token, db_path=None):
    """Creates a brand-new Private GitHub Gist initialized with current battle state."""
    token = str(token or "").strip()
    if not token:
        raise ValueError("GitHub Personal Access Token을 입력해 주세요.")

    state_json = json.dumps(db.export_state_dict(db_path=db_path), ensure_ascii=False)
    payload = {
        "description": "롱롱이 vs 나 - PC↔모바일 비공개 동기화 저장소",
        "public": False,
        "files": {
            GIST_STATE_FILE: {"content": state_json},
            GIST_SCAN_FILE: {"content": json.dumps({"last_scan": None, "results": []}, ensure_ascii=False)},
        },
    }
    resp = requests.post("https://api.github.com/gists", headers=_gh_headers(token), json=payload, timeout=10)
    if resp.status_code not in (200, 201):
        try:
            msg = resp.json().get("message", resp.text[:160])
        except Exception:
            msg = resp.text[:160]
        raise ValueError(f"GitHub Gist 생성 실패 ({resp.status_code}): {msg} — 토큰에 'Gists (Read & Write)' 권한이 있는지 확인해 주세요.")

    gist_id = resp.json().get("id", "")
    if not gist_id:
        raise ValueError("생성된 Gist ID를 확인할 수 없습니다.")
    if not db.IS_SERVERLESS:
        save_local_config(token, gist_id)
    return gist_id


def push_state(db_path=None, scan_snapshot=None, sync=None):
    """Pushes battle state (and optional compact scan snapshot) to the Private GitHub Gist."""
    if not is_configured():
        return False

    # On serverless (Vercel), ALWAYS push synchronously so Lambda doesn't freeze before completion!
    run_sync = True if (sync is True or (sync is None and db.IS_SERVERLESS)) else False

    def _do_push():
        global _LAST_SYNC_MSG
        tk, gid, _ = get_sync_credentials()
        if not (tk and gid):
            return False
        with _SYNC_LOCK:
            try:
                files = {}
                state_dict = db.export_state_dict(db_path=db_path)
                files[GIST_STATE_FILE] = {"content": json.dumps(state_dict, ensure_ascii=False)}

                if scan_snapshot is not None:
                    # Save compact scan summary so iPhone opens with latest PC scan immediately!
                    compact_results = []
                    for r in (scan_snapshot.get("results") or []):
                        cr = dict(r)
                        # Drop heavy per-day lists not needed in scanner list
                        cr.pop("recent_5d", None)
                        compact_results.append(cr)
                    snap_obj = {
                        "last_scan": scan_snapshot.get("last_scan"),
                        "market_breadth": scan_snapshot.get("market_breadth"),
                        "sector_board": scan_snapshot.get("sector_board"),
                        "price_map": scan_snapshot.get("price_map"),
                        "results": compact_results,
                    }
                    files[GIST_SCAN_FILE] = {"content": json.dumps(snap_obj, ensure_ascii=False)}

                resp = requests.patch(
                    f"https://api.github.com/gists/{gid}",
                    headers=_gh_headers(tk),
                    json={"files": files},
                    timeout=10,
                )
                if resp.status_code == 200:
                    _LAST_SYNC_MSG = f"동기화 저장 완료 ({db.now_time_str()})"
                    return True
                _LAST_SYNC_MSG = f"저장 오류 ({resp.status_code})"
                return False
            except Exception as e:
                _LAST_SYNC_MSG = f"저장 실패: {e}"
                return False

    if run_sync:
        return _do_push()
    threading.Thread(target=_do_push, daemon=True).start()
    return True


def pull_state(db_path=None, force=False, include_scan=True):
    """
    Pulls latest battle state (and optional scan snapshot) from Private GitHub Gist.
    Returns (pulled_state: bool, scan_snapshot: dict | None)
    """
    global _LAST_PULL_AT, _LAST_SYNC_MSG
    if not is_configured():
        return False, None

    now = time.time()
    min_interval = 4.0 if db.IS_SERVERLESS else 15.0
    if not force and (now - _LAST_PULL_AT < min_interval):
        return False, None

    tk, gid, _ = get_sync_credentials()
    if not (tk and gid):
        return False, None

    with _SYNC_LOCK:
        try:
            resp = requests.get(f"https://api.github.com/gists/{gid}", headers=_gh_headers(tk), timeout=8)
            if resp.status_code != 200:
                _LAST_SYNC_MSG = f"불러오기 오류 ({resp.status_code})"
                return False, None

            _LAST_PULL_AT = time.time()
            files = (resp.json().get("files") or {})

            pulled_state = False
            st_file = files.get(GIST_STATE_FILE)
            if st_file and st_file.get("content"):
                cloud_data = json.loads(st_file["content"])
                cloud_ts = str(cloud_data.get("last_mutation_at") or "")
                local_ts = str(db.get_setting("last_mutation_at", "", db_path=db_path) or "")
                # Import if forced, local has no mutations yet (e.g., Vercel cold start), or cloud is newer!
                if force or (not local_ts) or (cloud_ts and cloud_ts > local_ts):
                    db.import_state_dict(cloud_data, db_path=db_path)
                    pulled_state = True
                    _LAST_SYNC_MSG = f"클라우드 동기화 완료 ({db.now_time_str()})"

            scan_snap = None
            if include_scan:
                sc_file = files.get(GIST_SCAN_FILE)
                if sc_file:
                    raw_c = sc_file.get("content")
                    if sc_file.get("truncated") and sc_file.get("raw_url"):
                        r_raw = requests.get(sc_file["raw_url"], headers=_gh_headers(tk), timeout=8)
                        if r_raw.status_code == 200:
                            raw_c = r_raw.text
                    if raw_c:
                        obj = json.loads(raw_c)
                        if obj and obj.get("results"):
                            scan_snap = obj

            return pulled_state, scan_snap
        except Exception as e:
            _LAST_SYNC_MSG = f"불러오기 실패: {e}"
            return False, None


def get_local_lan_ip():
    """Dynamically detects PC's local Wi-Fi IP address at runtime (never saved to repo!)."""
    if db.IS_SERVERLESS:
        return ""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
    except Exception:
        ip = ""
    finally:
        try:
            s.close()
        except Exception:
            pass
    return ip


def get_sync_status():
    tk, gid, source = get_sync_credentials()
    lan_ip = get_local_lan_ip()
    return {
        "configured": bool(tk and gid),
        "source": source,
        "gist_id": gid,
        "token_masked": (tk[:6] + "..." + tk[-4:]) if len(tk) >= 12 else ("설정됨" if tk else ""),
        "is_serverless": db.IS_SERVERLESS,
        "lan_url": f"http://{lan_ip}:5055" if (lan_ip and not db.IS_SERVERLESS) else "",
        "last_message": _LAST_SYNC_MSG,
    }
