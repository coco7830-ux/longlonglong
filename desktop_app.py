import os
import sys
import time
import shutil
import logging
import subprocess
import threading
import webbrowser
import json
import urllib.request

# Silence noisy werkzeug console logs when running windowless via pythonw.exe
logging.getLogger("werkzeug").setLevel(logging.ERROR)

PORT = 5055
APP_VERSION = "16.6"
APP_URL = f"http://127.0.0.1:{PORT}"
APP_TITLE = f"롱롱이 vs 나 · 한국주식 가상투자 대결 v{APP_VERSION}"


def _get_res_dir():
    if getattr(sys, "frozen", False):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def _get_running_info():
    """Returns ping JSON dict if a server is running on localhost:5055, else None."""
    try:
        req = urllib.request.Request(f"{APP_URL}/api/ping", method="GET")
        with urllib.request.urlopen(req, timeout=0.8) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        pass
    return None


def _is_already_running():
    return _get_running_info() is not None


def _ask_existing_to_show():
    try:
        req = urllib.request.Request(f"{APP_URL}/api/window/show", data=b"{}", method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=1.5):
            return True
    except Exception:
        return False


def _ask_existing_to_shutdown():
    """Cleanly terminates an older version still running in system tray so the new version takes over!"""
    try:
        req = urllib.request.Request(f"{APP_URL}/api/app/shutdown", data=b"{}", method="POST")
        req.add_header("Content-Type", "application/json")
        with urllib.request.urlopen(req, timeout=1.5):
            pass
    except Exception:
        pass
    for _ in range(30):
        if not _is_already_running():
            return True
        time.sleep(0.15)
    return False


def _find_app_mode_browser():
    """Finds Edge or Chrome executable for standalone --app window fallback."""
    candidates = [
        os.path.expandvars(r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"),
        os.path.expandvars(r"%ProgramFiles%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"),
        os.path.expandvars(r"%LocalAppData%\Google\Chrome\Application\chrome.exe"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return shutil.which("msedge") or shutil.which("chrome")


def _open_standalone_browser_window():
    """Opens a clean borderless-URL app window (no address bar / tabs)."""
    browser = _find_app_mode_browser()
    if browser:
        try:
            subprocess.Popen(
                [browser, f"--app={APP_URL}", "--window-size=1420,900"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return
        except Exception:
            pass
    webbrowser.open(APP_URL)


def _apply_win32_taskbar_icon(ico_path, title):
    """Applies custom .ico icon to the native pywebview window on Windows."""
    if sys.platform != "win32" or not os.path.exists(ico_path):
        return
    try:
        import ctypes
        user32 = ctypes.windll.user32
        IMAGE_ICON = 1
        LR_LOADFROMFILE = 0x0010
        WM_SETICON = 0x0080
        ICON_SMALL = 0
        ICON_BIG = 1

        # Wait briefly until window handle appears
        hwnd = 0
        for _ in range(30):
            hwnd = user32.FindWindowW(None, title)
            if hwnd:
                break
            time.sleep(0.15)
        if not hwnd:
            return

        hicon_big = user32.LoadImageW(0, ico_path, IMAGE_ICON, 48, 48, LR_LOADFROMFILE)
        hicon_small = user32.LoadImageW(0, ico_path, IMAGE_ICON, 16, 16, LR_LOADFROMFILE)
        if hicon_big:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, hicon_big)
        if hicon_small:
            user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, hicon_small)
    except Exception:
        pass


def main():
    # 1. Smart Single-Instance Check:
    #    - Same version & same folder already running -> bring its window to front.
    #    - OLDER version (e.g. v8/v9) still sitting in tray -> auto-shutdown old version & launch v10.0!
    running = _get_running_info()
    if running is not None:
        cur_dir = os.path.abspath(_get_res_dir())
        same_ver = str(running.get("version", "")) == APP_VERSION
        same_dir = os.path.abspath(str(running.get("app_dir", ""))) == cur_dir if running.get("app_dir") else False
        if same_ver and same_dir:
            _ask_existing_to_show()
            return
        else:
            _ask_existing_to_shutdown()

    # 2. Initialize Flask backend in background daemon thread
    import app as server_mod
    server_mod.initialize()
    server_mod.DESKTOP_HOOKS["is_desktop"] = True

    def _run_flask():
        server_mod.app.run(
            host="0.0.0.0",
            port=PORT,
            debug=False,
            threaded=True,
            use_reloader=False,
        )

    flask_thread = threading.Thread(target=_run_flask, daemon=True)
    flask_thread.start()

    # Wait until local Flask server is ready
    for _ in range(40):
        if _is_already_running():
            break
        time.sleep(0.1)

    res_dir = _get_res_dir()
    logo_png = os.path.join(res_dir, "static", "logo.png")
    favicon_ico = os.path.join(res_dir, "static", "favicon.ico")

    # 3. Try importing optional native desktop libraries
    has_webview = False
    try:
        import webview
        has_webview = True
    except Exception:
        webview = None

    has_tray = False
    try:
        import pystray
        from PIL import Image
        has_tray = True
    except Exception:
        pystray = None
        Image = None

    state = {"window": None, "tray": None, "force_quit": False}

    def show_window():
        w = state.get("window")
        if w is not None:
            try:
                w.restore()
            except Exception:
                pass
            try:
                w.show()
            except Exception:
                pass
        else:
            _open_standalone_browser_window()

    def shutdown_app():
        state["force_quit"] = True
        t = state.get("tray")
        if t is not None:
            try:
                t.stop()
            except Exception:
                pass
        w = state.get("window")
        if w is not None:
            try:
                w.destroy()
            except Exception:
                pass
        os._exit(0)

    def trigger_bg_scan():
        threading.Thread(target=server_mod.perform_full_scan, daemon=True).start()

    server_mod.DESKTOP_HOOKS["show_window"] = show_window
    server_mod.DESKTOP_HOOKS["shutdown_app"] = shutdown_app

    # 4. Start Windows System Tray Icon (stays running even if window is closed!)
    if has_tray and os.path.exists(logo_png):
        try:
            tray_img = Image.open(logo_png).convert("RGBA").resize((64, 64))
            menu = pystray.Menu(
                pystray.MenuItem("📈 창 열기 (롱롱이 vs 나)", lambda icon, item: show_window(), default=True),
                pystray.MenuItem("🔍 지금 전체 신호 스캔", lambda icon, item: trigger_bg_scan()),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("❌ 앱 완전 종료", lambda icon, item: shutdown_app()),
            )
            tray_icon = pystray.Icon("LongLongBattle", tray_img, "롱롱이 vs 나 (실행 중)", menu)
            state["tray"] = tray_icon
            tray_icon.run_detached()
        except Exception:
            state["tray"] = None

    # 5. Launch Native Desktop Window (pywebview) OR Standalone Browser App Mode
    if has_webview:
        server_mod.DESKTOP_HOOKS["mode"] = "pywebview_tray" if state["tray"] else "pywebview"
        try:
            win = webview.create_window(
                APP_TITLE,
                APP_URL,
                width=1420,
                height=900,
                min_size=(960, 650),
                resizable=True,
                text_select=True,
            )
            state["window"] = win

            def on_closing():
                # If system tray is active, hide to tray instead of closing the server!
                if state["tray"] is not None and not state["force_quit"]:
                    try:
                        win.hide()
                    except Exception:
                        pass
                    return False
                return True

            win.events.closing += on_closing
            threading.Thread(target=_apply_win32_taskbar_icon, args=(favicon_ico, APP_TITLE), daemon=True).start()
            webview.start(debug=False)
            shutdown_app()
            return
        except Exception:
            # Fallback cleanly to standalone browser app window if WebView2 runtime has an issue
            state["window"] = None

    # Fallback mode: Standalone Edge/Chrome --app window + Tray daemon keeps server alive!
    server_mod.DESKTOP_HOOKS["mode"] = "app_tray" if state["tray"] else "app_headless"
    _open_standalone_browser_window()

    # Keep background server alive in tray until user clicks "앱 완전 종료"
    try:
        while not state["force_quit"]:
            time.sleep(1.0)
    except KeyboardInterrupt:
        shutdown_app()


if __name__ == "__main__":
    main()
