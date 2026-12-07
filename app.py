"""CA作成ツール: python app.py  ->  http://127.0.0.1:8765  を開く"""
import io
import json
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image

import ca_core as core
import ca_editor
import ca_fit
import ca_lines
import ca_multi

HOST, PORT = "127.0.0.1", 8765
STATIC = Path(__file__).parent / "static"

state = {"running": False, "stop": False, "message": "待機中", "index": 0, "total": 0, "remain": 0}
lock = threading.Lock()


def set_state(**kw):
    with lock:
        state.update(kw)


def paste_worker(items, countdown, interval, send_command):
    """フォーカス中のコメント欄へ 貼り付け(Ctrl+V)→Enter を繰り返す。"""
    try:
        import pyautogui
        import pyperclip
    except ImportError:
        set_state(running=False, message="pyautogui / pyperclip が未インストールです (pip install pyautogui pyperclip)")
        return
    pyautogui.FAILSAFE = True          # マウスを画面の隅に動かすと緊急停止
    pyautogui.PAUSE = 0.05
    mod = "command" if sys.platform == "darwin" else "ctrl"

    def wait(sec):
        end = time.time() + sec
        while time.time() < end:
            if state["stop"]:
                raise InterruptedError
            set_state(remain=max(0, round(end - time.time(), 1)))
            time.sleep(0.1)
        set_state(remain=0)

    def paste(text):
        pyperclip.copy(text)
        time.sleep(0.15)
        pyautogui.hotkey(mod, "v")

    try:
        set_state(message="開始待ち: コメント入力欄をクリックしてください")
        wait(countdown)
        current = None

        def set_command(cmd):
            pyautogui.hotkey("shift", "tab")          # コマンド欄へ
            time.sleep(0.2)
            pyautogui.hotkey(mod, "a"); pyautogui.press("delete")
            paste(cmd)
            time.sleep(0.2)
            pyautogui.press("tab")                    # コメント欄へ
            time.sleep(0.2)

        pyautogui.hotkey(mod, "a"); pyautogui.press("delete")
        for n, (line, cmd) in enumerate(items, 1):
            set_state(index=n, message=f"投稿中 {n}/{len(items)}")
            if send_command and cmd != current:       # 色などが変わる行だけコマンドを入れ直す
                set_state(message=f"コマンド入力中 ({cmd})")
                set_command(cmd)
                current = cmd
            paste(line)
            wait(1.0)
            pyautogui.press("enter")
            if n < len(items):
                wait(max(0.0, interval - 1.0))        # 投稿間隔(5秒以上推奨)
        set_state(message="完了しました")
    except InterruptedError:
        set_state(message="停止しました")
    except pyautogui.FailSafeException:
        set_state(message="緊急停止(マウスが画面の隅)")
    except Exception as e:  # noqa
        set_state(message=f"エラー: {e}")
    finally:
        set_state(running=False, remain=0, stop=False)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _local_ok(self):
        # 他サイトからの操作(CSRF)を防ぐ
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        return host in (f"{HOST}:{PORT}", f"localhost:{PORT}") and (
            origin is None or origin in (f"http://{HOST}:{PORT}", f"http://localhost:{PORT}"))

    def do_GET(self):
        if not self._local_ok():
            return self._json({"error": "forbidden"}, 403)
        path, _, query = self.path.partition("?")
        if path in ("/editor", "/editor.html"):
            b = (STATIC / "editor.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path in ("/", "/index.html"):
            b = (STATIC / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        elif self.path == "/api/status":
            with lock:
                self._json(dict(state))
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        if not self._local_ok():
            return self._json({"error": "forbidden"}, 403)
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        try:
            if self.path == "/api/convert":
                self._convert(body)
            elif self.path == "/api/multi":
                head, _, img = body.partition(b"\n")
                o = json.loads(head)
                pal = [c for c in o.get("palette", []) if c in core.COLORS] or None
                r = ca_multi.convert_multi(Image.open(io.BytesIO(img)), o.get("size", "medium"), bool(o.get("full")),
                                           int(o.get("bg", 240)), int(o.get("ncolors", 6)), pal, int(o.get("limit", 75)),
                                           o.get("engine", "fit"), float(o.get("alpha", 0.8)), bool(o.get("strokes", True)),
                                           o.get("bgMode", "edge"), bool(o.get("premium")), o.get("rows") or None,
                                           bool(o.get("custom")), float(o.get("edge", 1.0)),
                                           int(o.get("lineLayers", 1)), o.get("font") or "defont",
                                           int(o.get("freeLines", 24)), int(o.get("detail", 16)),
                                           min(ca_multi.HIRES_MAX_W, int(o.get("hiresW", 132))), o.get("pos") or "ue",
                                           replace=o.get("out") == "replace", thrift=float(o.get("thrift", 1)),
                                           max_comments=int(o.get("maxComments", ca_multi.MAX_ON_SCREEN) or 0))
                self._json(r)
            elif self.path == "/api/editor/info":
                d = json.loads(body)
                self._json(ca_editor.info(d.get("size", "medium"), int(d.get("W", 132)), bool(d.get("full", True))))
            elif self.path == "/api/editor/export":
                d = json.loads(body)
                self._json(ca_editor.export(d["cells"], d["colors"], d.get("size", "medium"), int(d.get("W", 132)),
                                            bool(d.get("full", True)), int(d.get("limit", 1023)), bool(d.get("premium"))))
            elif self.path == "/api/editor/parse":
                d = json.loads(body)
                self._json(ca_editor.parse(d if isinstance(d, list) else d.get("items", [])))
            elif self.path == "/api/editor/image":      # 1行目に設定(JSON)、改行のあと画像のバイト列
                head, _, img = body.partition(bytes([10]))
                o = json.loads(head)
                self._json(ca_editor.from_image(Image.open(io.BytesIO(img)), o.get("size", "medium"), int(o.get("W", 132)),
                                                int(o.get("ncolors", 6)), o.get("bgMode", "auto"), bool(o.get("premium")),
                                                bool(o.get("custom"))))
            elif self.path == "/api/glyphs":
                d = json.loads(body)
                self._json({"grid": ca_fit.save_browser_glyphs(d), "free": ca_lines.save_free(d.get("free"), d.get("ua", ""))})
            elif self.path == "/api/analyze":
                self._json(ca_multi.analyze_reference(Image.open(io.BytesIO(body))))
            elif self.path == "/api/preview":
                d = json.loads(body)
                if "layers" in d:
                    L = d["layers"]
                    self._json({"preview": core.render_layers([(L["a"], L["colorA"]), (L["b"], L["colorB"])], d.get("dark", True))})
                else:
                    self._json({"preview": core.render_preview(d["lines"], d.get("colors"), d.get("dark", True))})
            elif self.path == "/api/paste":
                self._paste(json.loads(body))
            elif self.path == "/api/stop":
                set_state(stop=True)
                self._json({"ok": True})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as e:  # noqa
            self._json({"error": str(e)}, 400)

    def _convert(self, body):
        # 先頭に JSON 設定(1行)、改行のあと画像バイト列
        head, _, img = body.partition(b"\n")
        o = json.loads(head)
        im = Image.open(io.BytesIO(img))
        prem = bool(o.get("premium"))
        grid, row_colors, cell_rgb = core.convert(im, int(o.get("threshold", 128)), o.get("mode", "line"), bool(o.get("invert")),
                                                   max(4, min(core.ROWS, int(o.get("rows", core.ROWS)))), prem)
        lines, first = core.grid_to_rows(grid)
        if not lines:
            return self._json({"error": "黒と見なせる部分がありません。しきい値を上げるか、反転/写真モードを試してください。"}, 400)
        command = core.build_command(o.get("position", "ue"), o.get("color", "white"),
                                     bool(o.get("premium")), o.get("size", "big"), o.get("font", "mincho"))
        auto = [row_colors[first + i] or o.get("color", "white") for i in range(len(lines))]
        # 画像の色で2レイヤーに分割(ue / shita で重ねる)
        ga, gb, ca, cb = core.split_layers(grid, cell_rgb, o.get("colorA") or None, o.get("colorB") or None, prem)
        span = (first, first + len(lines) - 1)
        la, _ = core.grid_to_rows(ga, span)
        lb, _ = core.grid_to_rows(gb, span)
        self._json({"lines": lines, "command": command, "autoColors": auto,
                    "layers": {"a": la, "b": lb, "colorA": ca, "colorB": cb,
                               "preview": core.render_layers([(la, ca), (lb, cb)])},
                    "preview": core.render_preview(lines, [o.get("color", "white")] * len(lines))})

    def _paste(self, d):
        with lock:
            if state["running"]:
                return self._json({"error": "すでに実行中です"}, 400)
        items = [(it["line"], it["command"]) for it in d["items"] if it["line"].strip("　  ")]
        if not items:
            return self._json({"error": "投稿する行がありません"}, 400)
        # 投稿順はクライアントが確定済み(shita・重ね・足場を含む)
        set_state(running=True, stop=False, index=0, total=len(items), message="準備中")
        threading.Thread(target=paste_worker, daemon=True, args=(
            items, max(3, int(d.get("countdown", 10))),
            max(5.0, float(d.get("interval", 6))), bool(d.get("sendCommand", True)))).start()
        self._json({"ok": True})


if __name__ == "__main__":
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{HOST}:{PORT}"
    print("CA作成ツール:", url, " (終了: Ctrl+C)")
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
