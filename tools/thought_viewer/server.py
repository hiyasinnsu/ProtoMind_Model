"""ProtoMind の思考を見る画面の小さなサーバー（手元専用、127.0.0.1 だけで待ち受ける）。

使い方:
    cd F:\\GLM_PROJECT\\PROTO_MIND
    python tools/thought_viewer/server.py --protomind-dir runs/stage8_pm_v7_2_s2c --extractor-mode hybrid

ブラウザで http://127.0.0.1:8765 を開く。本体のファイルは変更せず、記録はメモリ上だけに持つ。
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HERE = Path(__file__).resolve().parent


class ViewerState:
    """読み込んだ本体と記録係を1組だけ持つ。重い処理は1本ずつ通す。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.agent: Any = None
        self.tracer: Any = None
        self.model_dir: str = ""
        self.extractor_mode: str = ""
        self.loading = False
        self.load_ms = 0.0

    def load(self, model_dir: str, extractor_mode: str) -> dict:
        import torch

        from models.unified_agent import UnifiedProtoMindChat
        from tools.thought_viewer.tracer import ThoughtTracer

        with self.lock:
            self.loading = True
            try:
                if self.tracer is not None:
                    self.tracer.detach()
                self.agent = None
                self.tracer = None
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                path = Path(model_dir)
                if not path.is_absolute():
                    path = ROOT / path
                if not (path / "model_config.json").exists():
                    raise FileNotFoundError(f"重みのフォルダが見つかりません: {path}")
                t0 = time.perf_counter()
                agent = UnifiedProtoMindChat.load(path)
                if extractor_mode:
                    agent.extractor_mode = extractor_mode
                self.agent = agent
                self.tracer = ThoughtTracer(agent)
                self.model_dir = str(model_dir)
                self.extractor_mode = str(agent.extractor_mode)
                self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                return self.status()
            finally:
                self.loading = False

    def status(self) -> dict:
        info: dict[str, Any] = {
            "loaded": self.agent is not None,
            "loading": self.loading,
            "model_dir": self.model_dir,
            "extractor_mode": self.extractor_mode,
            "load_ms": self.load_ms,
        }
        if self.agent is not None:
            info["device"] = str(self.agent.device)
            info["has_neural_extractor"] = (
                getattr(self.agent, "neural_extractor", None) is not None
            )
            info["n_turns"] = len(self.tracer.turns)
        return info

    def require(self) -> None:
        if self.agent is None:
            raise RuntimeError("先に重みを読み込んでください")

    def read(self, text: str, doc_id: str) -> dict:
        with self.lock:
            self.require()
            return self.tracer.run_turn(
                "read",
                text,
                lambda: self.agent.read_document(text, doc_id=doc_id or "doc"),
            )

    def respond(
        self, text: str, n_candidates: int, temperature: float, max_new_tokens: int
    ) -> dict:
        with self.lock:
            self.require()
            return self.tracer.run_turn(
                "respond",
                text,
                lambda: self.agent.respond(
                    text,
                    n_candidates=n_candidates,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                ),
            )

    def reset(self, clear_memory: bool) -> dict:
        with self.lock:
            self.require()
            self.agent.reset_conversation(clear_memory=clear_memory)
            self.tracer.reattach_memory()
            self.tracer.turns.clear()
            return {"ok": True, "memory": self.tracer.memory_snapshot()}

    def memory(self) -> dict:
        with self.lock:
            if self.agent is None:  # 未読み込みなら空の地図を返す
                return {"記憶": [], "一種": [], "因果": [], "帰納した規則": []}
            return self.tracer.memory_snapshot()


STATE = ViewerState()


def _json_default(o: Any) -> Any:
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=str)
    return str(o)


class Handler(BaseHTTPRequestHandler):
    server_version = "ProtoMindThoughtViewer/1"

    def log_message(
        self, fmt: str, *args: Any
    ) -> None:  # 画面の通信を端末に出しすぎない
        if "/api/" in (args[0] if args else ""):
            sys.stderr.write("[viewer] " + (fmt % args) + "\n")

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: Any) -> None:
        self._send(
            code,
            json.dumps(obj, ensure_ascii=False, default=_json_default).encode("utf-8"),
            "application/json; charset=utf-8",
        )

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(
                200, (HERE / "viewer.html").read_bytes(), "text/html; charset=utf-8"
            )
        elif self.path == "/api/status":
            self._json(200, STATE.status())
        elif self.path == "/api/memory":
            self._guard(STATE.memory)
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        try:
            body = self._body()
        except (ValueError, UnicodeDecodeError) as e:
            self._json(400, {"error": f"送られた内容を読めません: {e}"})
            return
        if self.path == "/api/load":
            self._guard(
                lambda: STATE.load(
                    str(body.get("model_dir", "")), str(body.get("extractor_mode", ""))
                )
            )
        elif self.path == "/api/read":
            self._guard(
                lambda: STATE.read(
                    str(body.get("text", "")), str(body.get("doc_id", "doc"))
                )
            )
        elif self.path == "/api/respond":
            self._guard(
                lambda: STATE.respond(
                    str(body.get("text", "")),
                    int(body.get("n_candidates", 1)),
                    float(body.get("temperature", 0.0)),
                    int(body.get("max_new_tokens", 64)),
                )
            )
        elif self.path == "/api/reset":
            self._guard(lambda: STATE.reset(bool(body.get("clear_memory", False))))
        else:
            self._send(404, b"not found", "text/plain")

    def _guard(self, fn: Any) -> None:
        try:
            self._json(200, fn())
        except Exception as e:  # noqa: BLE001  画面に誤りを見せるため、種類を問わず受け止める
            traceback.print_exc()
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


def main() -> None:
    ap = argparse.ArgumentParser(description="ProtoMind の思考を見る画面")
    ap.add_argument(
        "--protomind-dir",
        default="",
        help="起動時に読み込む重みのフォルダ（空なら画面から読み込む）",
    )
    ap.add_argument(
        "--extractor-mode",
        default="",
        help="抜き出し部分の方式（statistical / neural / hybrid）",
    )
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    if args.protomind_dir:
        print(f"[viewer] 重みを読み込んでいます: {args.protomind_dir}")
        st = STATE.load(args.protomind_dir, args.extractor_mode)
        print(
            f"[viewer] 読み込み完了（{st['load_ms'] / 1000:.1f} 秒、{st.get('device')}、方式 {st['extractor_mode']}）"
        )
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(
        f"[viewer] ブラウザで http://127.0.0.1:{args.port} を開いてください（止めるときは Ctrl+C）"
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        if STATE.tracer is not None:
            STATE.tracer.detach()


if __name__ == "__main__":
    main()
