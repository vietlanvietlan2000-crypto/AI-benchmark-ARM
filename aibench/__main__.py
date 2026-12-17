"""Dòng lệnh.

  python -m aibench serve [--open]              # mở giao diện web (--open: mở trình duyệt khi đã sẵn sàng)
  python -m aibench models                      # liệt kê model của runtime (Ollama / LM Studio)
  python -m aibench modules                     # liệt kê module và tham số
  python -m aibench detect [--json]             # quét máy xem đã cài LM Studio / Ollama chưa, ở đâu
  python -m aibench run gpu_benchmark -p model=gpt-oss:20b -p runs=3
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from . import runtime as rt
from .core import modules, run_module


async def _models() -> None:
    lm = rt.client()
    try:
        if not await lm.is_up():
            sys.exit(f"Không kết nối được {rt.name()} tại {rt.url()}. "
                     + ("Mở ứng dụng Ollama hoặc chạy: ollama serve" if rt.is_ollama() else "Chạy: lms server start"))
        for m in await lm.list_models():
            print(f"{m.get('type', '?'):11} {m.get('state', ''):11} {(m.get('size_bytes') or 0) / 2**30:6.1f} GB  {m['id']}")
    finally:
        await lm.close()


async def _run(module_id: str, pairs: list[str]) -> None:
    params = dict(p.split("=", 1) for p in pairs)
    rec = await run_module(module_id, params, log=print)
    print(f"\n=== {rec['module_name']} | {rec['gpu'].get('name', 'GPU ?')} | {rec['duration_s']} giây ===")
    for s in rec["result"].get("summary", []):
        print(f"  {s['label']:28} {s['value']} {s.get('unit', '')}")
    for t in rec["result"].get("tables", []):
        print(f"\n{t['title']}")
        for row in t["rows"]:
            print("  " + " | ".join(str(c) for c in row))
    for f in rec["result"].get("files", []):
        print(f"\n{f['label']}: {f['path']}")
    print(f"\nĐã lưu: results/{rec['id']}.json")


def _say(text: str) -> None:
    print(text, flush=True)


def _already_running(url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url + "/api/modules", timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def _serve(host: str, port: int, open_browser: bool) -> None:
    """Khởi động giao diện web theo từng bước, có báo tiến trình; chỉ mở trình duyệt khi máy chủ đã nhận kết nối
    (trước đây run.bat mở trình duyệt ngay nên lần đầu chạy hay gặp trang "không kết nối được")."""
    import socket
    import threading
    import time
    import webbrowser

    url = f"http://{host}:{port}"
    if _already_running(url):
        _say(f"  ✓ AI Bench Spark đang chạy sẵn / already running: {url}")
        if open_browser:
            webbrowser.open(url)
        return
    with socket.socket() as sk:
        if sk.connect_ex((host, port)) == 0:
            sys.exit(f"  ✗ Cổng {port} đang bị chương trình khác dùng / port {port} is used by another program.")

    t0 = time.perf_counter()
    _say("  [2/3] Đang nạp các thành phần của ứng dụng… / Loading app components…")
    import uvicorn

    from . import remote, server
    remote.MAIN = f"http://127.0.0.1:{port}"   # máy chủ cho máy con gọi các tính năng qua cổng của app chính
    _say(f"        ✓ xong / done ({time.perf_counter() - t0:.1f} s)")

    _say("  [3/3] Đang khởi động máy chủ web… / Starting the web server…")
    srv = uvicorn.Server(uvicorn.Config(server.app, host=host, port=port, log_level="warning"))

    def when_ready() -> None:
        while not srv.started:
            if srv.should_exit:
                return
            time.sleep(0.1)
        _say(f"        ✓ xong / done\n\n  ✓ AI Bench Spark đã sẵn sàng / is ready: {url}")
        _say("    Giữ cửa sổ này mở trong khi dùng app; đóng cửa sổ để tắt app.")
        _say("    Keep this window open while using the app; close it to stop the app.\n")
        if open_browser:
            webbrowser.open(url)

    threading.Thread(target=when_ready, daemon=True).start()
    srv.run()
    if not srv.started:
        sys.exit(f"  ✗ Không khởi động được máy chủ web tại {url} / could not start the web server.")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # console Windows mặc định không phải UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    ap = argparse.ArgumentParser(prog="aibench", description="AI Bench Spark: benchmark và chatbot AI chạy qua Ollama hoặc LM Studio (Windows on ARM)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="Mở giao diện web")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--open", action="store_true", help="Mở trình duyệt khi máy chủ đã sẵn sàng")
    s.add_argument("--port", type=int, default=8770)  # khác cổng 8765 của AI Bench để chạy song song được
    sub.add_parser("models", help="Liệt kê model của runtime đang dùng")
    sub.add_parser("modules", help="Liệt kê module")
    st = sub.add_parser("setup", help="Kiểm tra máy, cài phần mềm còn thiếu, gợi ý và tải model")
    st.add_argument("-y", "--yes", action="store_true", help="Không hỏi, lấy lựa chọn mặc định")
    st.add_argument("--lang", choices=["vi", "en"])
    st.add_argument("--runtime", choices=["ollama", "lmstudio"], help="Runtime chạy model (không có thì hỏi)")
    d = sub.add_parser("detect", help="Quét máy xem đã cài LM Studio / Ollama chưa (và ở đâu)")
    d.add_argument("--json", action="store_true")
    r = sub.add_parser("run", help="Chạy 1 module từ dòng lệnh")
    r.add_argument("module")
    r.add_argument("-p", "--param", action="append", default=[], metavar="KEY=VALUE")
    a = ap.parse_args()

    if a.cmd == "serve":
        _serve(a.host, a.port, a.open)
    elif a.cmd == "setup":
        from .setup import main as setup_main

        setup_main(a.yes, a.lang, a.runtime)
    elif a.cmd == "detect":
        from .detect import main as detect_main

        detect_main()
    elif a.cmd == "models":
        asyncio.run(_models())
    elif a.cmd == "modules":
        for m in modules().values():
            print(f"{m.id}: {m.name}\n  {m.description}")
            for p in m.params:
                print(f"    -p {p.key}=<{p.type}>  {p.label} (mặc định: {p.default})")
    elif a.cmd == "run":
        try:
            asyncio.run(_run(a.module, a.param))
        except (RuntimeError, ValueError) as e:
            sys.exit(f"Lỗi: {e}")


if __name__ == "__main__":
    main()
