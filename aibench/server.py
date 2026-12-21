"""Web server: API + giao diện. Chạy: python -m aibench serve"""
from __future__ import annotations

import asyncio
import os
import subprocess
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from .core import GPU_INDEX, ROOT, list_results, load_result, modules, run_module
from .engine import engine_status, ram_total_mb
from .gpu import gpu_info
from . import about, accounts, chat, cloud, gateway, history, llmcloud, translate, video, webchat
from . import runtime as rt
from . import setup as st
from .lmstudio import LMStudio, lmstudio_app

app = FastAPI(title="AI Bench Spark")
WEB = Path(__file__).parent / "web"

# Chỉ cho chạy 1 job tại 1 thời điểm để các phép đo GPU không ảnh hưởng nhau.
jobs: dict[str, dict[str, Any]] = {}
tasks: dict[str, asyncio.Task] = {}
job_images: dict[str, list[dict[str, Any]]] = {}


def _running() -> dict[str, Any] | None:
    return next((j for j in jobs.values() if j["status"] == "running"), None)


chat.busy = _running
app.include_router(chat.router)
app.include_router(history.router)
app.include_router(cloud.router)
app.include_router(llmcloud.router)
app.include_router(translate.router)
app.include_router(video.router)
app.include_router(gateway.router)
app.include_router(webchat.router)
app.include_router(accounts.router)
app.include_router(about.router)


@app.on_event("startup")
async def _gateway_boot() -> None:
    """Máy chủ cho máy con (cổng riêng) tự bật lại nếu lần trước đang bật."""
    await asyncio.to_thread(gateway.boot, asyncio.get_running_loop())


@app.on_event("shutdown")
async def _gateway_down() -> None:
    await asyncio.to_thread(gateway.shutdown)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/logo.png")
async def logo() -> FileResponse:
    return FileResponse(WEB / "logo.png")


@app.get("/logo-mark.png")
async def logo_mark() -> FileResponse:
    return FileResponse(WEB / "logo-mark.png")


@app.get("/api/status")
async def status() -> dict[str, Any]:
    lm = rt.client()
    try:
        up = await lm.is_up()
        models = await lm.list_models() if up else []
        version = await lm.version() if up else ""
    except Exception:  # noqa: BLE001 - runtime đang khởi động / trả lỗi: coi như chưa chạy
        up, models, version = False, [], ""
    finally:
        await lm.close()
    running = _running()
    return {
        "runtime": {**rt.info(), "up": up, "version": version},
        "models": models,
        "gpu": await asyncio.to_thread(gpu_info, GPU_INDEX),
        "engine": await engine_status(),
        "arch": st.machine_arch(),
        "ram_total_mb": ram_total_mb(),
        "running_job": running["id"] if running else None,
    }


def _check_idle() -> None:
    if _running():
        raise HTTPException(409, "Đang có một bài test chạy, hãy đợi hoặc huỷ nó trước")
    if chat.indexing["running"]:
        raise HTTPException(409, "Đang lập chỉ mục tài liệu, hãy đợi xong hoặc bấm Dừng")


@app.put("/api/runtime")
async def set_runtime(body: dict[str, Any]) -> dict[str, Any]:
    """Đổi runtime chạy model (LM Studio / Ollama). Model của runtime cũ vẫn nằm trong bộ nhớ: gỡ trước khi đổi
    để runtime mới có đủ VRAM."""
    new = str(body.get("runtime") or "")
    if new not in rt.NAMES:
        raise HTTPException(400, "Runtime không hợp lệ")
    if rt.info()["env"]:
        raise HTTPException(409, "Runtime đang được đặt cố định bằng biến môi trường AIBENCH_RUNTIME")
    _check_idle()
    if new != rt.current():
        old = rt.client()
        try:
            if body.get("unload", True) and await old.is_up():
                await old.unload_all()
        except Exception:  # noqa: BLE001 - không gỡ được model cũ thì vẫn đổi runtime
            pass
        finally:
            await old.close()
        rt.set_current(new)
    return {"ok": True, **rt.info()}


@app.post("/api/runtime/start")
async def start_runtime() -> dict[str, Any]:
    try:
        if rt.is_ollama():
            from .ollama import Ollama

            await Ollama.start_server()
        else:
            await LMStudio.start_server()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)) from e
    return {"ok": True}


@app.post("/api/runtime/unload")
async def unload_models() -> dict[str, Any]:
    """Gỡ mọi model đang nạp khỏi bộ nhớ để nhường VRAM cho model khác."""
    if _running():
        raise HTTPException(409, "Đang có một bài test chạy, hãy đợi hoặc huỷ nó trước")
    lm = rt.client()
    try:
        await lm.unload_all()
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, str(e)) from e
    finally:
        await lm.close()
    return {"ok": True}


# ---- thư mục model của runtime --------------------------------------------------------------------
def _model_dirs() -> dict[str, Any]:
    cur, default = st.models_dir(), st.default_models_dir()
    cands = [default, cur, *(Path(root) / st.models_folder_name() for root, _f, _t in st.drives())]
    seen: dict[str, Path] = {}
    for p in cands:
        if p == cur or p.is_dir():
            seen.setdefault(str(p).lower().rstrip("\\/"), p)
    key = str(cur).lower().rstrip("\\/")
    return {"current": str(cur), "dirs": [
        {"path": str(p), "models": st.count_models(p), "free_gb": round(st.free_gb(p)), "current": k == key,
         "default": p == default} for k, p in seen.items()]}


@app.get("/api/model-dirs")
async def model_dirs() -> dict[str, Any]:
    return await asyncio.to_thread(_model_dirs)


async def _lm_ids() -> set[str] | None:
    lm = rt.client()
    try:
        return {m["id"] for m in await lm.list_models()} if await lm.is_up() else None
    except Exception:  # noqa: BLE001
        return None
    finally:
        await lm.close()


@app.post("/api/model-dir")
async def set_model_dir(body: dict[str, Any]) -> dict[str, Any]:
    """Đổi thư mục model của runtime.
    LM Studio: ghi cài đặt; restart=True thì tắt hẳn LM Studio, ghi cài đặt rồi mở lại.
    Ollama: ghi biến OLLAMA_MODELS cho tài khoản Windows rồi khởi động lại Ollama (nó chỉ đọc biến này lúc khởi động)."""
    if _running():
        raise HTTPException(409, "Đang có một bài test chạy, hãy đợi hoặc huỷ nó trước")
    path = Path(str(body.get("path", "")).strip().strip('"'))
    if not path.is_absolute():
        raise HTTPException(400, "Đường dẫn thư mục không hợp lệ")
    if rt.is_ollama():
        from .ollama import Ollama

        if not await asyncio.to_thread(st.set_models_dir, path):
            raise HTTPException(500, "Không ghi được biến môi trường OLLAMA_MODELS")
        await asyncio.to_thread(st.stop_ollama)
        try:
            await Ollama.start_server()
        except Exception as e:  # noqa: BLE001
            raise HTTPException(500, f"Đã đổi thư mục nhưng chưa mở lại được Ollama: {e}") from e
        return {"ok": True, "applied": True}
    before = await _lm_ids()
    if body.get("restart"):
        await asyncio.to_thread(subprocess.run, ["taskkill", "/F", "/T", "/IM", "LM Studio.exe"], capture_output=True)
        await asyncio.sleep(2)
    if not await asyncio.to_thread(st.set_models_dir, path):
        raise HTTPException(500, "Không ghi được cài đặt của LM Studio")
    if body.get("restart"):
        exe = lmstudio_app()
        if exe:
            os.startfile(exe)  # noqa: S606
        for _ in range(30):  # chờ LM Studio mở xong rồi bật server
            await asyncio.sleep(2)
            try:
                await LMStudio.start_server()
            except Exception:  # noqa: BLE001
                continue
            if await _lm_ids() is not None:
                return {"ok": True, "applied": True}
        raise HTTPException(500, "LM Studio chưa mở lại được, hãy mở LM Studio bằng tay")
    if before is None:  # LM Studio đang tắt: lần mở tới sẽ dùng thư mục mới
        return {"ok": True, "applied": True}
    for _ in range(4):  # LM Studio đang chạy: xem nó có tự nhận thư mục mới không
        await asyncio.sleep(2)
        if await _lm_ids() != before:
            return {"ok": True, "applied": True}
    return {"ok": True, "applied": False}


@app.get("/api/modules")
async def get_modules() -> list[dict[str, Any]]:
    return [m.describe() for m in modules().values()]


@app.post("/api/jobs")
async def create_job(body: dict[str, Any]) -> dict[str, Any]:
    if _running():
        raise HTTPException(409, "Đang có một bài test chạy, hãy đợi hoặc huỷ nó trước")
    if chat.indexing["running"]:  # lập chỉ mục cũng dùng GPU, chạy cùng lúc thì số đo benchmark sai
        raise HTTPException(409, "Đang lập chỉ mục tài liệu, hãy đợi xong hoặc bấm Dừng")
    mod = modules().get(body.get("module", ""))
    if mod is None:
        raise HTTPException(404, "Không có module này")
    try:
        mod.coerce(body.get("params") or {})
    except (ValueError, TypeError) as e:
        raise HTTPException(400, str(e)) from e

    job = {"id": uuid.uuid4().hex[:12], "module": mod.id, "status": "running", "progress": 0.0,
           "model": (body.get("params") or {}).get("model"),
           "log": [], "result_id": None, "error": None, "images_ver": 0}
    jobs[job["id"]] = job
    images: list[dict[str, Any]] = []
    job_images[job["id"]] = images

    def show(item: dict[str, Any]) -> None:
        if images and images[-1].get("key") == item.get("key"):
            images[-1] = item
        else:
            images.append(item)
        job["images_ver"] += 1

    t0 = time.perf_counter()

    def log(msg: str) -> None:
        job["log"].append(f"[{time.perf_counter() - t0:6.1f}s] {msg}")

    def progress(f: float) -> None:
        job["progress"] = round(f, 3)

    async def runner() -> None:
        try:
            record = await run_module(mod.id, body.get("params") or {}, log, progress, show)
            job["result_id"] = record["id"]
            job["status"] = "done"
            log("Hoàn tất")
        except asyncio.CancelledError:
            job["status"] = "cancelled"
            log("Đã huỷ")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            job["status"] = "error"
            job["error"] = str(e) or type(e).__name__
            log(f"LỖI: {job['error']}")

    tasks[job["id"]] = asyncio.create_task(runner())
    return job


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    if job_id not in jobs:
        raise HTTPException(404, "Không có job này")
    return jobs[job_id]


@app.get("/api/jobs/{job_id}/images")
async def get_job_images(job_id: str) -> list[dict[str, Any]]:
    """Ảnh module đã đưa lên trong lúc chạy (tách riêng để việc hỏi tiến trình luôn nhẹ)."""
    return job_images.get(job_id, [])


@app.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    task = tasks.get(job_id)
    if task and not task.done():
        task.cancel()
    return {"ok": True}


@app.post("/api/open")
async def open_file(body: dict[str, Any]) -> dict[str, Any]:
    """Mở 1 file kết quả bằng ứng dụng mặc định (vd. Excel). Chỉ cho mở file nằm trong thư mục dự án."""
    path = Path(str(body.get("path", ""))).resolve()
    if not path.is_file() or not path.is_relative_to(ROOT) or path.suffix.lower() not in (".xlsx", ".csv", ".json", ".txt"):
        raise HTTPException(400, "Không mở được file này")
    os.startfile(path)  # noqa: S606 - chỉ có trên Windows
    return {"ok": True}


@app.get("/api/results")
async def results() -> list[dict[str, Any]]:
    return list_results()


@app.get("/api/results/{result_id}")
async def result(result_id: str) -> dict[str, Any]:
    r = load_result(result_id)
    if r is None:
        raise HTTPException(404, "Không có kết quả này")
    return r
