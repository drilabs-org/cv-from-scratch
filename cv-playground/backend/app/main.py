import base64
import json
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles

from app.cvlib import analytics
from app.registry import TASKS, TaskExecutionError, coerce_params
from app.tasks import p1_opencv  # noqa: F401  # imported to register tasks
from app.tasks import p2_mnist  # noqa: F401  # imported to register tasks

app = FastAPI(title="CV Playground")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _decode_upload(file: UploadFile, raw: bytes):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, f"file cannot be decoded as an image: {file.filename}")
    return img


def _encode_png(img) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise HTTPException(500, "failed to encode output image")
    return base64.b64encode(buf.tobytes()).decode()


@app.post("/api/analyze")
async def analyze_image(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    img = _decode_upload(file, raw)
    return analytics.analyze(img)


@app.get("/api/tasks")
def list_tasks() -> list[dict]:
    return [t.metadata() for t in TASKS.values()]


@app.post("/api/tasks/{task_id}")
async def run_task(
    task_id: str,
    file: UploadFile = File(...),
    params: str = Form("{}"),
) -> dict:
    task = TASKS.get(task_id)
    if task is None:
        raise HTTPException(404, f"task not found: {task_id}")

    raw = await file.read()
    img = _decode_upload(file, raw)

    try:
        values = coerce_params(task, json.loads(params))
    except (json.JSONDecodeError, ValueError) as e:
        raise HTTPException(422, f"invalid params: {e}")

    try:
        res = task.handler(img, values)
        out_img, data = res[0], res[1]
        steps = res[2] if len(res) > 2 else []
    except TaskExecutionError as e:
        raise HTTPException(500, str(e)) from e

    result = {
        "image": _encode_png(out_img) if out_img is not None else None,
        "data": data,
    }
    if steps:
        result["steps"] = [
            {
                "title": s["title"],
                "image": _encode_png(s["image"]),
                "params": s.get("params", {}),
            }
            for s in steps
        ]
    if task.runtime_info is not None:
        runtime_info = task.runtime_info()
        if runtime_info is not None:
            result["runtime"] = runtime_info
    return result


FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount(
        "/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend"
    )
