"""FastAPI 後端：即時串流、狀態、事件查詢、設定讀寫，並提供編譯後的前端。

啟動（在 server/ 目錄）：
    python -m api            # 讀 config.yaml 的 web.host / web.port
    uvicorn api.main:app     # 或直接用 uvicorn

需要登入：密碼放在 .env 的 WEB_PASSWORD（規格 2.6）。
"""

from __future__ import annotations

import logging
import math
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import anyio
from fastapi import Body, FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from api.auth import COOKIE, SESSION_TTL, Auth
from config import SERVER_DIR, Config, deep_merge
from vision.alerts.telegram_store import LinkError
from vision.events import EventStore
from vision.pipeline import Pipeline
from vision.schedule import validate_schedule

log = logging.getLogger(__name__)
FRONTEND_DIST = SERVER_DIR / "frontend" / "dist"

# 設定頁不能改的區塊（改了也沒意義或有風險）
READONLY_SECTIONS = {"data_dir", "web"}


class LoginBody(BaseModel):
    password: str


def create_app(cfg: Config | None = None, pipeline: Pipeline | None = None, autostart: bool = True,
               password: str | None = None) -> FastAPI:
    """建立 app。測試時可以傳入假的 cfg / pipeline / password，並關掉 autostart。"""
    cfg = cfg or Config()
    auth = Auth(password if password is not None else (Config.secret("WEB_PASSWORD") or ""))
    store = pipeline.store if pipeline else EventStore(cfg.data_dir())
    store.close_dangling()
    pipeline = pipeline or Pipeline(cfg, store)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if autostart and os.environ.get("NO_PIPELINE") != "1":
            pipeline.start()
            pipeline.telegram_bot.start()
        yield
        pipeline.telegram_bot.stop()
        pipeline.stop()
        pipeline.notifier.shutdown()

    app = FastAPI(title="617-wants-you-to-study", lifespan=lifespan)
    app.state.cfg = cfg
    app.state.store = store
    app.state.pipeline = pipeline
    app.middleware("http")(auth.middleware)

    # ---------- 登入 ----------
    @app.get("/api/session")
    def session(request: Request):
        return {"authenticated": auth.is_authenticated(request)}

    @app.post("/api/login")
    def login(body: LoginBody, request: Request):
        ip = request.client.host if request.client else "unknown"
        if auth.locked(ip):
            raise HTTPException(429, "錯誤次數太多，請 10 分鐘後再試")
        if not auth.check_password(ip, body.password):
            raise HTTPException(401, "密碼錯誤")
        resp = JSONResponse({"authenticated": True})
        resp.set_cookie(COOKIE, auth.issue(), max_age=SESSION_TTL, httponly=True, samesite="lax")
        return resp

    @app.post("/api/logout")
    def logout():
        resp = JSONResponse({"authenticated": False})
        resp.delete_cookie(COOKIE)
        return resp

    # ---------- 即時畫面 ----------
    @app.get("/api/stream.mjpg")
    async def stream(request: Request):
        """標註後的 MJPEG 串流，<img src="/api/stream.mjpg"> 就能看。"""
        boundary = "frame"

        async def gen():
            seq = -1
            while not await request.is_disconnected():
                # wait_jpeg 會阻塞，放到 worker thread 裡等，不卡住事件迴圈
                seq, jpg = await anyio.to_thread.run_sync(pipeline.wait_jpeg, seq, 2.0)
                if jpg is None:
                    continue
                yield (
                    f"--{boundary}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode()
                    + jpg + b"\r\n"
                )

        return StreamingResponse(gen(), media_type=f"multipart/x-mixed-replace; boundary={boundary}")

    @app.get("/api/snapshot.jpg")
    def snapshot():
        jpg = pipeline.latest_jpeg()
        if jpg is None:
            raise HTTPException(503, "還沒有畫面")
        return Response(jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/state")
    def state():
        return pipeline.state()

    # ---------- 事件 ----------
    @app.get("/api/events")
    def events(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        behavior: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        false_positive: bool | None = None,
    ):
        total, items = store.list_behaviors(
            limit=limit, offset=offset, behavior=behavior, since=since, until=until, false_positive=false_positive
        )
        return {"total": total, "items": items}

    @app.patch("/api/events/{event_id}/feedback")
    def behavior_feedback(event_id: int, body: BehaviorFeedbackBody):
        updated = store.set_behavior_feedback(
            event_id,
            false_positive=body.false_positive,
            feedback_label=body.feedback_label,
            feedback_note=body.feedback_note,
        )
        if updated is None:
            raise HTTPException(404, "找不到這筆事件")
        return updated

    @app.get("/api/zone-events")
    def zone_events(
        limit: int = Query(50, ge=1, le=500),
        offset: int = Query(0, ge=0),
        since: datetime | None = None,
        intrusion_only: bool = False,
        false_positive: bool | None = None,
    ):
        total, items = store.list_zone_events(
            limit=limit, offset=offset, since=since, intrusion_only=intrusion_only, false_positive=false_positive
        )
        return {"total": total, "items": items}

    @app.patch("/api/zone-events/{event_id}/feedback")
    def zone_feedback(event_id: int, body: ZoneFeedbackBody):
        updated = store.set_zone_feedback(
            event_id,
            false_positive=body.false_positive,
            feedback_note=body.feedback_note,
        )
        if updated is None:
            raise HTTPException(404, "找不到這筆進出紀錄")
        return updated

    # ---------- 場域人數修正 ----------
    @app.get("/api/occupancy/corrections")
    def occupancy_corrections(limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
        total, items = store.list_occupancy_corrections(limit=limit, offset=offset)
        return {"total": total, "items": items}

    @app.post("/api/occupancy/corrections")
    def correct_occupancy(body: OccupancyCorrectionBody):
        return pipeline.correct_occupancy(body.count, body.note)

    @app.post("/api/occupancy/corrections/{correction_id}/undo")
    def undo_occupancy(correction_id: int):
        item = pipeline.undo_occupancy(correction_id)
        if item is None:
            raise HTTPException(409, "只能復原最近一次修正")
        return item

    # ---------- 開門紀錄 ----------
    @app.get("/api/passages")
    def passages(limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0), pending_only: bool = False):
        total, items = store.list_passages(limit=limit, offset=offset, pending_only=pending_only)
        return {"total": total, "items": items, "accuracy": store.passage_accuracy()}

    @app.put("/api/passages/{passage_id}/review")
    def review_passage(passage_id: int, body: PassageReviewBody):
        return _found(pipeline.review_passage(passage_id, body.count_in, body.count_out))

    @app.delete("/api/passages/{passage_id}/review")
    def clear_passage_review(passage_id: int):
        return _found(pipeline.review_passage(passage_id, None, None))

    def _found(item: dict | None) -> dict:
        if item is None:
            raise HTTPException(404, "找不到這筆開門紀錄")
        return item

    @app.get("/api/snapshots/{rel:path}")
    def get_snapshot(rel: str):
        path = store.snapshot_path(rel)
        if path is None:
            raise HTTPException(404, "找不到截圖")
        return FileResponse(path, media_type="image/jpeg")

    # ---------- 人員（人臉歸人） ----------
    faces = pipeline.face_store

    @app.get("/api/faces")
    def list_faces():
        return {"enabled": pipeline.faces.enabled, "items": faces.list_people()}

    @app.get("/api/faces/{person_id}/samples")
    def list_face_samples(person_id: int):
        items = faces.list_samples(person_id)
        if items is None:
            raise HTTPException(404, "找不到這個人")
        return {"person_id": person_id, "items": items}

    @app.post("/api/faces/samples/split")
    def split_face_samples(body: FaceSamplesSplit):
        created, affected = faces.split_samples(body.sample_ids, body.name)
        if created is None:
            raise HTTPException(400, "抽離失敗：請選取有效樣本，且不可把單一人員的全部樣本抽空（全部改名請直接編輯姓名）")
        pipeline.faces.reload(reset_person_ids=affected)
        return {"ok": True, "person": created}

    @app.post("/api/faces/samples/move")
    def move_face_samples(body: FaceSamplesMove):
        moved, affected = faces.move_samples(body.sample_ids, body.target_id)
        if moved == 0:
            raise HTTPException(400, "移轉失敗：請確認目標人員存在，且選取的是其他人員的樣本")
        pipeline.faces.reload(reset_person_ids=affected)
        return {"ok": True, "moved": moved}

    @app.post("/api/faces/samples/delete")
    def delete_face_samples(body: FaceSamplesDelete):
        deleted, affected = faces.delete_samples(body.sample_ids)
        if not deleted:
            raise HTTPException(404, "找不到指定的照片")
        pipeline.faces.reload(reset_person_ids=affected)
        return {"ok": True, "deleted": len(deleted)}

    @app.patch("/api/faces/{person_id}")
    def rename_face(person_id: int, body: FaceRename):
        if not faces.rename(person_id, body.name):
            raise HTTPException(404, "找不到這個人")
        pipeline.faces.reload()
        return {"ok": True}

    @app.put("/api/faces/{person_id}/telegram")
    def set_face_telegram(person_id: int, body: FaceTelegram):
        if all(p["id"] != person_id for p in faces.names()):
            raise HTTPException(404, "找不到這個人")
        try:
            return {"telegram": pipeline.telegram.set_username(person_id, body.username)}
        except LinkError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/faces/merge")
    def merge_faces(body: FaceMerge):
        if not faces.merge(body.target, body.sources):
            raise HTTPException(400, "合併失敗：請確認勾選的人都還在，且至少選兩個人")
        pipeline.faces.reload()
        return {"ok": True}

    @app.delete("/api/faces/{person_id}")
    def delete_face(person_id: int):
        if not faces.delete_person(person_id):
            raise HTTPException(404, "找不到這個人")
        pipeline.faces.reload()
        return {"ok": True}

    @app.delete("/api/faces/samples/{sample_id}")
    def delete_face_sample(sample_id: int):
        deleted, affected = faces.delete_samples([sample_id])
        if not deleted:
            raise HTTPException(404, "找不到這張照片")
        pipeline.faces.reload(reset_person_ids=affected)
        return {"ok": True}

    @app.get("/api/face-images/{rel:path}")
    def face_image(rel: str):
        path = faces.face_path(rel)
        if path is None:
            raise HTTPException(404, "找不到照片")
        return FileResponse(path, media_type="image/jpeg")

    # ---------- Telegram 群組 ----------
    @app.get("/api/telegram/groups")
    def telegram_groups():
        return {"items": pipeline.telegram.groups()}

    @app.patch("/api/telegram/groups/{chat_id}")
    def update_telegram_group(chat_id: int, body: TelegramGroupBody):
        group = pipeline.telegram.update_group(chat_id, enabled=body.enabled, photos=body.photos)
        if group is None:
            raise HTTPException(404, "找不到這個群組")
        return group

    # ---------- 設定 ----------
    @app.get("/api/config")
    def get_config():
        return cfg.as_dict()

    @app.put("/api/config")
    def put_config(patch: dict[str, Any] = Body(...)):
        """部分更新：只送要改的鍵。寫回 config.yaml 並立即套用。"""
        bad = READONLY_SECTIONS & patch.keys()
        if bad:
            raise HTTPException(400, f"這些設定不能從網頁修改：{', '.join(sorted(bad))}")
        old = cfg.as_dict()
        merged = deep_merge(old, patch)
        _validate(patch, merged, old)
        new = cfg.update(patch)
        pipeline.apply_config(old, new)
        return new

    @app.get("/api/health")
    def health():
        summary = pipeline.health.public_summary()
        summary["time"] = time.time()
        return summary

    # ---------- 前端（編譯後的靜態檔） ----------
    if FRONTEND_DIST.exists():
        app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            # 單頁應用：非 API 路徑都回 index.html，讓前端路由處理
            if full_path.startswith("api/"):
                raise HTTPException(404)
            file = (FRONTEND_DIST / full_path).resolve()
            if full_path and file.is_file() and FRONTEND_DIST.resolve() in file.parents:
                return FileResponse(file)
            return FileResponse(FRONTEND_DIST / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def no_frontend():
            return JSONResponse({"message": "前端尚未編譯：cd frontend && npm install && npm run build",
                                 "stream": "/api/stream.mjpg", "docs": "/docs"})

    return app


class FaceRename(BaseModel):
    name: str | None = Field(None, max_length=64)


class FaceTelegram(BaseModel):
    username: str | None = Field(None, max_length=64)


class TelegramGroupBody(BaseModel):
    enabled: bool | None = None
    photos: bool | None = None


class FaceMerge(BaseModel):
    target: int
    sources: list[int] = Field(min_length=1)


class FaceSamplesSplit(BaseModel):
    sample_ids: list[int] = Field(min_length=1)
    name: str | None = Field(None, max_length=64)


class FaceSamplesMove(BaseModel):
    sample_ids: list[int] = Field(min_length=1)
    target_id: int


class FaceSamplesDelete(BaseModel):
    sample_ids: list[int] = Field(min_length=1)


class BehaviorFeedbackBody(BaseModel):
    false_positive: bool
    feedback_label: str | None = Field(None, max_length=32)
    feedback_note: str | None = Field(None, max_length=200)


class ZoneFeedbackBody(BaseModel):
    false_positive: bool
    feedback_note: str | None = Field(None, max_length=200)


class OccupancyCorrectionBody(BaseModel):
    count: int = Field(ge=0, le=999)
    note: str | None = Field(None, max_length=200)


class PassageReviewBody(BaseModel):
    count_in: int = Field(ge=0, le=99)
    count_out: int = Field(ge=0, le=99)


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _require_dict(patch: dict, key: str) -> dict:
    val = patch.get(key)
    if val is None:
        return {}
    if not isinstance(val, dict):
        raise HTTPException(400, f"{key} 必須是物件")
    return val


def _model_dir_changed(section: dict, old: dict | None, key: str) -> bool:
    """設定頁會送回整份設定，model_dir 與現值相同時不算修改。"""
    return "model_dir" in section and section["model_dir"] != ((old or {}).get(key) or {}).get("model_dir")


def _validate(patch: dict, merged: dict | None = None, old: dict | None = None) -> None:
    """擋掉明顯錯誤的值，避免存進去後分析程式出錯。"""
    for key, value in _require_dict(patch, "behaviors").items():
        if value is not None and (not _is_finite_num(value) or value < 0):
            raise HTTPException(400, f"behaviors.{key} 必須是非負數字或 null")
    zones_cfg = _require_dict(patch, "zones")
    entrance = zones_cfg.get("entrance")
    if entrance is not None:
        if not isinstance(entrance, list) or (entrance and len(entrance) < 3):
            raise HTTPException(400, "zones.entrance 需要至少 3 個點，或空陣列表示停用")
        for pt in entrance:
            if not (isinstance(pt, list) and len(pt) == 2 and all(_is_finite_num(v) and 0 <= v <= 1 for v in pt)):
                raise HTTPException(400, "zones.entrance 每個點必須是 [x, y]，且介於 0~1")
    days = zones_cfg.get("passage_photo_days")
    if days is not None and (not isinstance(days, int) or isinstance(days, bool) or days < 0):
        raise HTTPException(400, "zones.passage_photo_days 必須是非負整數或 null")
    analysis = _require_dict(patch, "analysis")
    for key in ("fps", "grace_seconds", "track_lost_seconds"):
        if key in analysis and (not _is_finite_num(analysis[key]) or analysis[key] <= 0):
            raise HTTPException(400, f"analysis.{key} 必須是正數")
    alerts = _require_dict(patch, "alerts")
    for key in ("cooldown_seconds", "stage2_seconds", "repeat_minutes"):
        val = alerts.get(key)
        if val is not None and (not _is_finite_num(val) or val < 0):
            raise HTTPException(400, f"alerts.{key} 必須是非負數字或 null")
    if "require_face" in alerts and not isinstance(alerts["require_face"], bool):
        raise HTTPException(400, "alerts.require_face 必須是布林值")
    if "schedule" in patch:
        err = validate_schedule((merged or patch).get("schedule"))
        if err:
            raise HTTPException(400, err)
    retention = _require_dict(patch, "retention")
    for key in ("snapshot_days", "event_days"):
        val = retention.get(key)
        if val is not None and (not isinstance(val, int) or isinstance(val, bool) or val < 0):
            raise HTTPException(400, f"retention.{key} 必須是非負整數或 null")
    health_cfg = _require_dict(patch, "health")
    if "enabled" in health_cfg and not isinstance(health_cfg["enabled"], bool):
        raise HTTPException(400, "health.enabled 必須是布林值")
    for key in ("check_interval_seconds", "startup_grace_seconds", "stream_stall_seconds", "remind_minutes"):
        if key in health_cfg:
            val = health_cfg[key]
            if not _is_finite_num(val) or val <= 0:
                raise HTTPException(400, f"health.{key} 必須是正數")
    if "min_disk_free_gb" in health_cfg:
        val = health_cfg["min_disk_free_gb"]
        if val is not None and (not _is_finite_num(val) or val < 0):
            raise HTTPException(400, "health.min_disk_free_gb 必須是非負數字或 null")
    faces_cfg = _require_dict(patch, "faces")
    if _model_dir_changed(faces_cfg, old, "faces"):
        raise HTTPException(400, "faces.model_dir 不能從網頁修改")
    if "enabled" in faces_cfg and not isinstance(faces_cfg["enabled"], bool):
        raise HTTPException(400, "faces.enabled 必須是布林值")
    if "recognizer" in faces_cfg and faces_cfg["recognizer"] not in ("arcface_r50", "arcface_mbf", "sface"):
        raise HTTPException(400, "faces.recognizer 必須是 arcface_r50、arcface_mbf 或 sface")
    for key in ("confirm_hits", "max_samples"):
        if key in faces_cfg:
            val = faces_cfg[key]
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise HTTPException(400, f"faces.{key} 必須是正整數")
    for key in (
        "interval_seconds", "resample_seconds", "det_score", "min_face_px", "min_eye_ratio",
        "min_frontal", "min_pitch", "min_quality", "min_sharpness", "match_threshold",
        "centroid_threshold", "match_margin", "confirm_window_seconds", "new_person_threshold",
        "learn_threshold", "learn_centroid_threshold", "learn_min_quality",
        "learn_min_face_px", "learn_min_sharpness",
    ):
        if key in faces_cfg:
            val = faces_cfg[key]
            if not _is_finite_num(val) or val < 0:
                raise HTTPException(400, f"faces.{key} 必須是非負數字")
    door_cfg = _require_dict(patch, "door_api")
    if "report_direction" in door_cfg and not isinstance(door_cfg["report_direction"], bool):
        raise HTTPException(400, "door_api.report_direction 必須是布林值")

    gesture_cfg = _require_dict(patch, "gesture")
    if _model_dir_changed(gesture_cfg, old, "gesture"):
        raise HTTPException(400, "gesture.model_dir 不能從網頁修改")
    for key in ("enabled", "show_skeleton", "require_named_face", "unlock_door"):
        if key in gesture_cfg and not isinstance(gesture_cfg[key], bool):
            raise HTTPException(400, f"gesture.{key} 必須是布林值")
    for key in ("interval_seconds", "cooldown_seconds", "display_seconds"):
        if key in gesture_cfg:
            val = gesture_cfg[key]
            if not _is_finite_num(val) or val <= 0:
                raise HTTPException(400, f"gesture.{key} 必須是正數")
    for key in ("hold_seconds", "palm_score", "hand_conf", "min_wrist_conf"):
        if key in gesture_cfg:
            val = gesture_cfg[key]
            if not _is_finite_num(val) or val < 0:
                raise HTTPException(400, f"gesture.{key} 必須是非負數字")


def _lazy_app():
    """給 `uvicorn api.main:app` 用。"""
    os.chdir(SERVER_DIR)  # 同 __main__：模型權重與相對路徑以 server/ 為基準
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    return create_app()


def __getattr__(name: str):
    # 延遲建立 app：import api.main 本身不會開資料庫或載入模型（測試友善）
    if name == "app":
        global app
        app = _lazy_app()
        return app
    raise AttributeError(name)
