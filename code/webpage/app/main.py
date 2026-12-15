"""只在本机使用的单条预测与 CSV 任务接口。"""

import logging
import os
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from ipaddress import ip_address
from pathlib import Path

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .batch_jobs import BatchJobManager, JobBusy
from .config import PROJECT_DIR, Settings
from .inference import InferenceService


LOGGER = logging.getLogger(__name__)


class SingleRequest(BaseModel):
    title: str = Field(strict=True, max_length=20000)


def allowed_host(host_header: str | None) -> bool:
    if not host_header:
        return False
    host = host_header.rsplit("@", 1)[-1].split(":", 1)[0].strip("[]").lower()
    if host == "localhost":
        return True
    try:
        address = ip_address(host)
    except ValueError:
        return False
    return address.is_loopback or address.is_private or address.is_link_local


@asynccontextmanager
async def runtime_lock(root):
    """同一任务目录只允许一个服务进程，避免误判另一进程的任务为中断。"""
    root.mkdir(parents=True, exist_ok=True)
    handle = (root / "server.lock").open("a+b")
    locked = False
    try:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except OSError as error:
            raise RuntimeError("这个网页服务已经启动，请打开已有窗口") from error
        yield
    finally:
        if locked and os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        handle.close()


def create_app(settings=None, *, service=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(application):
        async with runtime_lock(settings.runtime_dir.resolve()):
            model = service or await run_in_threadpool(InferenceService, settings)
            manager = BatchJobManager(settings, model)
            application.state.manager = manager
            application.state.model = model
            # 大文件 multipart 临时副本写在 D 盘项目内，避免占满系统盘。
            upload_temp = settings.runtime_dir / "_uploads"
            upload_temp.mkdir(exist_ok=True)
            previous_temp = tempfile.tempdir
            tempfile.tempdir = str(upload_temp.resolve())
            try:
                yield
            finally:
                await run_in_threadpool(manager.shutdown)
                tempfile.tempdir = previous_temp

    application = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    application.mount("/static", StaticFiles(directory=PROJECT_DIR / "static", check_dir=False), name="static")
    templates = Jinja2Templates(directory=PROJECT_DIR / "templates")

    @application.middleware("http")
    async def local_requests(request, call_next):
        if not allowed_host(request.headers.get("host")):
            return JSONResponse({"detail": "只允许本机或局域网地址访问"}, status_code=400)
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if origin and origin != f"http://{request.headers.get('host', '')}":
                return JSONResponse({"detail": "只接受本地网页提交的操作"}, status_code=403)
        if request.method == "POST" and request.url.path == "/api/jobs":
            manager = request.app.state.manager
            if manager.active_job_id:
                return JSONResponse({"detail": "已有批量任务正在处理"}, status_code=409)
            try:
                length = int(request.headers.get("content-length", "0"))
                manager._check_disk(max(length, 0) * 2)
            except (OSError, ValueError):
                return JSONResponse({"detail": "上传空间不足或文件大小无效"}, status_code=507)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; object-src 'none'"
        )
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.exception_handler(JobBusy)
    async def busy_error(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @application.exception_handler(KeyError)
    @application.exception_handler(FileNotFoundError)
    async def missing_error(request, error):
        return JSONResponse({"detail": "任务或结果文件不存在"}, status_code=404)

    @application.exception_handler(ValueError)
    async def value_error(request, error):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @application.exception_handler(RequestValidationError)
    async def validation_error(request, error):
        return JSONResponse({"detail": "请提供有效标题或 CSV 文件（单条标题最多 20000 字）"}, status_code=422)

    @application.exception_handler(OSError)
    async def file_error(request, error):
        LOGGER.exception("File operation failed", exc_info=error)
        return JSONResponse({"detail": "文件读写失败，请检查磁盘空间和文件权限"}, status_code=500)

    @application.exception_handler(Exception)
    async def unexpected_error(request, error):
        LOGGER.exception("Request failed", exc_info=error)
        return JSONResponse({"detail": "处理失败，请查看本地运行日志"}, status_code=500)

    @application.get("/")
    def index(request: Request):
        return templates.TemplateResponse(request=request, name="index.html")

    @application.get("/api/health")
    def health(request: Request):
        model = request.app.state.model
        return dict(model_ready=True, model_name="R-Drop α=1.0 · MacBERT", device=model.device,
                    device_name=model.device_name, threshold=settings.confidence_threshold,
                    active_job_id=request.app.state.manager.active_job_id,
                    inference_batch_size=model.inference_batch_size)

    @application.post("/api/predict")
    def predict(body: SingleRequest, request: Request):
        if not body.title.strip():
            raise ValueError("请输入职位标题")
        return asdict(request.app.state.manager.predict_single(body.title))

    @application.get("/api/jobs")
    def list_jobs(request: Request):
        return {"jobs": request.app.state.manager.list_jobs()}

    @application.post("/api/jobs", status_code=202)
    async def upload_job(request: Request, file: UploadFile = File(...)):
        try:
            job = await run_in_threadpool(request.app.state.manager.submit, file.file, file.filename)
            return {"job_id": job["id"]}
        finally:
            await file.close()

    @application.get("/api/jobs/{job_id}")
    def get_job(job_id: str, request: Request):
        return request.app.state.manager.get_job(job_id)

    @application.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str, request: Request):
        return request.app.state.manager.cancel(job_id)

    @application.get("/api/jobs/{job_id}/download")
    def download_job(job_id: str, request: Request):
        manager = request.app.state.manager
        path = manager.download_path(job_id)
        return FileResponse(path, media_type="text/csv; charset=utf-8",
                            filename=manager.get_job(job_id)["output_name"])

    @application.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str, request: Request):
        request.app.state.manager.delete(job_id)
        return {"deleted": True}

    return application


app = create_app()
