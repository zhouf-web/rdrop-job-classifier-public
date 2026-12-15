"""磁盘分块任务；只有完整结果才允许下载。"""

import copy
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import csv_io
from .inference import PredictionCancelled


LOGGER = logging.getLogger(__name__)
TERMINAL = {"completed", "cancelled", "failed", "interrupted"}
DISK_RESERVE = 512 * 1024 * 1024


class JobBusy(RuntimeError):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def safe_filename(filename):
    name = str(filename or "input.csv").replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not name.lower().endswith(".csv"):
        raise ValueError("请选择 .csv 文件")
    return name[:140] if len(name) <= 140 else name[:136] + ".csv"


class BatchJobManager:
    def __init__(self, settings, service):
        self.settings = settings
        self.service = service
        self.root = settings.runtime_dir.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # 单条预测与批量接收共用入口锁，避免检查后又被另一请求抢占。
        self._gate = threading.Lock()
        self._active = None
        self._closed = False
        self._events = {}
        self._jobs = {}
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="csv-predict")
        for path in self.root.iterdir():
            if not re.fullmatch(r"[0-9a-f]{32}", path.name):
                continue
            try:
                folder = self._folder(path.name)
                job = json.loads((folder / "status.json").read_text(encoding="utf-8"))
                if job.get("id") != path.name:
                    continue
                self._jobs[path.name] = job
                if job["state"] not in TERMINAL:
                    self._update(path.name, state="interrupted", error="上次程序退出，任务已中断")
            except (OSError, ValueError, KeyError):
                LOGGER.warning("Cannot restore job %s", path.name, exc_info=True)

    def _folder(self, job_id):
        if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id):
            raise ValueError("无效的任务编号")
        path = self.root / job_id
        if path.resolve().parent != self.root or path.is_symlink() or (
            hasattr(path, "is_junction") and path.is_junction()
        ):
            raise ValueError("任务路径不在本地任务目录中")
        return path

    def _file(self, job_id, name):
        folder = self._folder(job_id)
        path = folder / name
        if path.resolve().parent != folder.resolve() or path.is_symlink():
            raise ValueError("任务文件路径无效")
        return path

    def _update(self, job_id, **changes):
        with self._lock:
            job = self._jobs[job_id]
            job.update(changes, updated_at=now())
            temp = self._file(job_id, "status.json.tmp")
            temp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
            os.replace(temp, self._file(job_id, "status.json"))

    def _check_disk(self, required=0):
        if shutil.disk_usage(self.root)[2] < DISK_RESERVE + required:
            raise OSError("磁盘空间不足，请清理旧任务或释放磁盘后重试")

    @property
    def active_job_id(self):
        with self._lock:
            return self._active

    def predict_single(self, title):
        with self._gate:
            if self._closed or self.active_job_id:
                raise JobBusy("批量任务正在处理，请稍后进行单条预测")
            return self.service.predict_titles([title])[0]

    def submit(self, stream, filename):
        filename = safe_filename(filename)
        with self._gate, self._lock:
            if self._closed or self._active:
                raise JobBusy("已有批量任务正在处理")
            self._check_disk()
            job_id = uuid.uuid4().hex
            folder = self._folder(job_id)
            folder.mkdir()
            self._active = job_id
            self._events[job_id] = threading.Event()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._jobs[job_id] = dict(
                id=job_id, filename=filename, state="queued", created_at=now(), updated_at=now(),
                total_rows=0, processed_rows=0, accepted_rows=0, review_rows=0, blank_rows=0,
                rows_per_second=0.0, eta_seconds=None,
                inference_batch_size=self.service.inference_batch_size,
                encoding="", columns=[], preview=[], error="",
                output_name=f"{Path(filename).stem}_职能小类预测_{stamp}.csv",
            )
        try:
            self._update(job_id)
            with self._file(job_id, "input.csv").open("xb") as target:
                while block := stream.read(1024 * 1024):
                    if self._events[job_id].is_set():
                        raise PredictionCancelled()
                    self._check_disk(len(block))
                    target.write(block)
            self._pool.submit(self._run, job_id)
        except Exception:
            with self._lock:
                self._active = None
                self._events.pop(job_id, None)
                self._jobs.pop(job_id, None)
            shutil.rmtree(self._folder(job_id))
            raise
        return self.get_job(job_id)

    def _run(self, job_id):
        cancelled = self._events[job_id].is_set
        try:
            if cancelled():
                raise PredictionCancelled()
            self._update(job_id, state="validating")
            source = self._file(job_id, "input.csv")
            encoding = csv_io.detect_csv_encoding(source, cancelled=cancelled)
            metadata = csv_io.validate_csv(source, encoding, cancelled=cancelled)
            preview = [{key: value[:200] for key, value in row.items()} for row in metadata.preview]
            self._update(job_id, encoding=encoding, columns=metadata.columns, preview=preview)
            total = csv_io.count_csv_rows(source, encoding, cancelled=cancelled)
            if total == 0:
                raise ValueError("CSV 只有表头，没有待预测的数据行")
            self._check_disk(source.stat().st_size * 2 + total * 768)
            if cancelled():
                raise PredictionCancelled()
            self._update(job_id, state="running", total_rows=total)
            processed = accepted = review = blank = 0
            started = time.monotonic()
            # 单次打开保证整个输出只有一个 BOM；每 1024 行落盘并刷新进度。
            with self._file(job_id, "output.partial.csv").open("w", encoding="utf-8-sig", newline="") as output:
                for frame in csv_io.iter_csv_chunks(source, encoding, self.settings.csv_chunk_rows,
                                                    cancelled=cancelled):
                    for offset in range(0, len(frame), 1024):
                        if cancelled():
                            raise PredictionCancelled()
                        block = frame.iloc[offset:offset + 1024]
                        predictions = self.service.predict_titles(block["标题"].tolist(), cancelled=cancelled)
                        self._check_disk()
                        result = csv_io.append_predictions(block, predictions)
                        result.to_csv(output, index=False, header=processed == 0,
                                      lineterminator="\n", float_format="%.6f")
                        output.flush()
                        processed += len(block)
                        review_flags = result["是否需要人工审核"].tolist()
                        for prediction, needs_review in zip(predictions, review_flags, strict=True):
                            if not prediction.title.strip():
                                blank += 1
                            elif needs_review:
                                review += 1
                            else:
                                accepted += 1
                        speed = processed / max(time.monotonic() - started, .001)
                        self._update(job_id, processed_rows=processed, accepted_rows=accepted,
                                     review_rows=review, blank_rows=blank, rows_per_second=speed,
                                     eta_seconds=max(total - processed, 0) / speed,
                                     inference_batch_size=self.service.inference_batch_size)
            if processed != total:
                raise ValueError("输出行数核对未通过，结果未导出")
            # 取消请求和最终发布共用锁，取消后不能再变成已完成。
            with self._lock:
                if cancelled():
                    raise PredictionCancelled()
                os.replace(self._file(job_id, "output.partial.csv"), self._file(job_id, "output.csv"))
                self._file(job_id, "input.csv").unlink()
                self._update(job_id, state="completed", eta_seconds=0.0)
        except (PredictionCancelled, csv_io.CsvCancelled):
            self._update(job_id, state="cancelled", error="任务已取消，未生成正式结果", eta_seconds=None)
        except Exception as error:
            LOGGER.exception("Batch job %s failed", job_id)
            if isinstance(error, (ValueError, OSError)):
                message = str(error) if isinstance(error, ValueError) or "磁盘" in str(error) else "文件读写失败，请检查磁盘空间和文件权限"
            else:
                message = "模型预测失败，请查看本地运行日志"
            self._update(job_id, state="failed", error=message[:600], eta_seconds=None)
        finally:
            with self._lock:
                if self._active == job_id:
                    self._active = None
                self._events.pop(job_id, None)

    def get_job(self, job_id):
        self._folder(job_id)
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError("任务不存在或已清理")
            return copy.deepcopy(self._jobs[job_id])

    def list_jobs(self):
        with self._lock:
            return copy.deepcopy(sorted(self._jobs.values(), key=lambda job: job["created_at"], reverse=True))

    def cancel(self, job_id):
        with self._lock:
            job = self.get_job(job_id)
            if job["state"] not in TERMINAL:
                self._events[job_id].set()
                self._update(job_id, state="cancelling")
            return self.get_job(job_id)

    def download_path(self, job_id):
        if self.get_job(job_id)["state"] != "completed":
            raise ValueError("只有完整处理成功的任务可以下载")
        path = self._file(job_id, "output.csv")
        if not path.is_file():
            raise FileNotFoundError("结果文件已不存在")
        return path

    def delete(self, job_id):
        with self._lock:
            job = self.get_job(job_id)
            if job["state"] not in TERMINAL or self._active == job_id:
                raise JobBusy("请等待任务结束后再清理")
            # 仅删除经过 UUID 与父路径校验的单个任务目录。
            shutil.rmtree(self._folder(job_id))
            del self._jobs[job_id]

    def shutdown(self):
        with self._gate, self._lock:
            self._closed = True
            for event in self._events.values():
                event.set()
        self._pool.shutdown(wait=True)
