"""Local-only, serialized title classification with bounded CUDA OOM retries."""

from __future__ import annotations

import gc
import logging
import math
import threading
import traceback
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import Settings
from .schemas import Candidate, Prediction


logger = logging.getLogger(__name__)
STATUS_ACCEPTED = "\u53ef\u63a5\u53d7"
STATUS_REVIEW = "\u9700\u8981\u4eba\u5de5\u5ba1\u6838"
STATUS_EMPTY = "\u7a7a\u6807\u9898"


class PredictionCancelled(Exception):
    """The caller cancelled a prediction request; no partial results are returned."""


def _check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise PredictionCancelled("Prediction cancelled")


def _is_cuda_oom(error: RuntimeError) -> bool:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    message = str(error).lower()
    return "cuda out of memory" in message or "cuda error: out of memory" in message


def _validate_labels(model: Any) -> tuple[str, ...]:
    config = getattr(model, "config", None)
    mapping = getattr(config, "id2label", None)
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError("id2label must be a nonempty mapping")

    normalized: dict[int, str] = {}
    for key, label in mapping.items():
        if type(key) is int:
            index = key
        elif isinstance(key, str) and key.isascii() and key.isdecimal():
            index = int(key)
            if str(index) != key:
                raise ValueError("id2label keys must be canonical integer IDs")
        else:
            raise ValueError("id2label keys must be integers or integer strings")
        if index in normalized:
            raise ValueError("id2label has duplicate IDs")
        if not isinstance(label, str) or not label.strip():
            raise ValueError("id2label labels must be nonempty strings")
        normalized[index] = label

    count = len(normalized)
    if set(normalized) != set(range(count)):
        raise ValueError("id2label IDs must be contiguous from zero")
    if len(set(normalized.values())) != count:
        raise ValueError("id2label labels must be unique")
    if count < 3:
        raise ValueError("id2label must contain at least three classes for top3")

    labels = tuple(normalized[i] for i in range(count))
    label2id = getattr(config, "label2id", None)
    if label2id is not None:
        if (
            not isinstance(label2id, Mapping)
            or any(type(value) is not int for value in label2id.values())
            or dict(label2id) != {label: i for i, label in enumerate(labels)}
        ):
            raise ValueError("label2id must be the exact inverse of id2label")

    declared_counts = (
        ("config.num_labels", getattr(config, "num_labels", None)),
        ("model.num_labels", getattr(model, "num_labels", None)),
        ("classifier.out_features", getattr(getattr(model, "classifier", None), "out_features", None)),
    )
    for name, declared in declared_counts:
        if declared is not None and (type(declared) is not int or declared != count):
            raise ValueError(f"{name} must match id2label class count {count}")
    return labels


class InferenceService:
    """Load once and serialize requests, including tokenizer access and OOM recovery.

    ``device`` and ``device_name`` are UI strings. ``inference_batch_size`` is
    the current batch limit and remains reduced after an OOM. Inference uses
    FP32, matching the final evaluation. ``softmax_precision`` is ``float32``.
    """

    def __init__(
        self,
        settings: Settings,
        *,
        tokenizer: Any = None,
        model: Any = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.settings = settings
        self.inference_batch_size = settings.inference_batch_size
        self._lock = threading.Lock()
        if tokenizer is None or model is None:
            settings.validate_model_dir()
        self.tokenizer = tokenizer if tokenizer is not None else AutoTokenizer.from_pretrained(
            str(settings.model_dir), local_files_only=True, trust_remote_code=False
        )
        self.model = model if model is not None else AutoModelForSequenceClassification.from_pretrained(
            str(settings.model_dir), local_files_only=True, trust_remote_code=False
        )
        self._labels = _validate_labels(self.model)

        requested = torch.device(device if device is not None else (
            "cuda" if torch.cuda.is_available() else "cpu"
        ))
        if requested.type not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if requested.type == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA unavailable; falling back to CPU")
            requested = torch.device("cpu")
        fallback = False
        startup_oom = False
        device_name = "CPU"
        try:
            if requested.type == "cuda":
                device_name = torch.cuda.get_device_name(requested)
            self.model.float().to(requested)
        except (RuntimeError, AssertionError) as error:
            startup_oom = isinstance(error, RuntimeError) and _is_cuda_oom(error)
            message = str(error).lower()
            unavailable = any(fragment in message for fragment in (
                "cuda error: initialization error", "cuda initialization error",
                "found no nvidia driver", "cuda driver version is insufficient",
                "torch not compiled with cuda enabled", "no cuda gpus are available",
            ))
            if requested.type != "cuda" or not (startup_oom or unavailable):
                raise
            logger.warning("CUDA startup failed; falling back to CPU: %s", error)
            traceback.clear_frames(error.__traceback__)
            error.__traceback__ = None
            fallback = True
        if fallback:
            requested = torch.device("cpu")
            device_name = "CPU"
            self.model.float().to(requested)
            if startup_oom:
                gc.collect()
                torch.cuda.empty_cache()
        self.device = str(requested)
        self.device_name = device_name
        self.precision = "float32"
        self.softmax_precision = "float32"
        self.model.eval()
        logger.info(
            "Inference ready: device=%s (%s), precision=%s, softmax=%s, batch_size=%d",
            self.device, self.device_name, self.precision,
            self.softmax_precision, self.inference_batch_size,
        )

    def predict_titles(
        self,
        titles: list[str],
        *,
        cancelled: Callable[[], bool] | None = None,
    ) -> list[Prediction]:
        """Return one result per unchanged title, or raise PredictionCancelled.

        Cancellation is checked before work, between every actual batch (also
        OOM retries), and before returning. A running forward pass is not
        interrupted. Only whitespace-only titles bypass the model.
        """
        _check_cancelled(cancelled)
        with self._lock:
            _check_cancelled(cancelled)
            titles = list(titles)
            results: dict[int, Prediction] = {}
            pending: list[int] = []
            for index, title in enumerate(titles):
                if not title.strip():
                    results[index] = Prediction(
                        title=title, predicted_label="", confidence=0.0,
                        top3=(), needs_review=True, status=STATUS_EMPTY,
                    )
                else:
                    pending.append(index)

            offset = 0
            while offset < len(pending):
                _check_cancelled(cancelled)
                indices = pending[offset:offset + self.inference_batch_size]
                try:
                    batch = self._predict_batch([titles[index] for index in indices])
                except RuntimeError as error:
                    if not _is_cuda_oom(error):
                        raise
                    oom_message = str(error)
                    # Completed forward frames retain tensors until their traceback dies.
                    traceback.clear_frames(error.__traceback__)
                    error.__traceback__ = None
                else:
                    for index, prediction in zip(indices, batch, strict=True):
                        results[index] = prediction
                    offset += len(indices)
                    continue

                # Outside the except block, the exception and its tensors are released.
                gc.collect()
                torch.cuda.empty_cache()
                previous_size = self.inference_batch_size
                if previous_size <= 8:
                    raise torch.cuda.OutOfMemoryError(
                        f"CUDA out of memory at minimum inference batch_size={previous_size}; "
                        f"free GPU memory or restart the service on CPU. {oom_message}"
                    ) from None
                self.inference_batch_size = max(8, previous_size // 2)
                logger.warning(
                    "CUDA OOM: reducing inference batch_size from %d to %d",
                    previous_size, self.inference_batch_size,
                )

            _check_cancelled(cancelled)
            return [results[index] for index in range(len(titles))]

    def _predict_batch(self, titles: list[str]) -> list[Prediction]:
        # Keep all device tensors in this frame so OOM recovery can release them.
        with torch.inference_mode():
            encoded = self.tokenizer(
                titles, padding=True, truncation=True,
                max_length=self.settings.max_length, return_tensors="pt",
            )
            inputs = {name: tensor.to(self.device) for name, tensor in encoded.items()}
            autocast = torch.autocast("cuda", dtype=torch.float16) if self.precision == "float16" else nullcontext()
            with autocast:
                logits = self.model(**inputs).logits
            if (
                logits.ndim != 2
                or logits.shape[0] != len(titles)
                or logits.shape[1] != len(self._labels)
            ):
                raise ValueError(
                    f"Model logits shape {tuple(logits.shape)} does not match "
                    f"batch/class shape ({len(titles)}, {len(self._labels)})"
                )
            probabilities = torch.softmax(logits.float(), dim=-1)
            values, indices = probabilities.topk(3, dim=-1, largest=True, sorted=True)
            scores = values.cpu().tolist()
            label_ids = indices.cpu().tolist()

        results = []
        for title, row_scores, row_ids in zip(titles, scores, label_ids, strict=True):
            if not all(math.isfinite(score) for score in row_scores):
                raise ValueError("Model softmax probabilities must be finite")
            candidates = tuple(
                Candidate(label=self._labels[index], confidence=score)
                for index, score in zip(row_ids, row_scores, strict=True)
            )
            confidence = candidates[0].confidence
            needs_review = confidence < self.settings.confidence_threshold
            results.append(Prediction(
                title=title,
                predicted_label="" if needs_review else candidates[0].label,
                confidence=confidence,
                top3=candidates,
                needs_review=needs_review,
                status=STATUS_REVIEW if needs_review else STATUS_ACCEPTED,
            ))
        return results
