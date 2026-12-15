"""严格、流式的 CSV 读取与预测结果拼接。"""

from __future__ import annotations

import codecs
import csv
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TextIO

import pandas as pd

from app.schemas import Candidate, Prediction


PathInput = str | PathLike[str]
CancelCallback = Callable[[], bool]
OUTPUT_COLUMNS = (
    "预测职能小类",
    "预测置信度",
    "Top3职能小类",
    "是否需要人工审核",
    "预测状态",
)
_READ_BYTES = 65536
SOURCE_LABEL_COLUMN = "职能小类"
LABEL_MISMATCH_STATUS = "原职能小类不一致"


class CsvValidationError(ValueError):
    """编码、表头或记录不满足无损读取要求。"""


class CsvCancelled(Exception):
    """调用方请求取消 CSV 操作。"""


@dataclass(frozen=True)
class CsvMetadata:
    columns: list[str]
    preview: list[dict[str, str]]


def _check_cancelled(cancelled: CancelCallback | None) -> None:
    if cancelled is not None and cancelled():
        raise CsvCancelled("CSV 操作已取消")


def detect_csv_encoding(
    path: PathInput, *, cancelled: CancelCallback | None = None
) -> str:
    _check_cancelled(cancelled)
    with Path(path).open("rb") as stream:
        block = stream.read(_READ_BYTES)
        if block.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE,
                             codecs.BOM_UTF32_LE, codecs.BOM_UTF32_BE)):
            raise CsvValidationError("不支持 UTF-16/UTF-32 编码，请使用 UTF-8 或 GB18030")
        has_bom = block.startswith(codecs.BOM_UTF8)
        encodings = ("utf-8-sig",) if has_bom else ("utf-8", "gb18030")
        decoders = {name: codecs.getincrementaldecoder(name)(errors="strict")
                    for name in encodings}
        while True:
            _check_cancelled(cancelled)
            # NUL 常见于无 BOM 的 UTF-16/32；不能当作普通 CSV 静默接收。
            if b"\x00" in block:
                raise CsvValidationError("CSV 编码包含 NUL，疑似 UTF-16/UTF-32 或二进制文件")
            for name, decoder in list(decoders.items()):
                try:
                    # 增量解码保留跨块字节，EOF 必须检查未完成的字符。
                    decoder.decode(block, final=not block)
                except UnicodeDecodeError:
                    del decoders[name]
            if not decoders:
                kind = "UTF-8 BOM 文件的 UTF-8" if has_bom else "UTF-8/GB18030"
                raise CsvValidationError(f"CSV 编码校验失败：不是完整有效的 {kind} 编码")
            if not block:
                return next(iter(decoders))
            block = stream.read(_READ_BYTES)


def _csv_encoding(encoding: str) -> str:
    try:
        name = codecs.lookup(encoding).name
    except LookupError as error:
        raise CsvValidationError(f"未知 CSV 编码：{encoding!r}") from error
    if name not in {"utf-8", "utf-8-sig", "gb18030"}:
        raise CsvValidationError(f"不支持 CSV 编码：{encoding!r}")
    return "utf-8-sig" if name == "utf-8" else name


def _validate_columns(columns: list[str]) -> None:
    details = f"；实际列名：{columns!r}"
    if not columns:
        raise CsvValidationError("CSV 为空或缺少表头" + details)
    duplicates = [name for name, count in Counter(columns).items() if count > 1]
    if duplicates:
        raise CsvValidationError(f"CSV 有重复列：{duplicates!r}" + details)
    conflicts = [name for name in columns if name in OUTPUT_COLUMNS]
    if conflicts:
        raise CsvValidationError(f"CSV 列与输出保留列冲突：{conflicts!r}" + details)
    if "标题" not in columns:
        raise CsvValidationError("CSV 缺少必需的“标题”列" + details)


def _allow_long_fields() -> None:
    # csv 默认限制仅 128 KiB；只提高全局上限，避免并发读取时恢复旧值。
    limit = sys.maxsize
    while limit > csv.field_size_limit():
        try:
            csv.field_size_limit(limit)
            break
        except OverflowError:
            limit //= 10


def _physical_lines(
    stream: TextIO, cancelled: CancelCallback | None
) -> Iterator[str]:
    quote_state = "start"
    while True:
        _check_cancelled(cancelled)
        line = stream.readline()
        if not line:
            return
        if "\x00" in line:
            raise csv.Error("记录包含 NUL，疑似编码错误或二进制内容")
        # strict=True 仍接受未引用字段中的裸引号，补查位置但不改写原文。
        if quote_state != "start" or '"' in line:
            for char in line:
                if quote_state == "quoted":
                    if char == '"':
                        quote_state = "closed"
                elif char in ",\r\n":
                    quote_state = "start"
                elif char == '"':
                    if quote_state == "unquoted":
                        raise csv.Error("未引用字段中包含未转义的双引号")
                    quote_state = "quoted"
                elif quote_state == "closed":
                    raise csv.Error("闭合双引号后出现非分隔符")
                else:
                    quote_state = "unquoted"
        yield line


def _records(
    path: PathInput, encoding: str, cancelled: CancelCallback | None
) -> Iterator[list[str]]:
    _check_cancelled(cancelled)
    encoding = _csv_encoding(encoding)
    _allow_long_fields()
    columns: list[str] = []
    logical_row = 1
    with Path(path).open("r", encoding=encoding, errors="strict", newline="") as stream:
        reader = csv.reader(_physical_lines(stream, cancelled), strict=True)
        try:
            columns = next(reader, [])
            _validate_columns(columns)
            yield columns
            while True:
                _check_cancelled(cancelled)
                logical_row += 1
                row = next(reader, None)
                if row is None:
                    return
                # 空物理行也是一条全空记录，不能沿用 pandas 的默认跳过行为。
                if row == []:
                    row = [""] * len(columns)
                if len(row) != len(columns):
                    raise CsvValidationError(
                        f"CSV 第 {logical_row} 条逻辑记录列数错误："
                        f"期望 {len(columns)} 列，实际 {len(row)} 列"
                        f"；实际列名：{columns!r}"
                    )
                yield row
        except (csv.Error, UnicodeError) as error:
            raise CsvValidationError(
                f"CSV 第 {logical_row} 条逻辑记录损坏"
                f"（物理行 {reader.line_num}，编码 {encoding}）：{error}"
                f"；实际列名：{columns!r}"
            ) from error


def validate_csv(
    path: PathInput, encoding: str, *, cancelled: CancelCallback | None = None
) -> CsvMetadata:
    with closing(_records(path, encoding, cancelled)) as records:
        columns = next(records)
        preview = []
        # 只保留五条预览，但完整扫描，避免预览之后的坏行漏检。
        for row in records:
            if len(preview) < 5:
                preview.append(dict(zip(columns, row)))
    return CsvMetadata(columns=columns, preview=preview)


def count_csv_rows(
    path: PathInput, encoding: str, *, cancelled: CancelCallback | None = None
) -> int:
    with closing(_records(path, encoding, cancelled)) as records:
        next(records)
        return sum(1 for _ in records)


def iter_csv_chunks(
    path: PathInput,
    encoding: str,
    chunk_rows: int = 50000,
    *,
    cancelled: CancelCallback | None = None,
) -> Iterator[pd.DataFrame]:
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError("chunk_rows 必须是正整数")
    with closing(_records(path, encoding, cancelled)) as records:
        columns = next(records)
        rows = []
        for row in records:
            rows.append(row)
            if len(rows) == chunk_rows:
                _check_cancelled(cancelled)
                frame = pd.DataFrame(rows, columns=columns, dtype=object)
                rows = []
                yield frame
        if rows:
            _check_cancelled(cancelled)
            yield pd.DataFrame(rows, columns=columns, dtype=object)


def format_top3(top3: Sequence[Candidate]) -> str:
    return ";".join(f"{candidate.label}|{candidate.confidence:.6f}" for candidate in top3)


def source_label_mismatch(source_label: object, predicted_label: str) -> bool:
    if SOURCE_LABEL_COLUMN == "":
        return False
    source = "" if source_label is None else str(source_label).strip()
    predicted = "" if predicted_label is None else str(predicted_label).strip()
    return bool(source and predicted and source != predicted)


def append_predictions(
    frame: pd.DataFrame, predictions: Sequence[Prediction]
) -> pd.DataFrame:
    _validate_columns(frame.columns.tolist())
    if len(frame) != len(predictions):
        raise CsvValidationError(
            f"预测数量与输入行数不一致：输入 {len(frame)} 行，预测 {len(predictions)} 条"
        )
    # 先逐行核对原始标题，不去空格或排序，避免将预测写到其他记录上。
    for position, (title, prediction) in enumerate(zip(frame["标题"], predictions), 1):
        if title != prediction.title:
            raise CsvValidationError(f"第 {position} 行预测标题与输入标题不一致")
    result = frame.copy(deep=True)
    # 使用位置列表赋值，避免重复索引引起标签对齐和错位。
    result[OUTPUT_COLUMNS[0]] = [prediction.predicted_label for prediction in predictions]
    result[OUTPUT_COLUMNS[1]] = [prediction.confidence for prediction in predictions]
    result[OUTPUT_COLUMNS[2]] = [format_top3(prediction.top3) for prediction in predictions]
    if SOURCE_LABEL_COLUMN in frame.columns:
        mismatches = [
            source_label_mismatch(source_label, prediction.predicted_label)
            for source_label, prediction in zip(frame[SOURCE_LABEL_COLUMN], predictions)
        ]
    else:
        mismatches = [False] * len(predictions)
    result[OUTPUT_COLUMNS[3]] = [
        prediction.needs_review or mismatch
        for prediction, mismatch in zip(predictions, mismatches)
    ]
    result[OUTPUT_COLUMNS[4]] = [
        LABEL_MISMATCH_STATUS if mismatch and not prediction.needs_review else prediction.status
        for prediction, mismatch in zip(predictions, mismatches)
    ]
    return result
