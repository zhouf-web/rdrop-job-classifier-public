"""Run frozen R-Drop α=1.0 Top-1 inference on a CSV containing a 标题 column."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "model" / "function_category_653" / "model"
LABELS_DIR = PROJECT_ROOT / "model" / "function_category_653" / "labels"


def format_predictions(rows, predicted_ids, confidences, id2label, threshold=0.60):
    return [
        {
            "标题": row["标题"],
            "预测职能小类": id2label[int(predicted_id)],
            "置信度": f"{float(confidence):.8f}",
            "是否接受": "是" if float(confidence) >= threshold else "否",
        }
        for row, predicted_id, confidence in zip(rows, predicted_ids, confidences)
    ]


def read_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or "标题" not in reader.fieldnames:
            raise ValueError("输入 CSV 必须包含“标题”列")
        rows = [{"标题": (row.get("标题") or "").strip()} for row in reader]
    rows = [row for row in rows if row["标题"]]
    if not rows:
        raise ValueError("输入文件没有非空标题")
    return rows


def infer(rows, batch_size=64, max_length=64):
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("此交付模型要求 CUDA GPU")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True).cuda().eval()
    predicted_ids, confidences = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            titles = [row["标题"] for row in rows[start:start + batch_size]]
            batch = tokenizer(titles, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            logits = model(**{name: value.cuda() for name, value in batch.items()}).logits.float()
            probabilities = torch.softmax(logits, dim=1)
            confidence, predicted_id = probabilities.max(dim=1)
            predicted_ids.extend(predicted_id.cpu().tolist())
            confidences.extend(confidence.cpu().tolist())
    del model
    torch.cuda.empty_cache()
    return np.asarray(predicted_ids), np.asarray(confidences)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threshold", type=float, default=0.60)
    args = parser.parse_args()
    if args.batch_size <= 0 or not 0 <= args.threshold <= 1:
        raise ValueError("batch-size 必须为正数，threshold 必须在 0 到 1 之间")
    id2label = {int(key): value for key, value in json.loads((LABELS_DIR / "id2label.json").read_text(encoding="utf-8")).items()}
    if len(id2label) != 653 or set(id2label) != set(range(653)):
        raise ValueError("交付包必须包含完整的 653 类标签映射")
    rows = read_rows(args.input_csv)
    predicted_ids, confidences = infer(rows, args.batch_size)
    result = format_predictions(rows, predicted_ids, confidences, id2label, args.threshold)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["标题", "预测职能小类", "置信度", "是否接受"])
        writer.writeheader(); writer.writerows(result)
    print(f"已输出 {len(result)} 条预测：{args.output_csv}")


if __name__ == "__main__":
    main()
