"""Verify the retained model, tokenizer, labels and reference files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = PROJECT_ROOT / "model" / "function_category_653"
RETAINED_PREFIXES = ("model/", "labels/")
RETAINED_FILES = {"input_template.csv", "source_final_test_summary.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    manifest = json.loads((PACKAGE_ROOT / "manifest.json").read_text(encoding="utf-8"))
    retained = {
        relative_path: expected_hash
        for relative_path, expected_hash in manifest["files"].items()
        if relative_path.startswith(RETAINED_PREFIXES) or relative_path in RETAINED_FILES
    }
    for relative_path, expected_hash in retained.items():
        path = PACKAGE_ROOT / relative_path
        if not path.is_file() or sha256(path) != expected_hash:
            raise ValueError(f"交付模型校验失败：{relative_path}")
    print(f"交付模型校验通过：{len(retained)} 个关键文件")


if __name__ == "__main__":
    main()
