"""应用配置与本地模型检查。"""

import json
from dataclasses import dataclass
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = PROJECT_DIR.parents[1] / "model" / "function_category_653" / "model"


@dataclass(frozen=True)
class Settings:
    model_dir: Path = DEFAULT_MODEL_DIR
    runtime_dir: Path = PROJECT_DIR / "runtime" / "jobs"
    confidence_threshold: float = 0.60
    max_length: int = 64
    csv_chunk_rows: int = 50000
    inference_batch_size: int = 64
    host: str = "0.0.0.0"
    port: int = 8000

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_dir", Path(self.model_dir))
        object.__setattr__(self, "runtime_dir", Path(self.runtime_dir))
        threshold = self.confidence_threshold
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0 <= threshold <= 1
        ):
            raise ValueError("confidence_threshold 必须是 0 到 1 之间的有限数值")
        for name in ("max_length", "csv_chunk_rows", "inference_batch_size", "port"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} 必须是正整数")
        if self.port > 65535:
            raise ValueError("port 必须在 1 到 65535 之间")
        if self.host not in {"127.0.0.1", "0.0.0.0"}:
            raise ValueError("host 仅允许 127.0.0.1 或 0.0.0.0")

    def validate_model_dir(self) -> None:
        root = self.model_dir.resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"模型目录不存在：{root}")
        if not (root / "config.json").is_file():
            raise FileNotFoundError(f"缺少 config.json：{root}")
        if not any((root / name).is_file() for name in ("tokenizer.json", "vocab.txt")):
            raise FileNotFoundError(f"缺少 tokenizer.json 或 vocab.txt：{root}")
        weights = list(root.glob("*.safetensors")) + list(root.glob("pytorch_model*.bin"))
        if not weights or any(path.stat().st_size == 0 for path in weights):
            raise FileNotFoundError(f"模型权重缺失或为空：{root}")
        # 分片模型必须完整，不能仅凭找到一片就判定可加载。
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = root / index_name
            if index.is_file():
                mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                for name in set(mapping.values()):
                    shard = (root / name).resolve()
                    if not shard.is_relative_to(root) or not shard.is_file():
                        raise FileNotFoundError(f"模型权重分片缺失：{name}")
