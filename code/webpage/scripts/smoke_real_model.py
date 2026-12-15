"""Small real-model check for CUDA/CPU loading and one prediction batch."""

from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from app.config import Settings
from app.inference import InferenceService


def main() -> int:
    service = InferenceService(Settings())
    titles = ["会计", "Java开发工程师", "销售经理", "行政助理", ""]
    results = service.predict_titles(titles)
    payload = {
        "device": service.device,
        "device_name": service.device_name,
        "threshold": service.settings.confidence_threshold,
        "items": [
            {
                "title": item.title,
                "predicted_label": item.predicted_label,
                "confidence": item.confidence,
                "needs_review": item.needs_review,
                "status": item.status,
                "top3": [candidate.__dict__ for candidate in item.top3],
            }
            for item in results
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
