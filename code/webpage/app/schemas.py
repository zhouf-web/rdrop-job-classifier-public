"""可直接通过 dataclasses.asdict 序列化的预测结果。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    label: str
    confidence: float


@dataclass(frozen=True)
class Prediction:
    title: str
    predicted_label: str
    confidence: float
    top3: tuple[Candidate, ...]
    needs_review: bool
    status: str

    def __post_init__(self) -> None:
        if not isinstance(self.top3, tuple) or not all(
            isinstance(candidate, Candidate) for candidate in self.top3
        ):
            raise TypeError("top3 必须是由 Candidate 组成的不可变 tuple")
        if len(self.top3) == 3:
            return
        if not self.title.strip() and not self.top3:
            return
        raise ValueError("top3 必须恰好包含三条候选；空标题可使用空 tuple")
