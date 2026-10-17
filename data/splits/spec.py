import hashlib
from dataclasses import dataclass
from typing import Iterator, List, Optional, Tuple

from data.splits.schemes import PATIENT, SCHEMES, SLIDE_FIELDS, TILE, Scheme

TEST = 'test'
DEV = 'dev'
TEST_FOLD = -1

ASSIGNMENT_FIELDS = SLIDE_FIELDS + ('bag_id', 'unit', 'role', 'fold')


@dataclass(frozen=True)
class SplitSpec:
    name: str
    split_by: str = PATIENT
    k_folds: int = 5
    seed: int = 42
    stratify_by: str = 'project_id'
    label_by: str = 'project_id'
    test_fraction: float = 0.2
    test_seed: int = 1234
    test_split_by: Optional[str] = None
    min_bag_tiles: int = 64

    def __post_init__(self):
        if self.split_by not in SCHEMES:
            raise ValueError(f"Unknown split_by '{self.split_by}'; expected one of {sorted(SCHEMES)}")
        if self.test_split_by is not None and self.test_split_by not in SCHEMES:
            raise ValueError(
                f"Unknown test_split_by '{self.test_split_by}'; "
                f"expected one of {sorted(SCHEMES)}"
            )
        if self.k_folds < 2:
            raise ValueError(f"k_folds must be >= 2, got {self.k_folds}")
        if not 0.0 <= self.test_fraction < 1.0:
            raise ValueError(f"test_fraction must be in [0, 1), got {self.test_fraction}")
        if self.min_bag_tiles < 1:
            raise ValueError(f"min_bag_tiles must be >= 1, got {self.min_bag_tiles}")
        for field in ('stratify_by', 'label_by'):
            if not getattr(self, field):
                raise ValueError(f"{field} must name a slide field, got {getattr(self, field)!r}")

    @property
    def scheme(self) -> Scheme:
        return SCHEMES[self.split_by]

    @property
    def test_unit(self) -> str:
        return self.test_split_by or self.split_by

    @property
    def test_buckets(self) -> int:
        return round(1 / self.test_fraction) if self.test_fraction else 0

    @property
    def bags_per_slide(self) -> int:
        if self.split_by != TILE:
            return 1
        return self.k_folds + (1 if self.test_fraction else 0)

    def to_dict(self) -> dict:
        return {name: getattr(self, name) for name in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict) -> 'SplitSpec':
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


@dataclass
class SplitPlan:
    spec: SplitSpec
    cohort_name: str
    cohort_hash: str
    rows: List[dict]

    @property
    def test_rows(self) -> List[dict]:
        return [row for row in self.rows if row['role'] == TEST]

    @property
    def dev_rows(self) -> List[dict]:
        return [row for row in self.rows if row['role'] == DEV]

    @property
    def slide_count(self) -> int:
        return len({row['file_id'] for row in self.rows})

    @property
    def bag_count(self) -> int:
        return len({row['bag_id'] for row in self.rows})

    def fold(self, index: int) -> Tuple[List[dict], List[dict]]:
        if not 0 <= index < self.spec.k_folds:
            raise IndexError(f"Fold {index} out of range for k_folds={self.spec.k_folds}")
        dev = self.dev_rows
        return (
            [row for row in dev if row['fold'] != index],
            [row for row in dev if row['fold'] == index]
        )

    def folds(self) -> Iterator[Tuple[int, List[dict], List[dict]]]:
        for index in range(self.spec.k_folds):
            train, val = self.fold(index)
            yield index, train, val

    def verify_cohort(self, cohort_hash: str):
        if cohort_hash != self.cohort_hash:
            raise ValueError(
                f"Split '{self.spec.name}' was built for cohort {self.cohort_hash} "
                f"but the cohort on disk is {cohort_hash}. Rebuild the split.")


def cohort_fingerprint(slides: List[dict]) -> str:
    digest = hashlib.sha256()
    for file_id in sorted(slide['file_id'] for slide in slides):
        digest.update(file_id.encode())
    return digest.hexdigest()[:16]
