from typing import List, Optional, Tuple

from data.splits.grouping import stratified_buckets
from data.splits.schemes import GROUP_FIELD
from data.splits.spec import DEV, TEST, TEST_FOLD, SplitSpec


class SplitMethod:
    unit: str = ''

    def __init__(self, slides: List[dict], spec: SplitSpec):
        self.slides = slides
        self.spec = spec

    def rows(self) -> List[dict]:
        raise NotImplementedError

    def notes(self) -> List[str]:
        return []

    def bag(self, slide: dict, bag_id: str, role: str, fold: int) -> dict:
        return {**slide, 'bag_id': bag_id, 'unit': self.unit, 'role': role, 'fold': fold}


class GroupSplit(SplitMethod):
    def rows(self) -> List[dict]:
        test, dev = self._carve_test()
        field = GROUP_FIELD[self.unit]
        fold_of = stratified_buckets(dev, self.unit, self.spec.k_folds, self.spec.stratify_by, self.spec.seed)

        return (
                [self.bag(slide, slide['file_id'], TEST, TEST_FOLD) for slide in test] +
                [self.bag(slide, slide['file_id'], DEV, fold_of[slide[field]]) for slide in dev]
        )

    def _carve_test(self) -> Tuple[List[dict], List[dict]]:
        if not self.spec.test_fraction:
            return [], list(self.slides)

        buckets = stratified_buckets(
            self.slides,
            self.spec.test_unit,
            self.spec.test_buckets,
            self.spec.stratify_by,
            self.spec.test_seed,
        )
        held_out = {key for key, bucket in buckets.items() if bucket == 0}

        field = GROUP_FIELD[self.spec.test_unit]
        return (
            [slide for slide in self.slides if slide[field] in held_out],
            [slide for slide in self.slides if slide[field] not in held_out],
        )

    def _group_sizes(self, field: Optional[str] = None) -> List[int]:
        from data.splits.grouping import group_by
        groups = group_by(self.slides, field or GROUP_FIELD[self.unit])
        return sorted((len(members) for members in groups.values()), reverse=True)
