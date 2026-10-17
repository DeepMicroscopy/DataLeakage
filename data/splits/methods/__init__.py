from typing import Dict, List, Type

from data.splits.methods.base import GroupSplit, SplitMethod
from data.splits.methods.institution_wise import InstitutionWiseSplit
from data.splits.methods.patient_wise import PatientWiseSplit
from data.splits.methods.slide_wise import SlideWiseSplit
from data.splits.methods.tile_wise import TileWiseSplit, tile_shard
from data.splits.schemes import INSTITUTION, PATIENT, SLIDE, TILE
from data.splits.spec import SplitPlan, SplitSpec, cohort_fingerprint

METHODS: Dict[str, Type[SplitMethod]] = {
    TILE: TileWiseSplit,
    SLIDE: SlideWiseSplit,
    PATIENT: PatientWiseSplit,
    INSTITUTION: InstitutionWiseSplit,
}


def split_method(slides: List[dict], spec: SplitSpec) -> SplitMethod:
    try:
        method = METHODS[spec.split_by]
    except KeyError:
        raise ValueError(
            f"No split method for split_by='{spec.split_by}'; "
            f"expected one of {sorted(METHODS)}") from None
    return method(slides, spec)


class CohortSplitter:
    def __init__(self, slides: List[dict], spec: SplitSpec, cohort_name: str = ''):
        self.slides = slides
        self.spec = spec
        self.cohort_name = cohort_name
        self.method = split_method(slides, spec)

    def build(self) -> SplitPlan:
        rows = self.method.rows()
        rows.sort(key=lambda row: (row['role'], row['fold'], row['case_id'], row['file_name']))
        return SplitPlan(
            spec=self.spec,
            cohort_name=self.cohort_name,
            cohort_hash=cohort_fingerprint(self.slides),
            rows=rows,
        )

    def notes(self) -> List[str]:
        return self.method.notes()


__all__ = [
    'METHODS', 'CohortSplitter', 'split_method',
    'SplitMethod', 'GroupSplit',
    'TileWiseSplit', 'SlideWiseSplit', 'PatientWiseSplit', 'InstitutionWiseSplit',
    'tile_shard',
]
