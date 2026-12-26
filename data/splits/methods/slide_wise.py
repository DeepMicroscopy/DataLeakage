from collections import Counter
from typing import List

from data.splits.methods.base import GroupSplit
from data.splits.schemes import SLIDE


class SlideWiseSplit(GroupSplit):
    unit = SLIDE

    def notes(self) -> List[str]:
        per_case = Counter(slide['case_id'] for slide in self.slides)
        multi = [case for case, count in per_case.items() if count > 1]

        if not multi:
            return ["every patient has exactly one slide, so this rung is identical to patient-wise and adds no leak"]

        crossing = sum(per_case[case] for case in multi)
        return [
            f"{len(multi):,} of {len(per_case):,} patients hold >1 slide "
            f"({crossing:,} slides, up to {max(per_case.values())} per patient); "
            f"these are what leaks past a slide-disjoint boundary"
        ]
