from collections import Counter, defaultdict
from typing import List

from data.splits.methods.base import GroupSplit
from data.splits.schemes import PATIENT


class PatientWiseSplit(GroupSplit):
    unit = PATIENT

    def notes(self) -> List[str]:
        notes = []

        labels = defaultdict(set)
        for slide in self.slides:
            labels[slide['case_id']].add(slide[self.spec.stratify_by])
        ambiguous = sorted(case for case, values in labels.items() if len(values) > 1)
        if ambiguous:
            notes.append(
                f"{len(ambiguous):,} patient(s) carry more than one "
                f"{self.spec.stratify_by} value ({', '.join(ambiguous[:3])}"
                f"{'...' if len(ambiguous) > 3 else ''}); stratification uses "
                f"their majority label, but the bag labels stay inconsistent")

        sites = Counter(slide['institution'] for slide in self.slides if slide['institution'])
        if not sites:
            notes.append(
                "this cohort records no submitting institution, so the site leak "
                "this rung leaves open cannot be measured - and institution-wise, "
                "the rung that would close it, cannot be built either")
            return notes

        top = sites.most_common(3)
        share = sum(count for _, count in top) / max(len(self.slides), 1)
        notes.append(
            f"{len(sites):,} institutions remain shared across every boundary; "
            f"the largest 3 hold {share:.0%} of slides "
            f"({', '.join(f'{name} {count:,}' for name, count in top)})")

        return notes
