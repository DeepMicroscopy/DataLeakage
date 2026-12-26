from collections import Counter, defaultdict
from typing import List

from data.splits.methods.base import GroupSplit
from data.splits.schemes import INSTITUTION


class InstitutionWiseSplit(GroupSplit):
    unit = INSTITUTION

    def notes(self) -> List[str]:
        notes = []

        unresolved = {
            slide['institution'] for slide in self.slides
            if slide['institution'].startswith('TSS-')
        }

        if unresolved:
            notes.append(
                f"{len(unresolved):,} TSS code(s) did not resolve to an institution "
                f"name ({', '.join(sorted(unresolved)[:5])}"
                f"{'...' if len(unresolved) > 5 else ''}); each stays its own group, "
                f"so a hospital split across two study codes still crosses the boundary")

        labels = defaultdict(Counter)
        for slide in self.slides:
            labels[slide['institution']][slide[self.spec.stratify_by]] += 1
        pure = [site for site, counts in labels.items() if len(counts) == 1]
        if pure:
            pure_slides = sum(sum(labels[site].values()) for site in pure)
            notes.append(
                f"{len(pure):,} of {len(labels):,} institutions are single-class "
                f"({pure_slides:,} slides, {pure_slides / max(len(self.slides), 1):.0%} "
                f"of the cohort); holding one out removes a class from that fold entirely")

        sizes = self._group_sizes()
        needed = max(self.spec.k_folds, self.spec.test_buckets)
        notes.append(
            f"{len(sizes):,} institutions to fill {needed} buckets; "
            f"largest holds {sizes[0]:,} slides ({sizes[0] / max(len(self.slides), 1):.0%}), "
            f"smallest {sizes[-1]:,}"
        )

        return notes
