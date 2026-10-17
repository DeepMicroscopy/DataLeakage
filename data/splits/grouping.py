import random
from collections import Counter, defaultdict
from typing import Dict, List

from data.splits.schemes import GROUP_FIELD


def group_by(slides: List[dict], field: str) -> Dict[str, List[dict]]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for slide in slides:
        groups[slide[field]].append(slide)
    return dict(groups)


def stratified_buckets(
        slides: List[dict],
        unit: str,
        buckets: int,
        stratify_by: str,
        seed: int
) -> Dict[str, int]:
    groups = group_by(slides, GROUP_FIELD[unit])
    if len(groups) < buckets:
        raise ValueError(f"Only {len(groups)} '{unit}' groups available, cannot fill {buckets} buckets")

    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda key: -len(groups[key]))

    per_class = [Counter() for _ in range(buckets)]
    totals = [0] * buckets
    assignment: Dict[str, int] = {}

    for key in keys:
        members = groups[key]
        label = Counter(slide[stratify_by] for slide in members).most_common(1)[0][0]
        target = min(range(buckets), key=lambda i: (per_class[i][label], totals[i], i))
        assignment[key] = target
        per_class[target][label] += len(members)
        totals[target] += len(members)

    return assignment
