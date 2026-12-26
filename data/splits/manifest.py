import csv
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from data.splits.spec import ASSIGNMENT_FIELDS, SplitPlan, SplitSpec
from data.utils.cohort import write_csv
from utils.config import config

ASSIGNMENTS_CSV = 'assignments.csv'
MANIFEST_JSON = 'manifest.json'


def split_root(out_root: Optional[Path] = None) -> Path:
    return Path(out_root) if out_root else config.data_splits_dir


def split_dir(cohort_name: str, split_name: str,
              out_root: Optional[Path] = None) -> Path:
    return split_root(out_root) / cohort_name / split_name


def write_split(plan: SplitPlan, out_root: Optional[Path] = None) -> Path:
    directory = split_dir(plan.cohort_name, plan.spec.name, out_root)
    directory.mkdir(parents=True, exist_ok=True)

    write_csv(
        directory / ASSIGNMENTS_CSV, ASSIGNMENT_FIELDS,
        [[row[field] for field in ASSIGNMENT_FIELDS] for row in plan.rows]
    )

    manifest = {
        'spec': plan.spec.to_dict(),
        'scheme': {
            'unit': plan.spec.scheme.unit,
            'crosses': list(plan.spec.scheme.crosses),
            'summary': plan.spec.scheme.summary,
        },
        'cohort_name': plan.cohort_name,
        'cohort_hash': plan.cohort_hash,
        'created': datetime.now().isoformat(timespec='seconds'),
        'rows': len(plan.rows),
        'bags': plan.bag_count,
        'slides': plan.slide_count,
    }
    with open(directory / MANIFEST_JSON, 'w', encoding='utf-8') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')

    return directory


def load_split(
        cohort_name: str,
        split_name: str,
        out_root: Optional[Path] = None
) -> SplitPlan:
    directory = split_dir(cohort_name, split_name, out_root)
    manifest_path = directory / MANIFEST_JSON
    assignments_path = directory / ASSIGNMENTS_CSV

    for path in (manifest_path, assignments_path):
        if not path.is_file():
            raise FileNotFoundError(f"No split at {directory} (missing {path.name})")

    with open(manifest_path, encoding='utf-8') as handle:
        manifest = json.load(handle)

    with open(assignments_path, encoding='utf-8', newline='') as handle:
        rows = [{**row, 'fold': int(row['fold'])} for row in csv.DictReader(handle)]

    return SplitPlan(
        spec=SplitSpec.from_dict(manifest['spec']),
        cohort_name=manifest['cohort_name'],
        cohort_hash=manifest['cohort_hash'],
        rows=rows,
    )


def list_splits(cohort_name: str, out_root: Optional[Path] = None) -> List[str]:
    root = split_root(out_root) / cohort_name
    if not root.is_dir():
        return []
    return sorted(path.name for path in root.iterdir() if (path / MANIFEST_JSON).is_file())
