from pathlib import Path
from typing import Iterable, Optional, Sequence, Union

from data.utils.cohort import SHEET_SUFFIX, Cohort
from data.utils.cptac_cohort import CptacCohort

AnyCohort = Union[Cohort, CptacCohort]

DICOM_ONLY = (('specimen preparation', 'specimen'), ('tissue type', 'tissue'))


def load_cohort(
        directory: Path | str,
        read_headers: bool = False,
        specimen: Optional[str] = None,
        tissue: Optional[str] = None,
        modalities: Optional[Sequence[str]] = None,
        exclude_cases: Optional[Iterable[str]] = None,
) -> AnyCohort:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f'Cohort directory not found: {directory}')

    if any(p.name.lower().endswith(SHEET_SUFFIX) for p in directory.iterdir() if p.is_file()):
        given = {'specimen': specimen, 'tissue': tissue}
        for label, key in DICOM_ONLY:
            if given[key]:
                raise ValueError(
                    f'{directory.name} is a GDC cohort; {label} is not recorded '
                    f'per slide, so it cannot be filtered on')
        return Cohort(directory)

    return CptacCohort(
        directory, read_headers=read_headers, specimen=specimen,
        tissue=tissue, modalities=modalities,
        exclude_cases=exclude_cases
    )
