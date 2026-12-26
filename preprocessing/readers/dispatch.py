from pathlib import Path
from typing import Any

DICOM_SUFFIX = '.dcm'


def is_dicom_series(path: Path | str) -> bool:
    path = Path(path)
    return path.is_dir() and any(path.glob(f'*{DICOM_SUFFIX}'))


def slide_exists(path: Path | str) -> bool:
    path = Path(path)
    return is_dicom_series(path) or path.is_file()


def open_slide(path: Path | str) -> Any:
    path = Path(path)
    if is_dicom_series(path):
        from preprocessing.readers.dicom import DicomSlide
        return DicomSlide(path)

    import tiffslide
    return tiffslide.TiffSlide(str(path))
