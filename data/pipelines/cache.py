import os
import zipfile
from pathlib import Path

import numpy as np

from utils.logger import logger

UNREADABLE = (zipfile.BadZipFile, EOFError, OSError, ValueError, KeyError)


def save_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.stem}.{os.getpid()}.tmp.npz')
    try:
        np.savez_compressed(temp, **arrays)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def unreadable(path: Path, error: Exception) -> None:
    logger.warning(f'Unreadable cache {path.name} ({type(error).__name__}: {error}); rebuilding it')
    return None
