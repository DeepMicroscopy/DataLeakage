from pathlib import Path
from typing import List
from .config import config


class PathManager:

    @staticmethod
    def resolve(path: str | Path) -> Path:
        path = Path(path)
        if not path.is_absolute():
            path = (config.project_root / path).resolve()
        return path

    @staticmethod
    def ensure_dir(path: str | Path) -> Path:
        path = PathManager.resolve(path)
        path.mkdir(exist_ok=True, parents=True)
        return path

    @staticmethod
    def dataset_file(*parts: str) -> Path:
        return config.dataset_root.joinpath(*parts)

    @staticmethod
    def list_dataset_files(pattern: str = '*', recursive: bool = False) -> List[Path]:
        root = config.dataset_root
        return sorted(root.rglob(pattern) if recursive else root.glob(pattern))

    @staticmethod
    def output_file(*parts: str) -> Path:
        path = config.output_dir.joinpath(*parts)
        path.parent.mkdir(exist_ok=True, parents=True)
        return path

    @staticmethod
    def cache_file(*parts: str) -> Path:
        path = config.cache_dir.joinpath(*parts)
        path.parent.mkdir(exist_ok=True, parents=True)
        return path

    @staticmethod
    def split_file(split: str, suffix: str = '.npz') -> Path:
        return config.data_splits_dir / f'{split}{suffix}'

    @staticmethod
    def checkpoint_file(model_name: str, filename: str = 'best_model.ckpt') -> Path:
        path = config.checkpoint_dir / model_name
        path.mkdir(exist_ok=True, parents=True)
        return path / filename
