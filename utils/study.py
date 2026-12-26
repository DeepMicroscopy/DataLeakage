from pathlib import Path

from utils.config import config


def enter_study(name: str) -> str:
    config.study = name
    return name


def isolated(path: Path) -> Path:
    path = Path(path)
    if not config.study:
        raise RuntimeError(f'No study is active; refusing to write {path}')
    if config.study not in path.resolve().parts:
        raise RuntimeError(f'{path} is outside the {config.study!r} study namespace; refusing to write there')
    return path


def refuse_existing(path: Path, what: str) -> Path:
    path = isolated(path)
    if path.exists():
        raise FileExistsError(f'{what} already exists at {path}; delete it by hand to rebuild')
    return path
