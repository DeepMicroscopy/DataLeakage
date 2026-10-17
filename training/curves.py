from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from utils.config import config
from utils.logger import logger

TRAIN_LOSS = 'train_loss'
VAL_LOSS = 'val_loss'

PANELS = ((TRAIN_LOSS, 'Training loss'), (VAL_LOSS, 'Validation loss'))

Panels = Sequence[Tuple[str, str]]
FoldCurves = Tuple[str, int, Dict[str, list]]


def _panel_size(columns: int = 2) -> Tuple[float, float]:
    width, height = config.get('plotting.figure_size', [16, 10])
    return float(width), float(height) / 2


def _apply_style(plt):
    style = config.get('plotting.style', '')
    for candidate in (style, f'seaborn-v0_8-{style}'):
        if candidate and candidate in plt.style.available:
            plt.style.use(candidate)
            break
    plt.rcParams['font.size'] = config.get('plotting.font_size', 11)


def _draw(plt, split: str, folds: Sequence[Tuple[int, dict]], title: str, path: Path,
          panels: Panels, ylabel: str, share_y: bool):
    figure, axes = plt.subplots(1, len(panels), figsize=_panel_size(len(panels)), sharey=share_y)
    axes = axes if len(panels) > 1 else [axes]
    colours = plt.rcParams['axes.prop_cycle'].by_key()['color']

    for axis, (key, panel_title) in zip(axes, panels):
        for position, (fold, history) in enumerate(folds):
            values = history.get(key) or []
            axis.plot(range(1, len(values) + 1), values,
                      color=colours[position % len(colours)], label=f'fold {fold}')
        axis.set(xlabel='epoch', ylabel=ylabel, title=panel_title)
        axis.legend(fontsize='small')

    figure.suptitle(f'{title} | {split}')
    figure.tight_layout()
    figure.savefig(path, dpi=config.get('plotting.dpi', 300))
    plt.close(figure)


def write_curves(
        histories: Sequence[FoldCurves],
        out_dir: Path,
        name: str = 'mil_mlp',
        title: Optional[str] = None,
        panels: Panels = PANELS,
        ylabel: str = 'loss',
        suffix: str = 'curves',
        share_y: bool = True
) -> List[Path]:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning('matplotlib is not installed, skipping curves (pip install matplotlib)')
        return []

    by_split: Dict[str, List[Tuple[int, dict]]] = {}
    for split, fold, history in histories:
        if history:
            by_split.setdefault(split, []).append((fold, history))

    _apply_style(plt)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for split, folds in by_split.items():
        path = out_dir / f'{name}_{split}_{suffix}.png'
        _draw(plt, split, sorted(folds), title or name, path, panels, ylabel, share_y)
        written.append(path)
    return written
