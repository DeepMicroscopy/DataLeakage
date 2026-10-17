from dataclasses import dataclass

from utils.config import config


LATEST_CKPT = 'latest.ckpt'
EPOCH_CKPT = 'epoch_{}.ckpt'
MODES = ('max', 'min')


@dataclass(frozen=True)
class CheckpointPolicy:
    monitor: str = 'auroc'
    mode: str = 'max'
    save_best: bool = True
    save_last: bool = True
    save_interval: int = 1
    keep_last_n: int = 3

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.save_interval < 0: raise ValueError('save_interval must be >= 0')
        if self.keep_last_n < 0: raise ValueError('keep_last_n must be >= 0')

    @classmethod
    def from_config(cls) -> 'CheckpointPolicy':
        get = lambda key, default: config.get(f'mil_mlp.checkpointing.{key}', default)
        return cls(
            monitor=get('monitor', 'auroc'),
            mode=get('mode', 'max'),
            save_best=get('save_best', True),
            save_last=get('save_last', True),
            save_interval=get('save_interval', 1),
            keep_last_n=get('keep_last_n', 3),
        )

    @property
    def worst(self) -> float:
        return float('-inf') if self.mode == 'max' else float('inf')

    def is_better(self, value: float, best: float) -> bool:
        if value != value:
            return False
        return value > best if self.mode == 'max' else value < best

    def as_loss(self, value: float) -> float:
        if value != value:
            return float('inf')
        return -value if self.mode == 'max' else value
