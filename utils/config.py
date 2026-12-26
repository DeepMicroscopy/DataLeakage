import copy
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Any, Dict


class Config:
    def __init__(self, config_file: Optional[Path] = None):
        self.project_root = Path(__file__).parent.parent
        self.config_file = config_file or self.project_root / 'config.yaml'
        self._config_data = self._load_yaml()
        self._dataset_root: Optional[Path] = None
        self._output_dir: Optional[Path] = None
        self._data_splits_dir: Optional[Path] = None
        self._cache_dir: Optional[Path] = None
        self._checkpoint_dir: Optional[Path] = None
        self._active_model: Optional[str] = None
        self._study: Optional[str] = None

    def _load_yaml(self) -> dict:
        try:
            import yaml
        except ImportError:
            raise ImportError("PyYAML is required to read the configuration file.")

        if not self.config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {self.config_file}")

        with open(self.config_file, 'r') as f:
            return yaml.safe_load(f) or {}

    def _resolve(self, path: str | Path, create: bool = False) -> Path:
        path = Path(path)

        if not path.is_absolute():
            path = (self.project_root / path).resolve()

        if create:
            path.mkdir(exist_ok=True, parents=True)

        return path

    def get(self, key_path: str, default: Any = None) -> Any:
        keys = key_path.split('.')
        value = self._config_data

        for key in keys:
            if isinstance(value, dict):
                value = value.get(key)
            else:
                return default

        return value if value is not None else default

    @contextmanager
    def overridden(self, values: Dict[str, Any]):
        saved = copy.deepcopy(self._config_data)
        try:
            for key_path, value in values.items():
                *parents, leaf = key_path.split('.')
                node = self._config_data
                for key in parents:
                    node = node.setdefault(key, {})
                node[leaf] = value
            yield self
        finally:
            self._config_data = saved

    def set_active_model(self, model_name: str):
        if model_name not in self._config_data:
            raise ValueError(f"Model '{model_name}' not found in config. ")
        self._active_model = model_name

    @property
    def active_model(self) -> Optional[str]:
        return self._active_model

    @property
    def study(self) -> Optional[str]:
        return self._study

    @study.setter
    def study(self, name: Optional[str]):
        self._study = name or None

    def _in_study(self, path: Path) -> Path:
        if not self._study:
            return path
        path = path / self._study
        path.mkdir(exist_ok=True, parents=True)
        return path

    def _get_model_field(self, field_path: str, default: Any = None) -> Any:
        if not self._active_model:
            raise RuntimeError("No active model set.")
        return self.get(f'{self._active_model}.{field_path}', default)

    @property
    def dataset_root(self) -> Path:
        if self._dataset_root:
            return self._dataset_root

        return self._resolve(self.get('dataset.root', './data'))

    @dataset_root.setter
    def dataset_root(self, path: str | Path):
        self._dataset_root = Path(path) if path else None

    @property
    def output_dir(self) -> Path:
        if self._output_dir:
            return self._in_study(self._output_dir)

        return self._in_study(self._resolve(self.get('output.root', './output'), create=True))

    @output_dir.setter
    def output_dir(self, path: str | Path):
        self._output_dir = Path(path) if path else None

    @property
    def base_splits_dir(self) -> Path:
        if self._data_splits_dir:
            return self._data_splits_dir

        if self._active_model:
            model_splits = self.get(f'{self._active_model}.splits_dir')
            if model_splits:
                return self._resolve(model_splits, create=True)

        return self._resolve(self.get('output.splits', './data_splits'), create=True)

    @property
    def data_splits_dir(self) -> Path:
        return self._in_study(self.base_splits_dir)

    @data_splits_dir.setter
    def data_splits_dir(self, path: str | Path):
        self._data_splits_dir = Path(path) if path else None

    @property
    def cache_dir(self) -> Path:
        if self._cache_dir:
            return self._cache_dir

        return self._resolve(self.get('preprocessing.cache_dir', './cache'), create=True)

    @cache_dir.setter
    def cache_dir(self, path: str | Path):
        self._cache_dir = Path(path) if path else None

    @property
    def study_cache_dir(self) -> Optional[Path]:
        return self._in_study(self.cache_dir) if self._study else None

    @property
    def base_checkpoint_dir(self) -> Path:
        if self._checkpoint_dir:
            return self._checkpoint_dir

        return self._resolve(
            self._get_model_field('trainer.checkpoint_dir', './checkpoints'),
            create=True,
        )

    @property
    def checkpoint_dir(self) -> Path:
        return self._in_study(self.base_checkpoint_dir)

    @checkpoint_dir.setter
    def checkpoint_dir(self, path: str | Path):
        self._checkpoint_dir = Path(path) if path else None

    @property
    def plot_style(self) -> dict:
        return {
            'figure_size': tuple(self.get('plotting.figure_size', [14, 8])),
            'font_size': self.get('plotting.font_size', 11),
            'dpi': self.get('plotting.dpi', 300),
            'style': self.get('plotting.style', 'whitegrid'),
        }

    @property
    def model_config(self) -> dict:
        return self._get_model_field('model', {})

    @property
    def dataloader_config(self) -> dict:
        return {
            'batch_size': self._get_model_field('dataloader.batch_size', 64),
            'num_workers': self._get_model_field('dataloader.num_workers', 0),
            'pin_memory': self._get_model_field('dataloader.pin_memory', False),
            'shuffle': self._get_model_field('dataloader.shuffle', True),
        }

    @property
    def training_config(self) -> dict:
        return {
            'model_name': self._get_model_field('model_name', 'model_v1'),
            'device': self._get_model_field('device', 'cuda'),
            'epochs': self._get_model_field('num_epochs', 50),
            'learning_rate': self._get_model_field('optimizer.lr', 0.001),
            'weight_decay': self._get_model_field('optimizer.weight_decay', 0.0),
            'optimizer_type': self._get_model_field('optimizer.type', 'adam'),
            'scheduler_type': self._get_model_field('scheduler.type', 'reduce_lr_on_plateau'),
            'scheduler_factor': self._get_model_field('scheduler.factor', 0.5),
            'scheduler_patience': self._get_model_field('scheduler.patience', 5),
            'min_lr': self._get_model_field('scheduler.min_lr', 0.00001),
            'gradient_clip_max_norm': self._get_model_field('trainer.gradient_clip_max_norm', 1.0),
            'max_consecutive_nan_batches': self._get_model_field('trainer.max_consecutive_nan_batches', 10),
            'early_stopping_enabled': self._get_model_field('early_stopping.enabled', True),
            'early_stopping_patience': self._get_model_field('early_stopping.patience', 10),
            'early_stopping_warmup': self._get_model_field('early_stopping.warmup_epochs', 3),
            'checkpoint_dir': self.checkpoint_dir,
            'log_interval': self._get_model_field('trainer.log_interval', 100),
            'save_interval': self._get_model_field('trainer.save_interval', 1),
        }


config = Config()
