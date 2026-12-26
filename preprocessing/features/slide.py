import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from preprocessing.features.augment import Augmentation, tile_rng
from preprocessing.features.encoders import Encoder
from preprocessing.readers import open_slide
from preprocessing.tiling import COORDS

FEATURES = 'features'

GEOMETRY_ATTR = 'patch_size_level0'

CARRIED_ATTRS = (
    'patch_size', 'patch_level', 'patch_size_level0',
    'target_mpp', 'slide_mpp', 'file_id', 'file_name', 'project_id'
)

DTYPES = {'float32': np.float32, 'float16': np.float16}


def read_coords(path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    with h5py.File(path, 'r') as handle:
        dataset = handle[COORDS]
        return dataset[:], dict(dataset.attrs)


def read_patch(
        slide: Any,
        x: int, y: int,
        size_level0: int,
        input_size: int
) -> Image.Image:
    patch = slide.read_region((int(x), int(y)), 0, (size_level0, size_level0))
    patch = patch.convert('RGB')
    if patch.size != (input_size, input_size):
        patch = patch.resize((input_size, input_size), Image.BILINEAR)
    return patch


class PatchDataset(Dataset):
    def __init__(
            self,
            slide_path: Path,
            coords: np.ndarray,
            size_level0: int,
            input_size: int,
            transform,
            augment: Optional[Augmentation] = None,
            augment_seed: int = 0,
    ):
        self.slide_path = Path(slide_path)
        self.coords = coords
        self.size_level0 = size_level0
        self.input_size = input_size
        self.transform = transform
        self.augment = augment
        self.augment_seed = augment_seed
        self._slide: Optional[Any] = None
        self._pid: Optional[int] = None

    @property
    def slide(self) -> Any:
        if self._slide is None or self._pid != os.getpid():
            self._slide = open_slide(self.slide_path)
            self._pid = os.getpid()
        return self._slide

    def __len__(self) -> int:
        return len(self.coords)

    def __getitem__(self, index: int) -> torch.Tensor:
        x, y = self.coords[index]
        patch = read_patch(self.slide, x, y, self.size_level0, self.input_size)
        if self.augment is not None:
            patch = self.augment(patch, tile_rng(self.augment_seed, self.slide_path.name, index))
        return self.transform(patch)


def _write_h5(
        path: Path,
        coords: np.ndarray,
        dim: int,
        dtype: str,
        attrs: Dict[str, Any]
):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = h5py.File(path, 'w')
    features = handle.create_dataset(FEATURES, shape=(len(coords), dim), dtype=DTYPES[dtype])
    handle.create_dataset(COORDS, data=coords, dtype='int64')
    for key, value in attrs.items():
        features.attrs[key] = value
    return handle, features


@torch.inference_mode()
def extract_slide(
        slide_path: Path,
        coords_path: Path,
        out_path: Path,
        encoder: Encoder,
        input_size: int = 224,
        batch_size: int = 256,
        num_workers: int = 8,
        device: str = 'cuda',
        amp: bool = True,
        dtype: str = 'float32',
        extra_attrs: Optional[Dict[str, Any]] = None,
        augment: Optional[Augmentation] = None,
        augment_seed: int = 0,
) -> Dict[str, Any]:
    coords, tiling_attrs = read_coords(coords_path)
    if not len(coords):
        return {'status': 'no_tiles', 'n_patches': 0}

    size_level0 = tiling_attrs.get(GEOMETRY_ATTR)
    if not size_level0:
        return {'status': 'no_geometry', 'n_patches': 0}

    dataset = PatchDataset(
        slide_path, coords, int(size_level0), input_size, encoder.transform,
        augment=augment, augment_seed=augment_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=device.startswith('cuda'),
        shuffle=False,
    )

    attrs = {
        **{key: tiling_attrs[key] for key in CARRIED_ATTRS if key in tiling_attrs},
        'encoder': encoder.name,
        'encoder_weights': encoder.weights,
        'embed_dim': encoder.embed_dim,
        'input_size': input_size,
        'n_patches': int(len(coords)),
        **(extra_attrs or {}),
    }

    device_type = device.split(':')[0]
    use_amp = amp and device_type == 'cuda'

    tmp_path = out_path.with_suffix(out_path.suffix + '.tmp')
    handle, features = _write_h5(tmp_path, coords, encoder.embed_dim, dtype, attrs)
    written = 0
    try:
        try:
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                with torch.autocast(device_type, dtype=torch.float16, enabled=use_amp):
                    embedded = encoder.model(batch)
                embedded = embedded.float().cpu().numpy()
                features[written:written + len(embedded)] = embedded
                written += len(embedded)
        finally:
            handle.close()
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if written != len(coords):
        tmp_path.unlink(missing_ok=True)
        return {'status': 'failed', 'n_patches': 0}

    tmp_path.replace(out_path)
    return {
        'status': 'ok',
        'n_patches': int(len(coords)),
        'embed_dim': encoder.embed_dim,
        'slide_mpp': tiling_attrs.get('slide_mpp', ''),
        'patch_size_level0': int(size_level0),
    }
