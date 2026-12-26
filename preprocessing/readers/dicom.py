from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image
from wsidicom import WsiDicom

MPP_X = 'dicom.mpp-x'
MPP_Y = 'dicom.mpp-y'
OBJECTIVE_POWER = 'dicom.objective-power'


def _first_item(dataset, keyword: str):
    sequence = getattr(dataset, keyword, None)
    return sequence[0] if sequence else None


def _float(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class DicomSlide:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._wsi = WsiDicom.open(self.path)

        pyramid = self._wsi.pyramid
        levels = list(pyramid.groups)
        if not levels:
            self._wsi.close()
            raise ValueError(f'No VOLUME instances in {self.path}')

        self._indices: List[int] = [level.level for level in levels]
        self._level_dimensions: List[Tuple[int, int]] = [
            (int(level.size.width), int(level.size.height)) for level in levels
        ]
        base_width = self._level_dimensions[0][0]
        self._level_downsamples: List[float] = [
            base_width / width for width, _ in self._level_dimensions
        ]
        self._properties = self._read_properties(levels[0])

    @property
    def dimensions(self) -> Tuple[int, int]:
        return self._level_dimensions[0]

    @property
    def level_dimensions(self) -> List[Tuple[int, int]]:
        return self._level_dimensions

    @property
    def level_downsamples(self) -> List[float]:
        return self._level_downsamples

    @property
    def properties(self) -> Dict[str, Any]:
        return self._properties

    def read_region(self, location: Tuple[int, int], level: int, size: Tuple[int, int]) -> Image.Image:
        downsample = self._level_downsamples[level]
        origin = (int(round(location[0] / downsample)), int(round(location[1] / downsample)))
        return self._wsi.read_region(origin, self._indices[level], (int(size[0]), int(size[1])))

    def close(self):
        self._wsi.close()

    def __enter__(self) -> 'DicomSlide':
        return self

    def __exit__(self, *exc):
        self.close()

    def _read_properties(self, base) -> Dict[str, Any]:
        dataset = base.default_instance.dataset
        props: Dict[str, Any] = {
            'dicom.level-count': len(self._indices),
            'dicom.tile-width': int(base.tile_size.width),
            'dicom.tile-height': int(base.tile_size.height),
            'dicom.image-type': str(base.image_type.value),
        }

        try:
            props[MPP_X] = float(base.mpp.width)
            props[MPP_Y] = float(base.mpp.height)
        except Exception:
            pass

        optical = _first_item(dataset, 'OpticalPathSequence')
        if optical is not None:
            power = _float(getattr(optical, 'ObjectiveLensPower', None))
            if power:
                props[OBJECTIVE_POWER] = power

        for key, keyword in (
                ('dicom.manufacturer', 'Manufacturer'),
                ('dicom.model', 'ManufacturerModelName'),
                ('dicom.software-version', 'SoftwareVersions'),
                ('dicom.container-id', 'ContainerIdentifier'),
                ('dicom.series-uid', 'SeriesInstanceUID')
        ):
            value = getattr(dataset, keyword, None)
            if value:
                props[key] = str(value)

        return props
