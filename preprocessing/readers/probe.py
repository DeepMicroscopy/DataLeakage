from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import pydicom
from pydicom.uid import VLWholeSlideMicroscopyImageStorage
from wsidicom.instance.dataset import WsiDataset

DICOM_SUFFIX = '.dcm'

IMAGE_TYPE_INDEX = 2

COLUMNS = (
    ('instance', 'short_name'),
    ('role', 'role'),
    ('flavour', 'image_type'),
    ('pixels', 'shape'),
    ('tile', 'tile'),
    ('frames', 'frames'),
    ('mpp', 'mpp_text'),
    ('down', 'downsample_text'),
    ('transfer syntax', 'transfer_syntax'),
    ('MB', 'megabytes'),
)

SHORT_NAME_CHARS = 14


@dataclass
class SeriesFile:
    name: str
    sop_class: str
    image_type: str
    width: Optional[int]
    height: Optional[int]
    tile_width: Optional[int]
    tile_height: Optional[int]
    frames: Optional[int]
    mpp: Optional[float]
    downsample: Optional[float]
    transfer_syntax: str
    photometric: str
    bytes: int
    role: str
    supported: bool

    @property
    def short_name(self) -> str:
        stem = Path(self.name).stem
        return stem if len(stem) <= SHORT_NAME_CHARS else f'...{stem[-SHORT_NAME_CHARS:]}'

    @property
    def shape(self) -> str:
        if self.width is None:
            return '-'
        return f'{self.width:,} x {self.height:,}'

    @property
    def tile(self) -> str:
        if self.tile_width is None:
            return '-'
        return f'{self.tile_width} x {self.tile_height}'

    @property
    def mpp_text(self) -> str:
        return f'{self.mpp:.4f}' if self.mpp else '-'

    @property
    def downsample_text(self) -> str:
        return f'{self.downsample:.0f}x' if self.downsample else '-'

    @property
    def megabytes(self) -> float:
        return round(self.bytes / 1024 ** 2, 1)


def _first_item(dataset, keyword: str):
    sequence = getattr(dataset, keyword, None)
    return sequence[0] if sequence else None


def _pixel_spacing_mm(dataset) -> Optional[float]:
    shared = getattr(dataset, 'SharedFunctionalGroupsSequence', None)
    if not shared:
        return None
    measures = getattr(shared[0], 'PixelMeasuresSequence', None)
    if not measures:
        return None
    spacing = getattr(measures[0], 'PixelSpacing', None)
    # PixelSpacing is [row spacing, column spacing]; column spacing is x.
    return float(spacing[1]) if spacing else None


def _int(dataset, keyword: str) -> Optional[int]:
    value = getattr(dataset, keyword, None)
    return int(value) if value is not None else None


def _describe_file(path: Path) -> SeriesFile:
    dataset = pydicom.dcmread(path, stop_before_pixels=True, force=True)

    sop_class = getattr(dataset, 'SOPClassUID', None)
    image_type = ''
    raw_type = getattr(dataset, 'ImageType', None)
    if raw_type is not None and len(raw_type) > IMAGE_TYPE_INDEX:
        image_type = str(raw_type[IMAGE_TYPE_INDEX])

    spacing = _pixel_spacing_mm(dataset)
    transfer = getattr(getattr(dataset, 'file_meta', None), 'TransferSyntaxUID', None)

    return SeriesFile(
        name=path.name,
        sop_class=str(sop_class.name if sop_class else 'unknown'),
        image_type=image_type or '-',
        width=_int(dataset, 'TotalPixelMatrixColumns'),
        height=_int(dataset, 'TotalPixelMatrixRows'),
        tile_width=_int(dataset, 'Columns'),
        tile_height=_int(dataset, 'Rows'),
        frames=_int(dataset, 'NumberOfFrames'),
        mpp=spacing * 1000 if spacing else None,
        downsample=None,
        transfer_syntax=str(transfer.name if transfer else 'unknown'),
        photometric=str(getattr(dataset, 'PhotometricInterpretation', '') or '-'),
        bytes=path.stat().st_size,
        role='',
        supported=(sop_class == VLWholeSlideMicroscopyImageStorage
                   and WsiDataset.is_supported_wsi_dicom(dataset) is not None),
    )


def _assign_roles(described: List[SeriesFile]):
    volumes = sorted(
        (f for f in described if f.supported and f.image_type == 'VOLUME' and f.width),
        key=lambda f: f.width,
        reverse=True,
    )
    base_width = volumes[0].width if volumes else None

    seen: dict = {}
    for item in volumes:
        level = seen.setdefault(item.width, len(seen))
        item.role = f'level {level}'
        item.downsample = base_width / item.width

    for item in described:
        if item.role:
            continue
        if not item.supported:
            item.role = 'ignored'
        else:
            item.role = item.image_type.lower()


def describe_series(series_dir: Path | str) -> List[SeriesFile]:
    series_dir = Path(series_dir)
    paths = sorted(series_dir.glob(f'*{DICOM_SUFFIX}'))
    if not paths:
        raise FileNotFoundError(f'No *{DICOM_SUFFIX} files in {series_dir}')

    described = [_describe_file(path) for path in paths]
    _assign_roles(described)

    order = {'level': 0, 'thumbnail': 1, 'overview': 2, 'label': 3, 'ignored': 5}
    return sorted(
        described,
        key=lambda f: (order.get(f.role.split()[0], 4), -(f.width or 0)),
    )


def format_series(described: List[SeriesFile], title: str = '') -> List[str]:
    cells = [[str(getattr(item, attr)) for _, attr in COLUMNS] for item in described]
    widths = [
        max(len(label), *(len(row[index]) for row in cells)) if cells else len(label)
        for index, (label, _) in enumerate(COLUMNS)
    ]

    def row(values) -> str:
        return '  '.join(f'{value:<{width}}' for value, width in zip(values, widths))

    header = row(label for label, _ in COLUMNS)
    lines = [title, '=' * len(header)] if title else []
    lines += [header, '-' * len(header)]
    lines += [row(values) for values in cells]

    volumes = [f for f in described if f.role.startswith('level')]
    lines += ['', f'{len(volumes)} pyramid level(s), '
                  f'{len(described) - len(volumes)} other file(s)']
    if volumes:
        base = volumes[0]
        lines.append(f'base level: {base.shape} px at {base.mpp_text} um/px ({base.frames or 0:,} frames of {base.tile})')
    return lines

FFPE_TOKENS = ('paraffin', 'ffpe', 'formalin')
FROZEN_TOKENS = ('frozen', 'cryo', 'oct compound', 'optimal cutting')

SPECIMEN_TEXT_KEYWORDS = (
    'SeriesDescription', 'StudyDescription', 'ContainerIdentifier', 'BarcodeValue',
)

NORMAL_TOKENS = ('normal', 'benign', 'adjacent')
TUMOUR_TOKENS = ('tumor', 'tumour', 'carcinoma', 'cancer', 'malignant', 'neoplasm')


@dataclass
class SeriesSummary:
    slide_id: str
    specimen: str
    tissue: str
    modifier: str
    series_description: str
    stains: str
    width: Optional[int]
    height: Optional[int]
    mpp: Optional[float]
    levels: int
    manufacturer: str
    model: str
    n_files: int


def _specimen_text(dataset) -> str:
    parts = [str(getattr(dataset, keyword, '') or '')
             for keyword in SPECIMEN_TEXT_KEYWORDS]

    description = _first_item(dataset, 'SpecimenDescriptionSequence')
    if description is not None:
        parts.append(str(getattr(description, 'SpecimenShortDescription', '') or ''))
        for step in getattr(description, 'SpecimenPreparationSequence', None) or []:
            for item in getattr(step, 'SpecimenPreparationStepContentItemSequence', None) or []:
                parts.append(str(getattr(item, 'TextValue', '') or ''))
                code = _first_item(item, 'ConceptCodeSequence')
                if code is not None:
                    parts.append(str(getattr(code, 'CodeMeaning', '') or ''))

    return ' '.join(parts).lower()


def classify_specimen(dataset) -> str:
    """ffpe | frozen | ambiguous | unknown."""
    text = _specimen_text(dataset)
    ffpe = any(token in text for token in FFPE_TOKENS)
    frozen = any(token in text for token in FROZEN_TOKENS)
    if ffpe and frozen:
        return 'ambiguous'
    if ffpe:
        return 'ffpe'
    if frozen:
        return 'frozen'
    return 'unknown'


def _sequence(dataset, keyword: str) -> list:
    return list(getattr(dataset, keyword, None) or [])


def modifier_meanings(dataset) -> List[str]:
    specimen = _first_item(dataset, 'SpecimenDescriptionSequence')
    anatomic = _first_item(specimen, 'PrimaryAnatomicStructureSequence') if specimen else None
    if anatomic is None:
        return []
    return [str(getattr(item, 'CodeMeaning', '') or '')
            for item in _sequence(anatomic, 'PrimaryAnatomicStructureModifierSequence')]


def stain_meanings(dataset) -> List[str]:
    specimen = _first_item(dataset, 'SpecimenDescriptionSequence')
    stains = []
    for step in _sequence(specimen, 'SpecimenPreparationSequence') if specimen else []:
        for item in _sequence(step, 'SpecimenPreparationStepContentItemSequence'):
            concept = _first_item(item, 'ConceptNameCodeSequence')
            meaning = str(getattr(concept, 'CodeMeaning', '') or '') if concept else ''
            if 'using substance' not in meaning.lower():
                continue
            code = _first_item(item, 'ConceptCodeSequence')
            if code is not None:
                stains.append(str(getattr(code, 'CodeMeaning', '') or ''))
    return stains


def _match_tissue(text: str) -> Optional[str]:
    lowered = text.lower()
    if any(token in lowered for token in NORMAL_TOKENS):
        return 'normal'
    if any(token in lowered for token in TUMOUR_TOKENS):
        return 'tumour'
    return None


def classify_tissue(dataset) -> str:
    """normal | tumour | unknown"""
    for meaning in modifier_meanings(dataset):
        verdict = _match_tissue(meaning)
        if verdict:
            return verdict
    description = str(getattr(dataset, 'SeriesDescription', '') or '')
    return _match_tissue(description) or 'unknown'


def summarise_series(series_dir: Path | str) -> SeriesSummary:
    described = describe_series(series_dir)
    volumes = [item for item in described if item.role.startswith('level')]
    base = volumes[0] if volumes else None

    dataset = pydicom.dcmread(
        Path(series_dir) / (base.name if base else described[0].name),
        stop_before_pixels=True, force=True)

    return SeriesSummary(
        slide_id=str(getattr(dataset, 'ContainerIdentifier', '') or ''),
        specimen=classify_specimen(dataset),
        tissue=classify_tissue(dataset),
        modifier=' / '.join(modifier_meanings(dataset)),
        series_description=str(getattr(dataset, 'SeriesDescription', '') or ''),
        stains=' / '.join(stain_meanings(dataset)),
        width=base.width if base else None,
        height=base.height if base else None,
        mpp=base.mpp if base else None,
        levels=len(volumes),
        manufacturer=str(getattr(dataset, 'Manufacturer', '') or ''),
        model=str(getattr(dataset, 'ManufacturerModelName', '') or ''),
        n_files=len(described),
    )
