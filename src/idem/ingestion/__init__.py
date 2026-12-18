"""Input adapters (one source node per adapter)."""

from idem.ingestion.base import InputAdapter, frame_hash
from idem.ingestion.file_adapter import (
    DroneRecordedAdapter,
    ImageFolderAdapter,
    VideoFileAdapter,
)
from idem.ingestion.synthetic import SyntheticAdapter, synthetic_image

__all__ = [
    "DroneRecordedAdapter",
    "ImageFolderAdapter",
    "InputAdapter",
    "SyntheticAdapter",
    "VideoFileAdapter",
    "frame_hash",
    "synthetic_image",
]
