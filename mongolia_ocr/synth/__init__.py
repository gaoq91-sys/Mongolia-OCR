"""Synthetic Traditional Mongolian old-book & newspaper rendering and degradation engine."""

from .degrade import BookDegradationConfig, BookDegrader
from .renderer import RenderedLine, VerticalLineRenderer, rotate_vertical_to_horizontal_strip
from .writer import PreviewGalleryWriter, WebDatasetShardWriter

__all__ = [
    "BookDegradationConfig",
    "BookDegrader",
    "PreviewGalleryWriter",
    "RenderedLine",
    "VerticalLineRenderer",
    "WebDatasetShardWriter",
    "rotate_vertical_to_horizontal_strip",
]
