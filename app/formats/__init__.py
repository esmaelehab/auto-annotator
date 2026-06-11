"""Format-adapter factory."""

from app.formats.base import FormatAdapter
from app.formats.coco import CocoAdapter
from app.formats.yolo import YoloAdapter


def get_adapter(state) -> FormatAdapter:
    """Return the adapter for the state's current annotation format."""
    if state.annotation_format == "coco":
        return CocoAdapter(state)
    return YoloAdapter(state)
