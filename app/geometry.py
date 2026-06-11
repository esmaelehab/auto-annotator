"""Pure coordinate conversions shared by the format adapters.

Internal annotation format is normalized-center: x_center, y_center, width,
height all in 0-1. COCO bbox is pixel top-left [x, y, w, h]. YOLO files are
normalized-center, one annotation per line: ``class_id x y w h``.

These helpers have no numpy/cv2 dependency so they are cheap to unit-test.
"""


def coco_bbox_to_internal(bbox, img_w, img_h):
    """COCO pixel [x, y, w, h] -> internal normalized-center dict (rounded 6)."""
    x, y, w, h = bbox
    return {
        "x_center": round((x + w / 2) / img_w, 6),
        "y_center": round((y + h / 2) / img_h, 6),
        "width": round(w / img_w, 6),
        "height": round(h / img_h, 6),
    }


def internal_to_coco_bbox(ann, img_w, img_h):
    """Internal normalized-center ann -> (bbox [x, y, w, h] px, area), rounded 1."""
    w_px = ann["width"] * img_w
    h_px = ann["height"] * img_h
    x_px = (ann["x_center"] - ann["width"] / 2) * img_w
    y_px = (ann["y_center"] - ann["height"] / 2) * img_h
    bbox = [round(x_px, 1), round(y_px, 1), round(w_px, 1), round(h_px, 1)]
    area = round(w_px * h_px, 1)
    return bbox, area


def yolo_line_to_internal(parts, cat_map=None):
    """Parse a split YOLO line (>=5 tokens) into an internal annotation dict."""
    cat_map = cat_map or {}
    class_id = int(parts[0])
    return {
        "class_id": class_id,
        "label": cat_map.get(class_id, f"class_{class_id}"),
        "x_center": float(parts[1]),
        "y_center": float(parts[2]),
        "width": float(parts[3]),
        "height": float(parts[4]),
    }


def internal_to_yolo_line(ann):
    """Internal annotation dict -> a YOLO file line (no trailing newline)."""
    return (
        f"{ann.get('class_id', 0)} "
        f"{ann['x_center']:.6f} "
        f"{ann['y_center']:.6f} "
        f"{ann['width']:.6f} "
        f"{ann['height']:.6f}"
    )
