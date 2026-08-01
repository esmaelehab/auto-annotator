"""Pydantic request models for the API."""

from typing import Literal, Optional

from pydantic import BaseModel


class LoadDirRequest(BaseModel):
    path: str
    # "yolo", "coco", "auto", or None for auto-detect
    annotation_format: Optional[str] = None
    # Optional explicit COCO JSON path (may live outside the image dir).
    # Blank/None -> auto-detect inside the dataset directory.
    coco_path: Optional[str] = None


class InferRequest(BaseModel):
    prompt: str = ""
    batch_size: int = 8
    backend: Literal["yolo", "vlm", "rfdetr"] = "yolo"
    conf_threshold: float = 0.25


class SaveAnnotationsRequest(BaseModel):
    annotations: list[dict]


class SetCategoriesRequest(BaseModel):
    categories: list[dict]


class MoveFileRequest(BaseModel):
    filename: str
    target_dir: str


class SamEmbedRequest(BaseModel):
    filename: str


class SamPointRequest(BaseModel):
    filename: str
    points: list[list[float]]      # normalized [[x, y], ...] in 0-1
    labels: list[int]              # 1 = positive (foreground), 0 = negative
    multimask: Optional[bool] = None
    seq: Optional[int] = None      # client sequence for latest-wins
