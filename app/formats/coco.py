"""COCO format adapter and JSON I/O.

The adapter keeps the non-destructive convention: edits are written next to the
source JSON as ``<source-name>.modified.json`` (e.g. ``train_detection.json`` ->
``train_detection.modified.json``), never over the original. The modified
sibling is preferred on load so each split resumes its own edits. If no source
file exists, a default ``_annotations.coco.modified.json`` is used.

Performance model (so single-image edits/moves stay fast on large datasets):
- ``state.coco_data`` is the authoritative in-memory COCO document, mirrored to
  the image list at load time and then mutated *incrementally* — we never
  rebuild the whole document from scratch on each edit.
- Every mutation **rebinds** the top-level ``images``/``annotations`` lists to
  fresh list objects instead of mutating them in place. This makes the document
  safe to serialize on a worker thread while the event loop keeps editing
  (copy-on-write at the list level).
- Disk writes are compact, atomic (temp file + ``os.replace``), and deferred:
  routes schedule ``flush`` as a background task so the HTTP response returns
  before the write happens. A lock + dirty flags coalesce/serialize writes.
"""

import json
import os
import tempfile
import threading
from pathlib import Path

from app.formats.base import FormatAdapter
from app.geometry import coco_bbox_to_internal, internal_to_coco_bbox
from app.paths import find_coco_file, get_image_dimensions

MODIFIED_FILENAME = "_annotations.coco.modified.json"

# Serializes disk writes across (possibly threadpool-run) background flushes.
_io_lock = threading.Lock()


def _basename(file_name: str) -> str:
    """COCO file_name may be 'images/foo.jpg' or 'foo.jpg' — return basename."""
    return Path(file_name).name


def _modified_name_for(p: Path) -> Path:
    """The '.modified.json' sibling for a given COCO file.

    'train_detection.enriched.json' -> 'train_detection.enriched.modified.json'.
    A path that is already a '*.modified.json' maps to itself (idempotent), so
    reloading the modified file doesn't double-suffix it.
    """
    name = p.name
    if name.endswith(".modified.json"):
        return p
    if name.endswith(".json"):
        return p.with_name(name[:-len(".json")] + ".modified.json")
    return p.with_name(name + ".modified.json")


def _atomic_write_json(path: Path, obj) -> None:
    """Compact, atomic JSON write (temp file in same dir, then os.replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, separators=(",", ":"))
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class CocoAdapter(FormatAdapter):
    # ── loading ────────────────────────────────────────────────────────────

    def load(self, dir_path: Path, image_dir: Path, images: list[str],
             coco_path: str = None) -> None:
        # Resolve the source COCO file (explicit custom path, or auto-detect).
        source = Path(coco_path) if coco_path else find_coco_file(dir_path)

        if source is not None:
            # Edits always go to the '<source>.modified.json' sibling, and we
            # prefer that modified file on load so each train/val/test split
            # resumes its own edits automatically and the source stays known.
            modified = _modified_name_for(source)
            load_path = modified if modified.exists() else source
            self.state.coco_modified_path = modified
        else:
            # No COCO file anywhere to extend — fall back to a default name.
            save_dir = image_dir.parent if image_dir.name == "images" else image_dir
            load_path = None
            self.state.coco_modified_path = save_dir / MODIFIED_FILENAME

        self.state.coco_path = load_path

        if load_path and load_path.exists():
            print(f"Loading COCO annotations from: {load_path}")
            with open(load_path) as f:
                coco_data = json.load(f)
            self.state.coco_data = coco_data

            categories = coco_data.get("categories", [])
            self.state.categories = categories
            cat_map = {c["id"]: c["name"] for c in categories}

            image_lookup = {img["id"]: img for img in coco_data.get("images", [])}
            filename_to_id = {
                _basename(img["file_name"]): img["id"]
                for img in coco_data.get("images", [])
            }
            anns_by_image_id = {}
            for ann in coco_data.get("annotations", []):
                anns_by_image_id.setdefault(ann["image_id"], []).append(ann)

            matched = missed = 0
            for img_name in images:
                img_id = filename_to_id.get(img_name)
                if img_id is None:
                    self.state.annotations[img_name] = []
                    missed += 1
                    continue
                matched += 1
                img_info = image_lookup.get(img_id, {})
                img_w = img_info.get("width", 1920)
                img_h = img_info.get("height", 1080)
                internal_anns = []
                for ann in anns_by_image_id.get(img_id, []):
                    cat_id = ann.get("category_id", 0)
                    box = coco_bbox_to_internal(ann.get("bbox", [0, 0, 0, 0]), img_w, img_h)
                    internal_anns.append({
                        "class_id": cat_id,
                        "label": cat_map.get(cat_id, f"class_{cat_id}"),
                        **box,
                    })
                self.state.annotations[img_name] = internal_anns

            loaded = sum(len(v) for v in self.state.annotations.values())
            print(f"[COCO] matched={matched} missed={missed}; loaded {loaded} annotations")
        else:
            self.state.coco_data = None
            for img_name in images:
                self.state.annotations[img_name] = []

        # Make the in-memory document mirror the on-disk image set exactly, so
        # later edits are pure incremental mutations and the flush is a direct
        # dump (no full rebuild).
        self._mirror_doc_to_image_list()

    # ── document helpers ─────────────────────────────────────────────────────

    def _file_name_for(self, filename: str) -> str:
        if self.state.image_dir is not None and self.state.image_dir.name == "images":
            return f"images/{filename}"
        return filename

    def _ensure_doc(self) -> dict:
        if self.state.coco_data is None:
            self.state.coco_data = {
                "info": {"description": "Auto-Annotator export"},
                "licenses": [],
                "categories": list(self.state.categories),
                "images": [],
                "annotations": [],
            }
        coco = self.state.coco_data
        coco.setdefault("images", [])
        coco.setdefault("annotations", [])
        coco.setdefault("categories", self.state.categories)
        return coco

    def _mirror_doc_to_image_list(self) -> None:
        """Ensure coco_data['images'] matches state.image_list (create missing,
        drop extras), and prune annotations to surviving image ids."""
        coco = self._ensure_doc()
        by_name = {_basename(i["file_name"]): i for i in coco["images"]}
        next_id = max((i["id"] for i in coco["images"]), default=0) + 1

        images = []
        name_to_id = {}
        for nm in self.state.image_list:
            info = by_name.get(nm)
            if info is None:
                # Defer dimension probing. Calling _image_dims here is O(images)
                # per call AND opens the file from disk — catastrophic when the
                # image set barely overlaps the COCO json (e.g. a val-predictions
                # file loaded against a 110k-image train dir: ~100k file opens).
                # width/height stay 0 until the image is first edited, where
                # _dims_for_id resolves and caches the real size on demand.
                info = {"id": next_id, "file_name": self._file_name_for(nm),
                        "width": 0, "height": 0}
                next_id += 1
            images.append(info)
            name_to_id[nm] = info["id"]

        coco["images"] = images  # rebind (copy-on-write)
        valid = set(name_to_id.values())
        coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] in valid]

    def _id_for(self, filename: str):
        for i in self.state.coco_data.get("images", []):
            if _basename(i["file_name"]) == filename:
                return i["id"]
        return None

    def _dims_for_id(self, img_id) -> tuple[int, int]:
        for i in self.state.coco_data["images"]:
            if i["id"] == img_id:
                # Resolve+cache real dimensions lazily (they're left 0 at load to
                # avoid opening every file — see _mirror_doc_to_image_list).
                if not i.get("width") or not i.get("height"):
                    w, h = get_image_dimensions(
                        self.state.image_dir / _basename(i["file_name"]))
                    i["width"], i["height"] = w, h
                return i["width"], i["height"]
        return (1920, 1080)

    def _image_dims(self, filename: str) -> tuple[int, int]:
        """Dimensions for an image, preferring the loaded COCO entry."""
        if self.state.coco_data:
            for img in self.state.coco_data.get("images", []):
                if _basename(img["file_name"]) == filename and img.get("width"):
                    return img["width"], img["height"]
        return get_image_dimensions(self.state.image_dir / filename)

    def _mark_dirty(self) -> None:
        self.state.coco_dirty = True

    def _upsert_image_annotations(self, filename: str) -> None:
        """Replace one image's annotations in coco_data from state.annotations."""
        coco = self._ensure_doc()
        img_id = self._id_for(filename)
        if img_id is None:
            w, h = self._image_dims(filename)
            img_id = max((i["id"] for i in coco["images"]), default=0) + 1
            coco["images"] = coco["images"] + [
                {"id": img_id, "file_name": self._file_name_for(filename),
                 "width": w, "height": h}
            ]
        else:
            w, h = self._dims_for_id(img_id)

        new_anns = [a for a in coco["annotations"] if a["image_id"] != img_id]
        next_ann_id = max((a["id"] for a in coco["annotations"]), default=0) + 1
        for ann in self.state.annotations.get(filename, []):
            bbox, area = internal_to_coco_bbox(ann, w, h)
            new_anns.append({
                "id": next_ann_id, "image_id": img_id,
                "category_id": ann.get("class_id", 0),
                "bbox": bbox, "area": area, "iscrowd": 0,
            })
            next_ann_id += 1
        coco["annotations"] = new_anns  # rebind (copy-on-write)

    def _remove_image_from_coco_data(self, filename: str) -> None:
        coco = self.state.coco_data
        if not coco:
            return
        img_id = self._id_for(filename)
        if img_id is None:
            return
        coco["images"] = [i for i in coco.get("images", []) if i["id"] != img_id]
        coco["annotations"] = [a for a in coco.get("annotations", []) if a["image_id"] != img_id]

    # ── persistence (deferred / coalesced) ────────────────────────────────────

    def _modified_save_path(self) -> Path:
        # Resolved at load time ('<source>.modified.json', or a default).
        return self.state.coco_modified_path

    def flush(self) -> None:
        """Write the source modified file + any staged target files.

        Sync method run as a background task (Starlette runs it in a threadpool,
        so it neither blocks the event loop nor delays the response). Safe to run
        concurrently with event-loop mutations because every mutation rebinds the
        top-level lists rather than mutating them in place.
        """
        state = self.state
        source_path = self._modified_save_path()
        with _io_lock:
            if state.coco_dirty and state.coco_data is not None:
                state.coco_dirty = False
                _atomic_write_json(source_path, state.coco_data)
            if state.coco_target_dirty:
                pending = list(state.coco_target_dirty)
                state.coco_target_dirty.clear()
                for path in pending:
                    doc = state.coco_target_docs.get(path)
                    if doc is not None:
                        _atomic_write_json(Path(path), doc)

    # ── operations ────────────────────────────────────────────────────────────

    def save(self, filename: str) -> None:
        self._upsert_image_annotations(filename)
        self._mark_dirty()

    def delete_image(self, filename: str) -> list[str]:
        deleted = self._delete_image_and_label(filename)
        self._remove_from_state(filename)
        self._remove_image_from_coco_data(filename)
        self._mark_dirty()
        return deleted

    def move_image(self, filename: str, target_dir: Path) -> None:
        # Capture annotations + dimensions before mutating state.
        internal_anns = list(self.state.annotations.get(filename, []))
        img_w, img_h = self._image_dims(filename)

        self._move_image_file(filename, target_dir)

        # Drop from the source dataset (in memory; flush persists it).
        self._remove_from_state(filename)
        self._remove_image_from_coco_data(filename)
        self._mark_dirty()

        # Stage the transfer into the target dataset's (cached) COCO document.
        self._stage_target(Path(target_dir), filename, internal_anns, img_w, img_h)

    def _stage_target(self, target_dir, filename, internal_anns, img_w, img_h):
        existing_file = find_coco_file(target_dir)
        # Extend the target's own source name; default only if it has none.
        target_path = (_modified_name_for(existing_file) if existing_file
                       else target_dir / MODIFIED_FILENAME)
        key = str(target_path)
        docs = self.state.coco_target_docs

        coco = docs.get(key)
        if coco is None:
            if existing_file:
                with open(existing_file) as f:
                    coco = json.load(f)
            else:
                coco = {
                    "info": {"description": "Auto-Annotator export"},
                    "licenses": [],
                    "categories": list(self.state.categories),
                    "images": [],
                    "annotations": [],
                }
            coco.setdefault("images", [])
            coco.setdefault("annotations", [])
            docs[key] = coco

        # Overwrite any existing entry with the same basename.
        existing = next(
            (i for i in coco["images"] if _basename(i["file_name"]) == filename), None
        )
        if existing is not None:
            old_id = existing["id"]
            coco["images"] = [i for i in coco["images"] if i["id"] != old_id]
            coco["annotations"] = [a for a in coco["annotations"] if a["image_id"] != old_id]

        new_image_id = max((i["id"] for i in coco["images"]), default=0) + 1
        coco["images"] = coco["images"] + [
            {"id": new_image_id, "file_name": f"images/{filename}",
             "width": img_w, "height": img_h}
        ]

        next_ann_id = max((a["id"] for a in coco["annotations"]), default=0) + 1
        added = []
        for ann in internal_anns:
            bbox, area = internal_to_coco_bbox(ann, img_w, img_h)
            added.append({
                "id": next_ann_id, "image_id": new_image_id,
                "category_id": ann.get("class_id", 0),
                "bbox": bbox, "area": area, "iscrowd": 0,
            })
            next_ann_id += 1
        coco["annotations"] = coco["annotations"] + added
        self.state.coco_target_dirty.add(key)

    def persist_inference(self, results: dict) -> None:
        cats = list(self.state.categories)
        cat_map = {c["id"]: c["name"] for c in cats}
        known = set(cat_map)
        self._ensure_doc()
        for filename, anns in results.items():
            if not anns:
                continue
            for ann in anns:
                cid = ann.get("class_id", 0)
                if cid not in known:
                    cats.append({"id": cid, "name": f"class_{cid}"})
                    known.add(cid)
                    cat_map[cid] = f"class_{cid}"
                ann["label"] = cat_map.get(cid, ann.get("label", f"class_{cid}"))
            self.state.annotations[filename] = anns
        self.state.categories = cats
        self.state.coco_data["categories"] = cats
        for filename, anns in results.items():
            if anns:
                self._upsert_image_annotations(filename)
        self._mark_dirty()

    def set_categories(self, categories: list[dict]) -> None:
        self.state.categories = categories
        coco = self._ensure_doc()
        coco["categories"] = categories
        self._relabel_annotations()
        self._mark_dirty()
