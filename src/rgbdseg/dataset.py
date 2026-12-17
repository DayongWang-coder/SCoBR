from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import Dataset

from .depth import load_depth_tiff, normalize_depth


def _resolve_reorganized_file(root: Path, relative_name: str) -> Path:
    relative = Path(relative_name)
    direct = root / relative
    if direct.is_file():
        return direct
    for batch_name in ("第一批", "第二批", "第三批"):
        candidate = root / batch_name / relative
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Data file does not exist: {direct}")


class MushroomCocoDataset(Dataset):
    """COCO instance dataset with synchronized RGB and metric depth."""

    def __init__(
        self,
        root: str | Path,
        annotation_file: str | Path,
        input_mode: str = "rgb",
        depth_min_mm: float = 200.0,
        depth_max_mm: float = 1500.0,
        depth_mode: str = "normal",
        training: bool = False,
        require_annotations: bool = True,
    ) -> None:
        if input_mode not in {"rgb", "rgbd"}:
            raise ValueError("input_mode must be 'rgb' or 'rgbd'")
        if depth_mode not in {"normal", "zero", "shuffle"}:
            raise ValueError("depth_mode must be 'normal', 'zero', or 'shuffle'")
        self.root = Path(root)
        self.annotation_file = Path(annotation_file)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Data root does not exist: {self.root}")
        if not self.annotation_file.is_file():
            raise FileNotFoundError(f"Annotation file does not exist: {self.annotation_file}")
        self.coco = COCO(str(self.annotation_file))
        self.ids = sorted(self.coco.getImgIds())
        # Annotation exports predate the later batch-folder cleanup. Resolve the
        # current location once so training remains portable after organization.
        for info in self.coco.imgs.values():
            rgb_path = _resolve_reorganized_file(self.root, info["file_name"])
            info["file_name"] = rgb_path.relative_to(self.root).as_posix()
            if info.get("depth_file"):
                depth_path = _resolve_reorganized_file(self.root, info["depth_file"])
                info["depth_file"] = depth_path.relative_to(self.root).as_posix()
        self.input_mode = input_mode
        self.depth_min_mm = depth_min_mm
        self.depth_max_mm = depth_max_mm
        self.depth_mode = depth_mode
        self.training = training
        if require_annotations and not self.coco.getAnnIds(imgIds=self.ids):
            raise ValueError(
                "The COCO file has no instance masks. Complete annotation before training."
            )

    def __len__(self) -> int:
        return len(self.ids)

    def _resolve_depth_path(self, image_info: dict, rgb_path: Path) -> Path:
        if image_info.get("depth_file"):
            return self.root / image_info["depth_file"]
        for name in ("Depth.tiff", "Depth.tif", "depth.tiff", "depth.tif"):
            candidate = rgb_path.parent / name
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"No depth file for image: {rgb_path}")

    def __getitem__(self, index: int):
        image_id = self.ids[index]
        info = self.coco.loadImgs(image_id)[0]
        rgb_path = self.root / info["file_name"]
        with Image.open(rgb_path) as image:
            rgb = np.array(image.convert("RGB"), dtype=np.float32, copy=True) / 255.0
        image_tensor = torch.from_numpy(rgb).permute(2, 0, 1).contiguous()

        if self.input_mode == "rgbd":
            if self.depth_mode == "zero":
                normalized = np.zeros(rgb.shape[:2], dtype=np.float32)
                valid = np.zeros(rgb.shape[:2], dtype=np.float32)
            else:
                depth_info = info
                depth_rgb_path = rgb_path
                if self.depth_mode == "shuffle":
                    donor_index = (index + max(1, len(self) // 2)) % len(self)
                    donor_id = self.ids[donor_index]
                    depth_info = self.coco.loadImgs(donor_id)[0]
                    depth_rgb_path = self.root / depth_info["file_name"]
                depth_path = self._resolve_depth_path(depth_info, depth_rgb_path)
                depth = load_depth_tiff(depth_path)
                if depth.shape != rgb.shape[:2]:
                    raise ValueError(
                        f"RGB/depth shape mismatch for image {image_id}: "
                        f"{rgb.shape[:2]} vs {depth.shape}"
                    )
                normalized, valid = normalize_depth(
                    depth, min_mm=self.depth_min_mm, max_mm=self.depth_max_mm
                )
            depth_tensor = torch.from_numpy(np.stack([normalized, valid], axis=0))
            image_tensor = torch.cat([image_tensor, depth_tensor], dim=0)

        annotations = self.coco.loadAnns(self.coco.getAnnIds(imgIds=[image_id]))
        masks: list[torch.Tensor] = []
        labels: list[int] = []
        crowds: list[int] = []
        for annotation in annotations:
            mask = self.coco.annToMask(annotation)
            if not np.any(mask):
                continue
            masks.append(torch.as_tensor(mask, dtype=torch.uint8))
            labels.append(int(annotation["category_id"]))
            crowds.append(int(annotation.get("iscrowd", 0)))

        height, width = rgb.shape[:2]
        if masks:
            mask_tensor = torch.stack(masks)
            boxes = _boxes_from_masks(mask_tensor)
        else:
            mask_tensor = torch.zeros((0, height, width), dtype=torch.uint8)
            boxes = torch.zeros((0, 4), dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "masks": mask_tensor,
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.as_tensor(crowds, dtype=torch.int64),
        }
        if self.training and torch.rand(()) < 0.5:
            image_tensor = torch.flip(image_tensor, dims=[2])
            target["masks"] = torch.flip(target["masks"], dims=[2])
            if len(target["boxes"]):
                old_x1 = target["boxes"][:, 0].clone()
                old_x2 = target["boxes"][:, 2].clone()
                target["boxes"][:, 0] = width - old_x2
                target["boxes"][:, 2] = width - old_x1
        return image_tensor, target


def _boxes_from_masks(masks: torch.Tensor) -> torch.Tensor:
    boxes = []
    for mask in masks:
        ys, xs = torch.where(mask > 0)
        boxes.append(
            torch.stack(
                [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            ).to(dtype=torch.float32)
        )
    return torch.stack(boxes) if boxes else torch.zeros((0, 4), dtype=torch.float32)
