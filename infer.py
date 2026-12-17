"""Segment and grade visible mushroom caps from a paired RGB-D capture."""
import argparse
import hashlib
import io
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models.detection.transform import resize_boxes

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from idea_validation.dual_context_consensus_depth import DualContextConsensusDepth
from idea_validation.grade_instance_features_20261025 import describe
from mushroom_paper.runtime import encode
from rgbdseg.depth import load_depth_tiff, normalize_depth
from rgbdseg.models import build_model

CONFIG = json.loads((ROOT / "model_config.json").read_text(encoding="utf8"))


def verify_weights():
    manifest = json.loads((ROOT / "weights_manifest.json").read_text(encoding="utf8"))
    for name, record in manifest.items():
        path = ROOT / name
        if not path.is_file() or path.stat().st_size != record["bytes"]:
            raise ValueError(f"Missing or incomplete weight: {name}. Run git lfs pull.")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 ** 2), b""):
                digest.update(block)
        if digest.hexdigest() != record["sha256"]:
            raise ValueError(f"Weight checksum mismatch: {name}")
    print(f"Verified {len(manifest)} weight files")


def load_checkpoint(relative):
    multipart = json.loads((ROOT / "checkpoint_parts.json").read_text(encoding="utf8"))
    if relative not in multipart:
        return torch.load(ROOT / relative, map_location="cpu", weights_only=True)["model"]
    layout = multipart[relative]
    with io.BytesIO() as joined:
        for member in layout["parts"]:
            joined.write((ROOT / member).read_bytes())
        if joined.tell() != layout["bytes"] or hashlib.sha256(joined.getbuffer()).hexdigest() != layout["sha256"]:
            raise ValueError(f"Missing or damaged checkpoint fragments: {relative}")
        joined.seek(0)
        return torch.load(joined, map_location="cpu", weights_only=True)["model"]


def state(profile, name):
    relative = f"weights/{profile}/{name}.pt"
    manifest = json.loads((ROOT / "weights_manifest.json").read_text(encoding="utf8"))
    item = manifest.get(relative, {})
    values = load_checkpoint(relative)
    if item.get("format") == "pytorch_tensor_delta":
        base = load_checkpoint(item["base"])
        shared = json.loads((ROOT / item["shared"]).read_text(encoding="utf8"))
        values.update({key: base[source] for key, source in shared.items()})
    return values


def detector(profile, device):
    net = build_model("rgb", 2, pretrained=True)
    trained = state(profile, "base_rgb")
    net.load_state_dict({
        key[9:] if key.startswith("detector.") else key: value
        for key, value in trained.items()
    })
    return net.to(device).eval()


def scobr(profile, device):
    names = CONFIG["consensus_checkpoints"]
    consensus = [state(profile, name) for name in names]
    heads = [state(profile, name) for name in CONFIG["repair_checkpoints"]]
    return DualContextConsensusDepth(consensus, consensus[names.index("replay_state")], heads).to(device).eval()


def camera(metadata_path, shape):
    if metadata_path is None:
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    readbacks = metadata.get("CameraParameterReadbacks", {})
    unit = readbacks.get("ZUnit", {})
    align = readbacks.get("ImageAlign", {})
    rgb = metadata.get("Calibration", {}).get("Rgb", {})
    intrinsics = rgb.get("Intrinsic", [])
    if (unit.get("ReadSucceeded") is not True
            or not isinstance(unit.get("Value"), (int, float))
            or not np.isfinite(unit["Value"]) or unit["Value"] <= 0
            or align.get("ReadSucceeded") is not True or align.get("Value") != 1
            or len(intrinsics) != 9 or [rgb.get("Height"), rgb.get("Width")] != list(shape)):
        raise ValueError("Metadata must give valid ZUnit, RGB alignment and matching RGB intrinsics.")
    matrix = np.asarray(intrinsics, dtype=float).reshape(3, 3)
    if not np.isfinite(matrix).all() or min(matrix[0, 0], matrix[1, 1]) <= 0:
        raise ValueError("Invalid RGB intrinsic matrix.")
    return dict(fx=matrix[0, 0], fy=matrix[1, 1], cx=matrix[0, 2], cy=matrix[1, 2], unit=unit["Value"])


def grade_masks(net, maps, images, rgb, depth, masks, groups, calibration):
    bounds, observations, admitted = [], [], []
    h, w = depth.shape
    for cap in masks:
        yy, xx = np.nonzero(cap)
        x0, x1 = int(xx.min()), int(xx.max()) + 1
        y0, y1 = int(yy.min()), int(yy.max()) + 1
        bounds.append([x0, y0, x1, y1])
        x0, y0 = max(0, x0 - 8), max(0, y0 - 8)
        region = np.s_[y0:min(h, y1 + 8), x0:min(w, x1 + 8)]
        feature, ready, _ = describe(rgb[region], depth[region], cap[region], calibration, (x0, y0), depth.shape)
        feature[[7, 8]] = 0
        observations.append(feature)
        admitted.append(ready)
    boxes = torch.as_tensor(bounds, dtype=torch.float32, device=images.tensors.device)
    boxes = resize_boxes(boxes, (h, w), images.image_sizes[0])
    embedding = net.roi_heads.box_head(net.roi_heads.box_roi_pool(maps, [boxes], images.image_sizes)).cpu().numpy()
    observations = np.asarray(observations, np.float32)
    admitted = np.asarray(admitted)

    def expert(group, name):
        with (ROOT / "weights/grade" / group / (name + ".pkl")).open("rb") as stream:
            return pickle.load(stream)

    probabilities = []
    for group in groups:
        deep = expert(group, "preprocess").transform(embedding)
        full = np.c_[observations[:, :50], deep, observations[:, 50:]].astype(np.float32)
        rgb_only = full.copy()
        rgb_only[:, 82:] = 0
        fallback = expert(group, "rgb_repeat").predict_proba(rgb_only)[:, 1]
        depth_probability = expert(group, "geometry_aug").predict_proba(full)[:, 1]
        probabilities.append(np.where(admitted, depth_probability, fallback))
    return np.mean(probabilities, axis=0), admitted


@torch.inference_mode()
def predict(options):
    with Image.open(options.rgb) as source:
        rgb = np.array(source.convert("RGB"))
    depth = np.zeros(rgb.shape[:2]) if options.depth is None else load_depth_tiff(options.depth)
    if depth.shape != rgb.shape[:2]:
        raise ValueError("RGB and aligned depth must have identical height and width.")
    calibration = camera(options.metadata, depth.shape)
    device = torch.device(options.device)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    image = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255
    if options.segmentation == "rgb" or not options.segmentation_only:
        net = detector(options.profile, device)
        images, _ = net.transform([image], None)
        maps = net.backbone(images.tensors)
    if options.segmentation == "rgb":
        proposals, _ = net.rpn(images, maps)
        output, _ = net.roi_heads(maps, proposals, images.image_sizes)
        output = net.transform.postprocess(output, images.image_sizes, [depth.shape])[0]
    else:
        model = scobr(options.profile, device)
        model.depth_enabled = options.segmentation == "scobr"
        planes = torch.from_numpy(np.stack(normalize_depth(depth))).to(device)
        output = model([torch.cat((image, planes))])[0]
    rows = encode(output, options.image_id)
    if options.segmentation_only:
        return rows
    threshold = CONFIG["detection_threshold"]
    selected, accepted = [], []
    for index, row in enumerate(rows):
        if row["score"] >= threshold and row["category_id"] == 1:
            cap = output["masks"][index, 0].cpu().numpy() >= .5
            if cap.any():
                selected.append(cap)
                accepted.append(row)
    if not accepted:
        return accepted
    groups = CONFIG["grading_groups"] if options.grading_group == "ensemble" else [options.grading_group]
    probability, admitted = grade_masks(net, maps, images, rgb, depth, selected, groups, calibration)
    for row, p, ready in zip(accepted, probability, admitted):
        row["suitable_probability"] = float(p)
        row["grade"] = "suitable" if p >= CONFIG["grade_threshold"] else "small"
        row["depth_admitted"] = bool(ready)
    return accepted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--depth", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--profile", choices=("fixed", "fold_1", "fold_2", "fold_3"), default="fold_1")
    parser.add_argument("--segmentation", choices=("rgb", "consensus", "scobr"), default="rgb")
    parser.add_argument("--grading-group", choices=("ensemble", *CONFIG["grading_groups"]), default="ensemble")
    parser.add_argument("--segmentation-only", action="store_true")
    parser.add_argument("--image-id", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify-weights", action="store_true")
    options = parser.parse_args()
    if options.verify_weights:
        verify_weights()
        if options.rgb is None:
            return
    if options.rgb is None or options.output is None:
        parser.error("--rgb and --output are required for inference.")
    if not options.segmentation_only and options.profile != "fold_1":
        parser.error("Grading uses the fold_1 RGB embedding backbone.")
    if options.profile == "fixed" and options.segmentation == "rgb":
        parser.error("The fixed profile includes the consensus and scobr configurations.")
    rows = predict(options)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf8") as stream:
        json.dump(rows, stream, allow_nan=False)
    print(f"Saved {len(rows)} predictions to {options.output}")


if __name__ == "__main__":
    main()
