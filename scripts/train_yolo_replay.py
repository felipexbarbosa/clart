#!/usr/bin/env python3
"""
Train a YOLO model from recorded cart replay videos.

Pipeline:
1) Auto-label sampled frames with a pretrained YOLO model.
2) Build a custom dataset with driving-relevant classes.
3) Fine-tune a YOLO model on that dataset.
4) Export ONNX for runtime use in scripts/e2e_autonomy.py.

Default videos target the golf-cart data root (Drive sync or drive-download).
"""

from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

from golfcart_data import replay_videos, resolve_data_root

import cv2
import yaml
from ultralytics import YOLO


COCO_CLASSES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic_light",
    11: "stop_sign",
}


@dataclass
class FrameLabel:
    image_path: Path
    label_path: Path
    num_boxes: int


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent.parent
    data_root = resolve_data_root()
    default_videos = list(replay_videos(data_root).values())
    ap = argparse.ArgumentParser(description=__doc__)

    ap.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Golf-cart dataset directory (default: drive-download, then golfcart-drive, then latest Caddy session).",
    )
    ap.add_argument(
        "--videos",
        nargs="+",
        type=Path,
        default=default_videos,
        help="Replay videos used for frame extraction.",
    )
    ap.add_argument("--workspace", type=Path, default=project_root / "artifacts" / "yolo_replay")
    ap.add_argument("--sample-every", type=int, default=12, help="Sample every Nth frame from each video.")
    ap.add_argument("--max-frames-per-video", type=int, default=320, help="Cap sampled frames per video.")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--auto-conf", type=float, default=0.30, help="Confidence threshold for pseudo labels.")
    ap.add_argument("--keep-empty", action="store_true", help="Keep frames with no detections.")
    ap.add_argument("--seed", type=int, default=7)

    ap.add_argument("--train-weights", default="yolo11n.pt", help="Base model for pseudo-label + training.")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="auto", help="auto|cpu|mps|0 etc.")
    ap.add_argument("--run-name", default="cart-yolo")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--export-onnx", action="store_true")

    args = ap.parse_args()
    if args.data_root is not None:
        args.videos = list(replay_videos(args.data_root).values())
    return args


def resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "0"
    except Exception:
        pass
    return "cpu"


def ensure_clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def yolo_line_from_xyxy(cls_idx: int, xyxy, width: int, height: int) -> str:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    x1 = max(0.0, min(width - 1.0, x1))
    y1 = max(0.0, min(height - 1.0, y1))
    x2 = max(0.0, min(width - 1.0, x2))
    y2 = max(0.0, min(height - 1.0, y2))
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = x1 + bw / 2.0
    cy = y1 + bh / 2.0
    return (
        f"{cls_idx} "
        f"{cx / width:.6f} {cy / height:.6f} "
        f"{bw / width:.6f} {bh / height:.6f}"
    )


def auto_label_frames(
    model: YOLO,
    videos: list[Path],
    out_images: Path,
    out_labels: Path,
    sample_every: int,
    max_frames_per_video: int,
    allowed_class_ids: dict[int, int],
    conf: float,
    keep_empty: bool,
) -> list[FrameLabel]:
    out: list[FrameLabel] = []
    for video in videos:
        if not video.exists():
            print(f"[warn] missing video: {video}")
            continue
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            print(f"[warn] cannot open video: {video}")
            continue

        frame_idx = 0
        kept = 0
        stem = video.stem.replace(" ", "_")
        print(f"[label] {video.name}")
        while kept < max_frames_per_video:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if frame_idx % sample_every != 0:
                continue

            h, w = frame.shape[:2]
            result = model.predict(frame, imgsz=max(h, w, 320), conf=conf, verbose=False)[0]
            lines: list[str] = []
            if result.boxes is not None and len(result.boxes) > 0:
                boxes_xyxy = result.boxes.xyxy.cpu().numpy()
                boxes_cls = result.boxes.cls.cpu().numpy()
                boxes_conf = result.boxes.conf.cpu().numpy()
                for xyxy, cls_raw, conf_raw in zip(boxes_xyxy, boxes_cls, boxes_conf):
                    cls_id = int(cls_raw)
                    if cls_id not in allowed_class_ids:
                        continue
                    if float(conf_raw) < conf:
                        continue
                    lines.append(yolo_line_from_xyxy(allowed_class_ids[cls_id], xyxy, w, h))

            if not lines and not keep_empty:
                continue

            kept += 1
            image_name = f"{stem}_{kept:05d}.jpg"
            label_name = f"{stem}_{kept:05d}.txt"
            image_path = out_images / image_name
            label_path = out_labels / label_name
            cv2.imwrite(str(image_path), frame)
            label_path.write_text("\n".join(lines))
            out.append(FrameLabel(image_path=image_path, label_path=label_path, num_boxes=len(lines)))

        cap.release()
        print(f"  kept {kept} sampled frames")
    return out


def build_dataset_split(
    all_labels: list[FrameLabel],
    dataset_dir: Path,
    val_ratio: float,
    seed: int,
) -> tuple[int, int]:
    rng = random.Random(seed)
    items = all_labels[:]
    rng.shuffle(items)
    val_count = int(len(items) * val_ratio)
    val_paths = {item.image_path for item in items[:val_count]}

    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    n_train = 0
    n_val = 0
    for item in items:
        split = "val" if item.image_path in val_paths else "train"
        shutil.copy2(item.image_path, dataset_dir / "images" / split / item.image_path.name)
        shutil.copy2(item.label_path, dataset_dir / "labels" / split / item.label_path.name)
        if split == "val":
            n_val += 1
        else:
            n_train += 1
    return n_train, n_val


def write_data_yaml(dataset_dir: Path, class_names: list[str]) -> Path:
    data_yaml = dataset_dir / "data.yaml"
    payload = {
        "path": str(dataset_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False))
    return data_yaml


def main() -> int:
    args = parse_args()
    workspace = args.workspace.resolve()
    raw_images = workspace / "raw" / "images"
    raw_labels = workspace / "raw" / "labels"
    dataset_dir = workspace / "dataset"
    runs_dir = workspace / "runs"

    print(f"[setup] workspace: {workspace}")
    ensure_clean_dir(workspace)
    raw_images.mkdir(parents=True, exist_ok=True)
    raw_labels.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)

    class_order = sorted(COCO_CLASSES.keys())
    class_names = [COCO_CLASSES[c] for c in class_order]
    class_remap = {coco_id: idx for idx, coco_id in enumerate(class_order)}

    print(f"[label] loading pretrained detector: {args.train_weights}")
    pseudo_model = YOLO(args.train_weights)
    labels = auto_label_frames(
        model=pseudo_model,
        videos=args.videos,
        out_images=raw_images,
        out_labels=raw_labels,
        sample_every=max(1, args.sample_every),
        max_frames_per_video=max(1, args.max_frames_per_video),
        allowed_class_ids=class_remap,
        conf=args.auto_conf,
        keep_empty=args.keep_empty,
    )
    if not labels:
        raise SystemExit("No labeled frames produced. Lower --auto-conf or verify videos.")

    print(f"[label] total frames in dataset: {len(labels)}")
    total_boxes = sum(x.num_boxes for x in labels)
    print(f"[label] total pseudo boxes: {total_boxes}")

    n_train, n_val = build_dataset_split(labels, dataset_dir=dataset_dir, val_ratio=args.val_ratio, seed=args.seed)
    print(f"[split] train={n_train} val={n_val}")
    data_yaml = write_data_yaml(dataset_dir=dataset_dir, class_names=class_names)
    print(f"[data] {data_yaml}")

    device = resolve_device(args.device)
    print(f"[train] device={device} epochs={args.epochs} batch={args.batch}")
    train_model = YOLO(args.train_weights)
    train_result = train_model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=4,
        project=str(runs_dir),
        name=args.run_name,
        exist_ok=True,
    )

    save_dir = Path(getattr(train_result, "save_dir", runs_dir / args.run_name))
    best_pt = save_dir / "weights" / "best.pt"
    if not best_pt.exists():
        best_pt = save_dir / "weights" / "last.pt"
    print(f"[train] model weights: {best_pt}")

    if args.export_onnx:
        print("[export] exporting ONNX...")
        model = YOLO(str(best_pt))
        onnx_path = Path(model.export(format="onnx", imgsz=args.imgsz, simplify=True))
        final_onnx = workspace / "cart_yolo.onnx"
        shutil.copy2(onnx_path, final_onnx)
        print(f"[export] ONNX ready: {final_onnx}")

    print("[done] training pipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
