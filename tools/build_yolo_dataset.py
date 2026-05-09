#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class YoloSample:
    image_src: Path
    image_dst_name: str
    label_lines: list[str]


CLASS_TO_ID = {
    "bottle": 0,
    "marker": 1,
    "line": 2,
    "color": 3,
}

BASE_BOX_BY_TYPE = {
    "bottle": (0.16, 0.30),
    "marker": (0.10, 0.12),
    "line": (0.45, 0.10),
    "color": (0.18, 0.18),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build YOLO dataset from raspi/runs logs")
    p.add_argument("--runs-dir", default="raspi/runs")
    p.add_argument("--out-dir", default="datasets/raspi_yolo")
    p.add_argument("--confidence-min", type=int, default=60)
    p.add_argument("--stride", type=int, default=2, help="use every Nth frame")
    p.add_argument("--include-negatives", action="store_true")
    p.add_argument("--train-ratio", type=float, default=0.7)
    p.add_argument("--val-ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def detection_to_yolo_line(
    det: dict[str, str], width: int, height: int
) -> str | None:
    det_type = det.get("type", "").strip().lower()
    if det_type not in CLASS_TO_ID:
        return None

    x_offset_px = int(det.get("x_offset_px", "0") or 0)
    distance_mm = int(det.get("distance_mm", "0") or 0)

    cx = 0.5 + (x_offset_px / max(1.0, float(width)))
    cx = clamp(cx, 0.02, 0.98)

    # distanceが近いほど縦位置を下に、遠いほど上に寄せる近似
    if distance_mm > 0:
        y = 0.78 - clamp(distance_mm / 2500.0, 0.0, 1.0) * 0.45
    else:
        y = 0.58
    cy = clamp(y, 0.08, 0.92)

    bw, bh = BASE_BOX_BY_TYPE.get(det_type, (0.14, 0.14))
    if distance_mm > 0:
        scale = clamp(850.0 / float(distance_mm), 0.55, 1.9)
        bw *= scale
        bh *= scale
    bw = clamp(bw, 0.03, 0.85)
    bh = clamp(bh, 0.03, 0.90)
    cls_id = CLASS_TO_ID[det_type]
    return f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def extract_frames(run_dir: Path, frames_dir: Path, stride: int) -> dict[int, Path]:
    video_path = run_dir / "camera.mp4"
    if not video_path.exists():
        print(f"[yolo-dataset] skip {run_dir.name}: camera.mp4 not found")
        return {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[yolo-dataset] skip {run_dir.name}: failed to open camera.mp4")
        return {}

    mapping: dict[int, Path] = {}
    frame_id = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id % max(1, stride) == 0:
            dst = frames_dir / f"{run_dir.name}_{frame_id:06d}.jpg"
            cv2.imwrite(str(dst), frame)
            mapping[frame_id] = dst
        frame_id += 1
    cap.release()
    return mapping


def load_detections(path: Path) -> dict[int, dict[str, str]]:
    rows: dict[int, dict[str, str]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        for row in reader:
            try:
                fid = int(row.get("frame_id", "-1") or -1)
            except ValueError:
                continue
            if fid >= 0:
                rows[fid] = row
    return rows


def build_samples(
    runs_dir: Path,
    work_images: Path,
    confidence_min: int,
    stride: int,
    include_negatives: bool,
) -> list[YoloSample]:
    samples: list[YoloSample] = []
    run_count = 0
    used_runs = 0
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        run_count += 1
        frame_map = extract_frames(run_dir, work_images, stride=stride)
        if not frame_map:
            continue
        used_runs += 1
        detections = load_detections(run_dir / "detections.csv")
        for fid, image_path in frame_map.items():
            det = detections.get(fid)
            label_lines: list[str] = []
            if det is not None:
                conf = int(det.get("confidence", "0") or 0)
                if det.get("type", "none") != "none" and conf >= confidence_min:
                    img = cv2.imread(str(image_path))
                    if img is not None:
                        h, w = img.shape[:2]
                        line = detection_to_yolo_line(det, width=w, height=h)
                        if line is not None:
                            label_lines.append(line)

            if label_lines or include_negatives:
                samples.append(
                    YoloSample(
                        image_src=image_path,
                        image_dst_name=image_path.name,
                        label_lines=label_lines,
                    )
                )
    print(f"[yolo-dataset] scanned_runs={run_count} usable_runs={used_runs}")
    return samples


def write_split(
    items: list[YoloSample], split_name: str, out_dir: Path
) -> tuple[int, int]:
    images_dir = out_dir / "images" / split_name
    labels_dir = out_dir / "labels" / split_name
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    pos = 0
    for item in items:
        dst_img = images_dir / item.image_dst_name
        dst_img.write_bytes(item.image_src.read_bytes())
        dst_lbl = labels_dir / (Path(item.image_dst_name).stem + ".txt")
        dst_lbl.write_text("\n".join(item.label_lines), encoding="utf-8")
        if item.label_lines:
            pos += 1
    return len(items), pos


def write_data_yaml(out_dir: Path) -> None:
    yaml = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: bottle\n"
        "  1: marker\n"
        "  2: line\n"
        "  3: color\n"
    )
    (out_dir / "data.yaml").write_text(yaml, encoding="utf-8")


def main() -> int:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    work_images = out_dir / "_work_images"
    if not runs_dir.exists():
        print(f"[yolo-dataset] runs dir not found: {runs_dir}")
        return 1

    if out_dir.exists():
        for d in ("images", "labels", "_work_images"):
            p = out_dir / d
            if p.exists():
                for child in p.rglob("*"):
                    if child.is_file():
                        child.unlink()
                for child in sorted(p.rglob("*"), reverse=True):
                    if child.is_dir():
                        child.rmdir()
        if (out_dir / "data.yaml").exists():
            (out_dir / "data.yaml").unlink()
    work_images.mkdir(parents=True, exist_ok=True)

    samples = build_samples(
        runs_dir=runs_dir,
        work_images=work_images,
        confidence_min=args.confidence_min,
        stride=args.stride,
        include_negatives=args.include_negatives,
    )
    if not samples:
        print("[yolo-dataset] no samples generated")
        return 2

    rnd = random.Random(args.seed)
    rnd.shuffle(samples)
    n = len(samples)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)
    n_test = max(0, n - n_train - n_val)

    train_items = samples[:n_train]
    val_items = samples[n_train : n_train + n_val]
    test_items = samples[n_train + n_val : n_train + n_val + n_test]

    tr_all, tr_pos = write_split(train_items, "train", out_dir)
    va_all, va_pos = write_split(val_items, "val", out_dir)
    te_all, te_pos = write_split(test_items, "test", out_dir)
    write_data_yaml(out_dir)

    print(
        "[yolo-dataset] "
        f"train={tr_all}({tr_pos} pos) "
        f"val={va_all}({va_pos} pos) "
        f"test={te_all}({te_pos} pos) "
        f"out={out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
