#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export frames for CVAT annotation")
    p.add_argument("--runs-dir", default="raspi/runs")
    p.add_argument("--out-dir", default="datasets/cvat/images")
    p.add_argument("--stride", type=int, default=3, help="use every Nth frame")
    p.add_argument("--max-frames-per-run", type=int, default=0, help="0 means unlimited")
    return p.parse_args()


def export_run(run_dir: Path, out_dir: Path, stride: int, max_frames: int) -> tuple[int, int]:
    video_path = run_dir / "camera.mp4"
    if not video_path.exists():
        print(f"[cvat-export] skip {run_dir.name}: camera.mp4 not found")
        return (0, 0)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[cvat-export] skip {run_dir.name}: failed to open camera.mp4")
        return (0, 0)

    run_out = out_dir / run_dir.name
    run_out.mkdir(parents=True, exist_ok=True)
    read_count = 0
    write_count = 0
    stride = max(1, int(stride))
    max_frames = max(0, int(max_frames))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if read_count % stride == 0:
            dst = run_out / f"{run_dir.name}_{read_count:06d}.jpg"
            cv2.imwrite(str(dst), frame)
            write_count += 1
            if max_frames > 0 and write_count >= max_frames:
                break
        read_count += 1
    cap.release()
    print(f"[cvat-export] {run_dir.name}: exported={write_count} read={read_count}")
    return (1, write_count)


def main() -> int:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not runs_dir.exists():
        print(f"[cvat-export] runs dir not found: {runs_dir}")
        return 1

    scanned = 0
    exported_runs = 0
    exported_images = 0
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        scanned += 1
        run_ok, image_count = export_run(
            run_dir, out_dir, stride=args.stride, max_frames=args.max_frames_per_run
        )
        exported_runs += run_ok
        exported_images += image_count

    print(
        "[cvat-export] "
        f"scanned_runs={scanned} exported_runs={exported_runs} images={exported_images} out={out_dir}"
    )
    return 0 if exported_images > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
