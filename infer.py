"""Detect or track objects with a YOLO .pt model on a video or an image sequence.

Outputs (under --out):
    <name>.txt          MOT Challenge rows: frame,id,x1,y1,w,h,conf,cls,-1,-1 (1-indexed frame, pixels; id=-1 in detect)
    <name>.mp4          annotated video
    frames/000001.jpg   annotated frames

Usage:
    python infer.py --mode track --weights best.pt --source video.mp4 --tracker custom_tracktrack.yaml
    python infer.py --mode detect --weights best.pt --source path/to/frames_dir --fps 25
"""

import argparse
from pathlib import Path

import cv2

from ultralytics import YOLO


def parse_args():
    """Parse CLI arguments."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=("detect", "track"), default="track", help="detect or track")
    p.add_argument("--weights", required=True, help="YOLO .pt weights")
    p.add_argument(
        "--source", required=True, help="video file or image directory (frames read in sorted name order, zero-pad)"
    )
    p.add_argument("--out", help="output directory (default: runs/<mode>_infer/<source name>)")
    p.add_argument("--tracker", default="bytetrack.yaml", help="track mode: tracker yaml (bytetrack, botsort, custom)")
    p.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    p.add_argument("--imgsz", type=int, default=640, help="inference image size")
    p.add_argument("--device", default=None, help="e.g. 0, cpu")
    p.add_argument("--classes", type=int, nargs="+", default=None, help="filter by class ids")
    p.add_argument("--fps", type=float, default=None, help="output video fps (default: source fps, or 30 for images)")
    p.add_argument("--line-width", type=int, default=None, help="box line width for annotations")
    return p.parse_args()


def main():
    """Run detection or tracking and write MOT txt, annotated frames, and an annotated video."""
    args = parse_args()
    track = args.mode == "track"
    source = Path(args.source)
    name = source.stem
    out = Path(args.out or f"runs/{args.mode}_infer/{name}")
    frames_dir = out / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    fps = args.fps
    if fps is None and source.is_file():
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    fps = fps or 30.0

    model = YOLO(args.weights)
    kwargs = {
        "source": str(source),
        "stream": True,
        "conf": args.conf,
        "iou": args.iou,
        "imgsz": args.imgsz,
        "device": args.device,
        "classes": args.classes,
        "verbose": False,
    }
    # persist=True is required for image dirs: the tracker otherwise resets whenever the frame path changes
    results = model.track(persist=True, tracker=args.tracker, **kwargs) if track else model.predict(**kwargs)

    txt_path, video_path = out / f"{name}.txt", out / f"{name}.mp4"
    writer, ids, n, n_boxes = None, set(), 0, 0
    with open(txt_path, "w") as f:
        for n, r in enumerate(results, 1):
            frame = r.plot(line_width=args.line_width)
            cv2.imwrite(str(frames_dir / f"{n:06d}.jpg"), frame)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)

            boxes = r.boxes if r.boxes is not None else r.obb  # OBB models: axis-aligned xyxy of rotated boxes
            if boxes is None or (track and boxes.id is None):
                continue
            tids = boxes.id.int().tolist() if track else [-1] * len(boxes)
            for (x1, y1, x2, y2), tid, conf, cls in zip(
                boxes.xyxy.tolist(), tids, boxes.conf.tolist(), boxes.cls.int().tolist()
            ):
                ids.add(tid)
                n_boxes += 1
                f.write(f"{n},{tid},{x1:.2f},{y1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},{conf:.4f},{cls},-1,-1\n")
    if writer is not None:
        writer.release()

    print(f"Processed {n} frames, {n_boxes} boxes" + (f", {len(ids)} unique track IDs" if track else ""))
    print(f"  predictions: {txt_path}\n  video:       {video_path}\n  frames:      {frames_dir}")


if __name__ == "__main__":
    main()
