"""Train and run a YOLO11 model that detects one feature per basket layer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence, Tuple

import cv2
import numpy as np


def parse_roi(text: str) -> Tuple[int, int, int, int]:
    try:
        values = tuple(int(value.strip()) for value in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("ROI must contain four integers") from exc
    if len(values) != 4:
        raise argparse.ArgumentTypeError("ROI must be x1,y1,x2,y2")
    return values  # type: ignore[return-value]


def load_yolo():
    """Import lazily so --help can explain installation on a clean machine."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics is not installed. Run: pip install -r requirements.txt"
        ) from exc
    return YOLO


def train(args: argparse.Namespace) -> int:
    if not args.data.is_file():
        print(f"Error: dataset YAML not found: {args.data}", file=sys.stderr)
        return 2
    YOLO = load_yolo()
    model = YOLO(str(args.model))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.image_size,
        batch=args.batch,
        device=args.device,
        project=str(args.project),
        name=args.name,
        patience=args.patience,
        workers=args.workers,
        pretrained=True,
    )
    best = args.project / args.name / "weights" / "best.pt"
    print(f"Training complete. Expected best checkpoint: {best.resolve()}")
    return 0


def merge_duplicate_layers(boxes: np.ndarray, confidences: np.ndarray,
                           merge_distance: int) -> list[int]:
    """Keep the strongest prediction when duplicate centers share one y-band."""
    if len(boxes) == 0:
        return []
    centers = (boxes[:, 1] + boxes[:, 3]) / 2.0
    order = sorted(range(len(boxes)), key=lambda index: float(centers[index]))
    groups: list[list[int]] = []
    for index in order:
        if groups and abs(float(centers[index]) - float(np.mean(
                [centers[item] for item in groups[-1]]))) <= merge_distance:
            groups[-1].append(index)
        else:
            groups.append([index])
    return [max(group, key=lambda index: float(confidences[index])) for group in groups]


def predict(args: argparse.Namespace) -> int:
    if not args.image.is_file():
        print(f"Error: image not found: {args.image}", file=sys.stderr)
        return 2
    if not args.weights.is_file():
        print(f"Error: trained weights not found: {args.weights}", file=sys.stderr)
        print("Train the model first; COCO YOLO11 weights do not know basket_layer.",
              file=sys.stderr)
        return 2
    image = cv2.imread(str(args.image))
    if image is None:
        print(f"Error: cannot read image: {args.image}", file=sys.stderr)
        return 2

    x_offset = y_offset = 0
    inference_image = image
    if args.roi is not None:
        x1, y1, x2, y2 = args.roi
        height, width = image.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            print(f"Error: invalid ROI {args.roi} for image size {width}x{height}",
                  file=sys.stderr)
            return 2
        inference_image = image[y1:y2, x1:x2]
        x_offset, y_offset = x1, y1

    YOLO = load_yolo()
    model = YOLO(str(args.weights))
    class_names = model.names
    class_zero = (class_names.get(0) if isinstance(class_names, dict)
                  else class_names[0] if class_names else None)
    if class_zero != "basket_layer":
        print(
            f"Error: model class 0 is {class_zero!r}, not 'basket_layer'. ",
            file=sys.stderr,
        )
        print(
            "Use custom best.pt weights produced by this project's train command; "
            "the generic yolo11n.pt COCO model cannot count these baskets.",
            file=sys.stderr,
        )
        return 2
    result = model.predict(
        source=inference_image,
        conf=args.confidence,
        iou=args.iou,
        imgsz=args.image_size,
        device=args.device,
        verbose=False,
    )[0]
    if result.boxes is None or len(result.boxes) == 0:
        boxes = np.empty((0, 4), dtype=np.float32)
        confidences = np.empty((0,), dtype=np.float32)
        class_ids = np.empty((0,), dtype=np.int32)
    else:
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(np.int32)

    # Dataset class 0 is basket_layer. Ignore any other classes defensively.
    valid = class_ids == 0
    boxes, confidences = boxes[valid], confidences[valid]
    kept = merge_duplicate_layers(boxes, confidences, args.vertical_merge_distance)
    centers = sorted(int(round((boxes[i, 1] + boxes[i, 3]) / 2 + y_offset)) for i in kept)

    debug = image.copy()
    if args.roi is not None:
        cv2.rectangle(debug, args.roi[:2], args.roi[2:], (255, 180, 0), 2)
    kept_set = set(kept)
    for index, (box, confidence) in enumerate(zip(boxes, confidences)):
        x1, y1, x2, y2 = box.astype(int)
        x1, x2 = x1 + x_offset, x2 + x_offset
        y1, y2 = y1 + y_offset, y2 + y_offset
        accepted = index in kept_set
        color = (0, 220, 0) if accepted else (0, 165, 255)
        thickness = 3 if accepted else 1
        cv2.rectangle(debug, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(debug, f"{confidence:.2f}", (x1, max(18, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(debug, f"YOLO11 basket count: {len(kept)}", (25, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3, cv2.LINE_AA)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "yolo_debug.jpg"
    cv2.imwrite(str(output_path), debug)
    print(f"Raw basket_layer detections: {len(boxes)}")
    print(f"Raw center rows: {sorted(int(round((b[1] + b[3]) / 2 + y_offset)) for b in boxes)}")
    print(f"Accepted center rows: {centers}")
    print(f"Spacing between centers: {np.diff(centers).tolist()}")
    print(f"Final basket count: {len(kept)}")
    print(f"Debug image: {output_path.resolve()}")
    if args.show:
        cv2.imshow("YOLO11 basket detections", debug)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def export_model(args: argparse.Namespace) -> int:
    if not args.weights.is_file():
        print(f"Error: trained weights not found: {args.weights}", file=sys.stderr)
        return 2
    YOLO = load_yolo()
    model = YOLO(str(args.weights))
    exported = model.export(format=args.format, imgsz=args.image_size,
                            device=args.device, dynamic=args.dynamic)
    print(f"Exported model: {exported}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="train a custom basket-layer model")
    train_parser.add_argument("--data", type=Path, default=Path("basket_dataset.yaml"))
    train_parser.add_argument("--model", default="yolo11n.pt")
    train_parser.add_argument("--epochs", type=int, default=100)
    train_parser.add_argument("--image-size", type=int, default=640)
    train_parser.add_argument("--batch", type=int, default=8)
    train_parser.add_argument("--device", default="cpu", help="cpu, mps, 0, 0,1, ...")
    train_parser.add_argument("--project", type=Path, default=Path("runs/basket"))
    train_parser.add_argument("--name", default="yolo11n")
    train_parser.add_argument("--patience", type=int, default=30)
    train_parser.add_argument("--workers", type=int, default=4)
    train_parser.set_defaults(handler=train)

    predict_parser = subparsers.add_parser("predict", help="count baskets in one image")
    predict_parser.add_argument("--weights", required=True, type=Path)
    predict_parser.add_argument("--image", required=True, type=Path)
    predict_parser.add_argument("--output-dir", type=Path, default=Path("outputs/yolo"))
    predict_parser.add_argument("--roi", type=parse_roi)
    predict_parser.add_argument("--confidence", type=float, default=0.35)
    predict_parser.add_argument("--iou", type=float, default=0.5)
    predict_parser.add_argument("--image-size", type=int, default=640)
    predict_parser.add_argument("--device", default="cpu")
    predict_parser.add_argument("--vertical-merge-distance", type=int, default=20)
    predict_parser.add_argument("--show", action="store_true")
    predict_parser.set_defaults(handler=predict)

    export_parser = subparsers.add_parser("export", help="export trained weights")
    export_parser.add_argument("--weights", required=True, type=Path)
    export_parser.add_argument("--format", choices=("onnx", "openvino", "coreml"),
                               default="onnx")
    export_parser.add_argument("--image-size", type=int, default=640)
    export_parser.add_argument("--device", default="cpu")
    export_parser.add_argument("--dynamic", action="store_true")
    export_parser.set_defaults(handler=export_model)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.handler(args))
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
