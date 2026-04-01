import argparse
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ONNX object detection using a webcam.")
    parser.add_argument("--model", default="models/best.onnx", help="Path to model file (.onnx or .pt)")
    parser.add_argument("--camera-index", type=int, default=0, help="Camera index for cv2.VideoCapture")
    parser.add_argument("--conf-thres", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.5, help="IoU threshold")
    parser.add_argument(
        "--save-dir",
        default="outputs/captured_frames",
        help="Directory for snapshots (press 's' to save)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import cv2
    from yolov8 import YOLOv8

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open webcam at index {args.camera_index}")

    detector = YOLOv8(args.model, conf_thres=args.conf_thres, iou_thres=args.iou_thres)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    prev_time = 0.0

    cv2.namedWindow("Detected Objects", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Detected Objects", 640, 480)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        detector(frame)
        output = detector.draw_detections(frame.copy())

        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time

        fps_text = f"FPS: {fps:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(
            fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        cv2.rectangle(
            output,
            (10, 10),
            (10 + text_width + 10, 10 + text_height + baseline + 10),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            output,
            fps_text,
            (15, 10 + text_height + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        h, w = output.shape[:2]
        size_text = f"{w}x{h}"
        (text_w, text_h), _ = cv2.getTextSize(size_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(output, (w - text_w - 20, 10), (w - 10, 10 + text_h + 10), (0, 0, 0), -1)
        cv2.putText(
            output,
            size_text,
            (w - text_w - 15, 10 + text_h + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )

        cv2.imshow("Detected Objects", output)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            filename = save_dir / f"snapshot_{time.strftime('%Y%m%d-%H%M%S')}.jpg"
            cv2.imwrite(str(filename), output)
            print(f"[INFO] Saved snapshot as {filename}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
