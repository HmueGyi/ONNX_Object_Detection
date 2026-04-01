import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ONNX object detection on video or YouTube stream.")
    parser.add_argument("--model", default="models/best.onnx", help="Path to model file (.onnx or .pt)")
    parser.add_argument("--video-path", default=None, help="Local video file path")
    parser.add_argument(
        "--youtube-url",
        default="https://youtu.be/Snyg0RqpVxY",
        help="YouTube URL used when --video-path is not provided",
    )
    parser.add_argument("--resolution", default="720p", help="YouTube stream resolution")
    parser.add_argument("--start-seconds", type=int, default=5, help="Start offset in seconds")
    parser.add_argument("--conf-thres", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.5, help="IoU threshold")
    parser.add_argument("--save-output", default=None, help="Optional output video path")
    return parser.parse_args()


def open_capture(args: argparse.Namespace):
    import cv2
    from cap_from_youtube import cap_from_youtube

    if args.video_path:
        cap = cv2.VideoCapture(args.video_path)
    else:
        cap = cap_from_youtube(args.youtube_url, resolution=args.resolution)

    if not cap.isOpened():
        source = args.video_path or args.youtube_url
        raise RuntimeError(f"Unable to open video source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps and args.start_seconds > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(args.start_seconds * fps))

    return cap


def create_writer(path: str, cap):
    import cv2

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )


def main() -> None:
    args = parse_args()
    import cv2
    from yolov8 import YOLOv8

    cap = open_capture(args)
    writer = create_writer(args.save_output, cap) if args.save_output else None

    detector = YOLOv8(args.model, conf_thres=args.conf_thres, iou_thres=args.iou_thres)

    cv2.namedWindow("Detected Objects", cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        detector(frame)
        result = detector.draw_detections(frame)

        cv2.imshow("Detected Objects", result)
        if writer is not None:
            writer.write(result)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer is not None:
        writer.release()
        print(f"[INFO] Saved output video to {args.save_output}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
