import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ONNX object detection on an image.")
    parser.add_argument("--model", default="models/yolo11s.onnx", help="Path to model file (.onnx or .pt)")
    parser.add_argument("--image-path", default=None, help="Local image path")
    parser.add_argument(
        "--image-url",
        default="https://live.staticflickr.com/13/19041780_d6fd803de0_3k.jpg",
        help="Image URL used when --image-path is not provided",
    )
    parser.add_argument("--conf-thres", type=float, default=0.2, help="Confidence threshold")
    parser.add_argument("--iou-thres", type=float, default=0.3, help="IoU threshold")
    parser.add_argument(
        "--output",
        default="outputs/images/detected_objects.jpg",
        help="Path to save the annotated image",
    )
    parser.add_argument("--no-show", action="store_true", help="Disable OpenCV preview window")
    return parser.parse_args()


def load_image(args: argparse.Namespace):
    import cv2
    from imread_from_url import imread_from_url

    if args.image_path:
        image = cv2.imread(args.image_path)
        if image is None:
            raise FileNotFoundError(f"Unable to read image at: {args.image_path}")
        return image

    image = imread_from_url(args.image_url)
    if image is None:
        raise ValueError(f"Unable to load image from URL: {args.image_url}")
    return image


def main() -> None:
    args = parse_args()
    import cv2
    from yolov8 import YOLOv8

    detector = YOLOv8(args.model, conf_thres=args.conf_thres, iou_thres=args.iou_thres)
    image = load_image(args)

    detector(image)
    result = detector.draw_detections(image)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), result)
    print(f"[INFO] Saved output image to {output_path}")

    if not args.no_show:
        cv2.namedWindow("Detected Objects", cv2.WINDOW_NORMAL)
        cv2.imshow("Detected Objects", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
