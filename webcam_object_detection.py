import cv2
import time
import os
from yolov8 import YOLOv8

def main():
    cap = cv2.VideoCapture(0)
    model_path = "best.onnx"
    yolov8_detector = YOLOv8(model_path, conf_thres=0.5, iou_thres=0.5)

    prev_time = 0
    cv2.namedWindow("Detected Objects", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Detected Objects", 640, 480)

    # Create output directory if it doesn't exist
    os.makedirs("captured_frames", exist_ok=True)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        # Get detections
        boxes, scores, class_ids = yolov8_detector(frame)

        # Draw detections
        output_frame = yolov8_detector.draw_detections(frame.copy())

        # FPS calculation
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if prev_time else 0
        prev_time = curr_time
        fps_text = f"FPS: {fps:.2f}"
        (text_width, text_height), baseline = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(output_frame, (10, 10), (10 + text_width + 10, 10 + text_height + baseline + 10), (0, 0, 0), -1)
        cv2.putText(output_frame, fps_text, (15, 10 + text_height + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Draw image size
        h, w = output_frame.shape[:2]
        size_text = f"{w}x{h}"
        (text_w, text_h), _ = cv2.getTextSize(size_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(output_frame, (w - text_w - 20, 10), (w - 10, 10 + text_h + 10), (0, 0, 0), -1)
        cv2.putText(output_frame, size_text, (w - text_w - 15, 10 + text_h + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow("Detected Objects", output_frame)

        # Handle keypress
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"captured_frames/snapshot_{time.strftime('%Y%m%d-%H%M%S')}.jpg"
            cv2.imwrite(filename, output_frame)
            print(f"[INFO] Saved snapshot as {filename}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
