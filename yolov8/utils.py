import numpy as np
import cv2

class_names = ['Bag', 'Battery', 'Chair', 'Cup-mug', 'Door', 'Eye-glass', 'Fridge', 'Handbag', 'Keyboard', 'Laptop',
                'Phone', 'Plastic bottle', 'Ruler', 'Screwdriver', 'Spoon', 'Stapler', 'TV', 'Table', 'Umbrella', 'Wallet',
                'Watch', 'alarm_clock', 'book', 'bowl', 'box', 'calendar', 'chocolate', 'coin', 'couch', 'fire-extinguisher', 
                'flowerPot', 'glass-tumbler', 'hammer', 'ear-phone', 'helmet', 'jars', 'key', 'knife', 'computer-mouse', 'multimeter', 
                'pen', 'usb-stick', 'plate', 'printer', 'pushbutton', 'router', 'scissor', 'shoe', 'speaker', 'webcam','person','car','fork']

# Create a list of colors for each class where each color is a tuple of 3 integer values
rng = np.random.default_rng(3)
colors = rng.uniform(0, 255, size=(len(class_names), 3))


def nms(boxes, scores, iou_threshold):
    # Sort by score
    sorted_indices = np.argsort(scores)[::-1]

    keep_boxes = []
    while sorted_indices.size > 0:
        # Pick the last box
        box_id = sorted_indices[0]
        keep_boxes.append(box_id)

        # Compute IoU of the picked box with the rest
        ious = compute_iou(boxes[box_id, :], boxes[sorted_indices[1:], :])

        # Remove boxes with IoU over the threshold
        keep_indices = np.where(ious < iou_threshold)[0]

        # print(keep_indices.shape, sorted_indices.shape)
        sorted_indices = sorted_indices[keep_indices + 1]

    return keep_boxes

def multiclass_nms(boxes, scores, class_ids, iou_threshold):

    unique_class_ids = np.unique(class_ids)

    keep_boxes = []
    for class_id in unique_class_ids:
        class_indices = np.where(class_ids == class_id)[0]
        class_boxes = boxes[class_indices,:]
        class_scores = scores[class_indices]

        class_keep_boxes = nms(class_boxes, class_scores, iou_threshold)
        keep_boxes.extend(class_indices[class_keep_boxes])

    return keep_boxes

def compute_iou(box, boxes):
    # Compute xmin, ymin, xmax, ymax for both boxes
    xmin = np.maximum(box[0], boxes[:, 0])
    ymin = np.maximum(box[1], boxes[:, 1])
    xmax = np.minimum(box[2], boxes[:, 2])
    ymax = np.minimum(box[3], boxes[:, 3])

    # Compute intersection area
    intersection_area = np.maximum(0, xmax - xmin) * np.maximum(0, ymax - ymin)

    # Compute union area
    box_area = (box[2] - box[0]) * (box[3] - box[1])
    boxes_area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    union_area = box_area + boxes_area - intersection_area

    # Compute IoU
    iou = intersection_area / union_area

    return iou


def xywh2xyxy(x):
    # Convert bounding box (x, y, w, h) to bounding box (x1, y1, x2, y2)
    y = np.copy(x)
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y


def draw_detections(image, boxes, scores, class_ids, mask_alpha=0.01):
    det_img = image.copy()

    img_height, img_width = image.shape[:2]
    font_size = min(img_height, img_width) * 0.0020  # Good visible size
    text_thickness = max(1, int(min(img_height, img_width) * 0.0025))  # Bold text
    box_thickness = max(2, int(min(img_height, img_width) * 0.004))   # Thicker box lines

    det_img = draw_masks(det_img, boxes, class_ids, mask_alpha)

    for class_id, box, score in zip(class_ids, boxes, scores):
        color = colors[class_id]
        draw_box(det_img, box, color, thickness=box_thickness)
        label = class_names[class_id]
        caption = f'{label} {int(score * 100)}%'
        draw_text(det_img, caption, box, color, font_size, text_thickness)

    return det_img


def draw_box(image: np.ndarray, box: np.ndarray, color: tuple[int, int, int] = (0, 0, 255),
             thickness: int = 2) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(int)
    return cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)


def draw_text(image: np.ndarray, text: str, box: np.ndarray, color: tuple[int, int, int] = (0, 0, 255),
              font_size: float = 0.5, text_thickness: int = 2) -> np.ndarray:
    x1, y1, x2, y2 = box.astype(int)
    font = cv2.FONT_HERSHEY_DUPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_size, text_thickness)
    th = int(th * 1.3)
    
    rect_tl = (x1, max(y1 - th - baseline, 0))
    rect_br = (x1 + tw + 10, y1)
    
    cv2.rectangle(image, rect_tl, rect_br, color, thickness=-1)
    cv2.rectangle(image, rect_tl, rect_br, (255, 255, 255), thickness=1)
    
    text_pos = (x1 + 5, y1 - 5)
    cv2.putText(image, text, text_pos, font, font_size, (255, 255, 255), text_thickness, lineType=cv2.LINE_AA)
    return image

def draw_masks(image: np.ndarray, boxes: np.ndarray, classes: np.ndarray, mask_alpha: float = 0.01) -> np.ndarray:
    mask_img = image.copy()

    # Draw bounding boxes and labels of detections
    for box, class_id in zip(boxes, classes):
        color = colors[class_id]

        x1, y1, x2, y2 = box.astype(int)

        # Draw fill rectangle in mask image
        cv2.rectangle(mask_img, (x1, y1), (x2, y2), color, -1)

    return cv2.addWeighted(mask_img, mask_alpha, image, 1 - mask_alpha, 0)
