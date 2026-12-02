import cv2
import numpy as np

from utils.anchor_generator import generate_anchors
from utils.anchor_decode import decode_bbox
from utils.nms import single_class_non_max_suppression

# Load mask detection model
net = cv2.dnn.readNetFromCaffe(
    "models/mask/face_mask_detection.prototxt",
    "models/mask/face_mask_detection.caffemodel"
)

# Load test image
image = cv2.imread("test_face.jpg")

if image is None:
    raise FileNotFoundError("test_face.jpg not found!")

height, width, _ = image.shape

# Model configuration
feature_map_sizes = [
    [33, 33], [17, 17], [9, 9], [5, 5], [3, 3]
]

anchor_sizes = [
    [0.04, 0.056], [0.08, 0.11], [0.16, 0.22],
    [0.32, 0.45], [0.64, 0.72]
]

anchor_ratios = [[1, 0.62, 0.42]] * 5

anchors = generate_anchors(
    feature_map_sizes, anchor_sizes, anchor_ratios
)

anchors_exp = np.expand_dims(anchors, axis=0)

# Run model
blob = cv2.dnn.blobFromImage(
    image, 1 / 255.0, (260, 260)
)

net.setInput(blob)

loc_output, cls_output = net.forward([
    "loc_branch_concat",
    "cls_branch_concat"
])

# Decode bounding boxes
boxes = decode_bbox(anchors_exp, loc_output)[0]
scores = cls_output[0]

# Select the most likely class for each box
class_scores = np.max(scores, axis=1)
class_ids = np.argmax(scores, axis=1)

# Remove duplicate detections
keep_indices = single_class_non_max_suppression(
    boxes,
    class_scores,
    conf_thresh=0.5,
    iou_thresh=0.4
)

id2class = {
    0: "Mask",
    1: "NoMask"
}

colors = {
    0: (0, 255, 0),
    1: (0, 0, 255)
}

# Draw detections
for idx in keep_indices:

    x1 = max(0, int(boxes[idx][0] * width))
    y1 = max(0, int(boxes[idx][1] * height))
    x2 = min(width, int(boxes[idx][2] * width))
    y2 = min(height, int(boxes[idx][3] * height))

    class_id = int(class_ids[idx])
    confidence = float(class_scores[idx])

    if x2 <= x1 or y2 <= y1:
        continue

    label = f"{id2class[class_id]}: {confidence:.2f}"

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        colors[class_id],
        2
    )

    cv2.putText(
        image,
        label,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        colors[class_id],
        2
    )

    print(label)

print("Total detections:", len(keep_indices))

# Save result
cv2.imwrite("mask_test_result.jpg", image)

print("Result saved as mask_test_result.jpg")

cv2.imshow("Face Mask Detection Test", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
import cv2

# Load pretrained mask detection model
net = cv2.dnn.readNetFromCaffe(
    "models/mask/face_mask_detection.prototxt",
    "models/mask/face_mask_detection.caffemodel"
)

print("Mask model loaded successfully!")

# Check model output layers
print("Output layers:", net.getUnconnectedOutLayersNames())
