
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
import onnxruntime as ort

from utils.anchor_generator import generate_anchors
from utils.anchor_decode import decode_bbox
from utils.nms import single_class_non_max_suppression

app = Flask(__name__)

# FACE DETECTION MODEL
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# EMOTION DETECTION MODEL
emotion_session = ort.InferenceSession(
    "models/emotion/emotion-ferplus-8.onnx",
    providers=["CPUExecutionProvider"]
)

emotion_input = emotion_session.get_inputs()[0].name

EMOTIONS = [
    "Neutral", "Happiness", "Surprise", "Sadness",
    "Anger", "Disgust", "Fear", "Contempt"
]

# MASK DETECTION MODEL
mask_net = cv2.dnn.readNetFromCaffe(
    "models/mask/face_mask_detection.prototxt",
    "models/mask/face_mask_detection.caffemodel"
)

FEATURE_MAP_SIZES = [
    [33, 33], [17, 17], [9, 9], [5, 5], [3, 3]
]

ANCHOR_SIZES = [
    [0.04, 0.056], [0.08, 0.11], [0.16, 0.22],
    [0.32, 0.45], [0.64, 0.72]
]

ANCHOR_RATIOS = [[1, 0.62, 0.42]] * 5

ANCHORS = generate_anchors(
    FEATURE_MAP_SIZES, ANCHOR_SIZES, ANCHOR_RATIOS
)

ANCHORS_EXP = np.expand_dims(ANCHORS, axis=0)

MASK_CLASSES = ["Mask", "NoMask"]


def predict_emotion(face_image):
    gray_face = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
    resized_face = cv2.resize(gray_face, (64, 64))

    face_input = resized_face.astype(np.float32)
    face_input = face_input.reshape(1, 1, 64, 64)

    output = emotion_session.run(
        None, {emotion_input: face_input}
    )

    scores = output[0][0]
    exp_scores = np.exp(scores - np.max(scores))
    probabilities = exp_scores / np.sum(exp_scores)

    index = int(np.argmax(probabilities))

    return EMOTIONS[index], float(probabilities[index] * 100)


def predict_mask(image):
    height, width = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        image, 1 / 255.0, (260, 260)
    )

    mask_net.setInput(blob)

    loc_output, cls_output = mask_net.forward([
        "loc_branch_concat",
        "cls_branch_concat"
    ])

    boxes = decode_bbox(ANCHORS_EXP, loc_output)[0]
    scores = cls_output[0]

    class_scores = np.max(scores, axis=1)
    class_ids = np.argmax(scores, axis=1)

    keep_indices = single_class_non_max_suppression(
        boxes,
        class_scores,
        conf_thresh=0.5,
        iou_thresh=0.4
    )

    results = []

    for idx in keep_indices:
        x1 = max(0, int(boxes[idx][0] * width))
        y1 = max(0, int(boxes[idx][1] * height))
        x2 = min(width, int(boxes[idx][2] * width))
        y2 = min(height, int(boxes[idx][3] * height))

        if x2 <= x1 or y2 <= y1:
            continue

        class_id = int(class_ids[idx])

        results.append({
            "box": (x1, y1, x2, y2),
            "mask_status": MASK_CLASSES[class_id],
            "mask_confidence": float(class_scores[idx])
        })

    return results


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/test")
def test():
    return jsonify({
        "status": "success",
        "message": "Flask, OpenCV, Emotion and Mask models are working!",
        "opencv_version": cv2.__version__,
        "face_detector_loaded": not face_cascade.empty(),
        "emotion_model_loaded": emotion_session is not None,
        "mask_model_loaded": mask_net is not None
    })


@app.route("/api/detect", methods=["POST"])
def detect_faces():

    if "image" not in request.files:
        return jsonify({"error": "No image received"}), 400

    image_bytes = request.files["image"].read()
    np_array = np.frombuffer(image_bytes, np.uint8)

    image = cv2.imdecode(np_array, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({"error": "Invalid image"}), 400

    original = image.copy()

    # Detect faces
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Detect mask status
    mask_results = predict_mask(original)

    face_details = []

    for index, (x, y, w, h) in enumerate(faces, start=1):

        face_crop = original[y:y+h, x:x+w]

        if face_crop.size == 0:
            continue

        emotion, emotion_confidence = predict_emotion(face_crop)

        # Match mask prediction to the detected face
        face_center_x = x + w / 2
        face_center_y = y + h / 2

        best_match = None
        best_overlap = 0

        for result in mask_results:
            mx1, my1, mx2, my2 = result["box"]

            if (mx1 <= face_center_x <= mx2 and
                    my1 <= face_center_y <= my2):

                overlap = (
                    max(0, min(x+w, mx2) - max(x, mx1)) *
                    max(0, min(y+h, my2) - max(y, my1))
                )

                if overlap > best_overlap:
                    best_overlap = overlap
                    best_match = result

        if best_match:
            mask_status = best_match["mask_status"]
            mask_confidence = best_match["mask_confidence"] * 100
        else:
            mask_status = "Not detected"
            mask_confidence = 0.0

        color = (
            (0, 255, 0)
            if mask_status == "Mask"
            else (0, 0, 255)
        )

        cv2.rectangle(
            image, (x, y), (x+w, y+h), color, 2
        )

        label1 = f"{mask_status} | {emotion}"
        label2 = (
            f"{mask_status}: {mask_confidence:.1f}% "
            f"Emotion: {emotion_confidence:.1f}%"
        )

        cv2.putText(
            image, label1, (x, max(y-25, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2
        )

        cv2.putText(
            image, label2, (x, min(y+h+20, image.shape[0]-5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1
        )

        face_details.append({
            "face_number": index,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "emotion": emotion,
            "emotion_confidence": round(emotion_confidence, 2),
            "mask_status": mask_status,
            "mask_confidence": round(mask_confidence, 2)
        })

    success, encoded_image = cv2.imencode(".jpg", image)

    if not success:
        return jsonify({"error": "Could not process image"}), 500

    image_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    return jsonify({
        "success": True,
        "face_count": len(faces),
        "faces": face_details,
        "result_image": "data:image/jpeg;base64," + image_base64
    })


if __name__ == "__main__":
    app.run(debug=True)
