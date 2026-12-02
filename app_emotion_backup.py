
from flask import Flask, render_template, request, jsonify
import cv2
import numpy as np
import base64
import onnxruntime as ort

app = Flask(__name__)

# -------------------------------
# 1. Load Face Detection Model
# -------------------------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# -------------------------------
# 2. Load Emotion Detection Model
# -------------------------------

emotion_session = ort.InferenceSession(
    "models/emotion/emotion-ferplus-8.onnx",
    providers=["CPUExecutionProvider"]
)

emotion_input = emotion_session.get_inputs()[0].name

EMOTIONS = [
    "Neutral",
    "Happiness",
    "Surprise",
    "Sadness",
    "Anger",
    "Disgust",
    "Fear",
    "Contempt"
]


# -------------------------------
# 3. Emotion Prediction Function
# -------------------------------

def predict_emotion(face_image):

    gray_face = cv2.cvtColor(
        face_image,
        cv2.COLOR_BGR2GRAY
    )

    resized_face = cv2.resize(
        gray_face,
        (64, 64)
    )

    face_input = resized_face.astype(np.float32)

    face_input = face_input.reshape(
        1, 1, 64, 64
    )

    output = emotion_session.run(
        None,
        {emotion_input: face_input}
    )

    scores = output[0][0]

    # Convert raw scores into probabilities
    exp_scores = np.exp(scores - np.max(scores))
    probabilities = exp_scores / np.sum(exp_scores)

    predicted_index = int(np.argmax(probabilities))

    emotion = EMOTIONS[predicted_index]

    confidence = float(
        probabilities[predicted_index] * 100
    )

    return emotion, confidence


# -------------------------------
# 4. Home Page
# -------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# -------------------------------
# 5. Test Route
# -------------------------------

@app.route("/test")
def test():
    return jsonify({
        "status": "success",
        "message": "Flask, OpenCV and ONNX Runtime are working!",
        "opencv_version": cv2.__version__,
        "face_detector_loaded": not face_cascade.empty(),
        "emotion_model_loaded": emotion_session is not None
    })


# -------------------------------
# 6. Face and Emotion Detection
# -------------------------------

@app.route("/api/detect", methods=["POST"])
def detect_faces():

    if "image" not in request.files:
        return jsonify({"error": "No image received"}), 400

    file = request.files["image"]

    image_bytes = file.read()

    np_array = np.frombuffer(
        image_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        np_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        return jsonify({"error": "Invalid image"}), 400

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    face_details = []

    for index, (x, y, w, h) in enumerate(faces, start=1):

        # Extract the individual face
        face_crop = image[y:y+h, x:x+w]

        # Predict emotion
        emotion, confidence = predict_emotion(face_crop)

        # Draw face rectangle
        cv2.rectangle(
            image,
            (x, y),
            (x + w, y + h),
            (0, 220, 120),
            3
        )

        # Display emotion above the rectangle
        label = f"{emotion} ({confidence:.1f}%)"

        cv2.putText(
            image,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 120),
            2
        )

        face_details.append({
            "face_number": index,
            "x": int(x),
            "y": int(y),
            "width": int(w),
            "height": int(h),
            "emotion": emotion,
            "confidence": round(confidence, 2)
        })

    # Convert processed image to Base64
    success, encoded_image = cv2.imencode(
        ".jpg",
        image
    )

    if not success:
        return jsonify({
            "error": "Could not process image"
        }), 500

    image_base64 = base64.b64encode(
        encoded_image.tobytes()
    ).decode("utf-8")

    return jsonify({
        "success": True,
        "face_count": len(faces),
        "faces": face_details,
        "result_image": (
            "data:image/jpeg;base64," + image_base64
        )
    })


# -------------------------------
# 7. Run Flask Application
# -------------------------------

if __name__ == "__main__":
    app.run(debug=True)


