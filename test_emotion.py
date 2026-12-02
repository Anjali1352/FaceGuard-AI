
import cv2
import numpy as np
import onnxruntime as ort

model_path = "models/emotion/emotion-ferplus-8.onnx"

session = ort.InferenceSession(
    model_path,
    providers=["CPUExecutionProvider"]
)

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

image = cv2.imread("test_face.jpg")

if image is None:
    print("Could not load test_face.jpg")
    raise SystemExit

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
face = cv2.resize(gray, (64, 64))
face = face.astype(np.float32)
face = face.reshape(1, 1, 64, 64)

input_name = session.get_inputs()[0].name
output = session.run(None, {input_name: face})

scores = output[0][0]

print("\nNumber of scores:", len(scores))
print("\nALL EIGHT EMOTION SCORES:")

for i in range(len(EMOTIONS)):
    print(i, EMOTIONS[i], float(scores[i]))

print("\nHighest score index:", int(np.argmax(scores)))
print("Number of scores:", len(scores))
print("Predicted emotion:", EMOTIONS[int(np.argmax(scores))])
print("\nALL EMOTION SCORES:")

for i in range(8):
    print(i, EMOTIONS[i], float(scores[i]))
predicted_index = int(np.argmax(scores))
# Convert raw scores into probabilities
exp_scores = np.exp(scores - np.max(scores))
probabilities = exp_scores / np.sum(exp_scores)

print("\nEMOTION CONFIDENCE:")

for i in range(len(EMOTIONS)):
    print(f"{EMOTIONS[i]}: {probabilities[i] * 100:.2f}%")

print("\nFinal Prediction:", EMOTIONS[predicted_index])
print("Confidence:", f"{probabilities[predicted_index] * 100:.2f}%")

print("\nPredicted emotion:", EMOTIONS[predicted_index])

