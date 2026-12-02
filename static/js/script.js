
const imageInput = document.getElementById("imageInput");
const camera = document.getElementById("camera");
const resultImage = document.getElementById("resultImage");
const emptyPreview = document.getElementById("emptyPreview");

const startCameraBtn = document.getElementById("startCamera");
const stopCameraBtn = document.getElementById("stopCamera");
const captureBtn = document.getElementById("captureBtn");

let cameraStream = null;

// Display a selected image or camera result
function showImage(src) {
    camera.hidden = true;
    resultImage.hidden = false;
    emptyPreview.hidden = true;
    resultImage.src = src;
}

// Display the camera
function showCamera() {
    resultImage.hidden = true;
    camera.hidden = false;
    emptyPreview.hidden = true;
}

// Upload image or webcam capture to Flask
async function detectFaces(blob) {
    const formData = new FormData();
    formData.append("image", blob, "capture.jpg");

    document.getElementById("resultStatus").textContent =
        "Analysing image...";

    document.getElementById("detectionInfo").textContent =
        "OpenCV is processing the image.";

    try {
        const response = await fetch("/api/detect", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Detection failed");
        }

        showImage(data.result_image);

        document.getElementById("faceCount").textContent =
            data.face_count;

        document.getElementById("resultTotal").textContent =
            `${data.face_count} face(s)`;

        document.getElementById("resultStatus").textContent =
            "Analysis complete";

        document.getElementById("detectionInfo").textContent =
            data.face_count > 0
                ? `${data.face_count} face(s) detected successfully. Green boxes show the detected faces.`
                : "No faces were detected. Try a clearer, front-facing image.";

    } catch (error) {
        document.getElementById("resultStatus").textContent =
            "Detection error";

        document.getElementById("detectionInfo").textContent =
            error.message;

        alert(error.message);
    }
}

// Handle image upload
imageInput.addEventListener("change", async function () {
    const file = this.files[0];

    if (!file) return;

    if (!file.type.startsWith("image/")) {
        alert("Please select a valid image.");
        return;
    }

    const previewURL = URL.createObjectURL(file);
    showImage(previewURL);

    await detectFaces(file);
});

// Start webcam
startCameraBtn.addEventListener("click", async function () {
    try {
        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: true,
            audio: false
        });

        camera.srcObject = cameraStream;

        await camera.play();

        showCamera();

        startCameraBtn.disabled = true;
        stopCameraBtn.disabled = false;
        captureBtn.disabled = false;

        document.getElementById("previewMessage").textContent =
            "Live camera is active.";

        document.getElementById("resultStatus").textContent =
            "Camera active";

    } catch (error) {
        alert("Camera could not start. Please allow camera permission.");
    }
});

// Stop webcam
stopCameraBtn.addEventListener("click", function () {
    if (cameraStream) {
        cameraStream.getTracks().forEach(track => track.stop());
        cameraStream = null;
    }

    camera.srcObject = null;
    camera.hidden = true;
    emptyPreview.hidden = false;

    startCameraBtn.disabled = false;
    stopCameraBtn.disabled = true;
    captureBtn.disabled = true;

    document.getElementById("previewMessage").textContent =
        "Camera stopped.";
});

// Capture webcam frame and detect faces
captureBtn.addEventListener("click", function () {
    if (!camera.videoWidth || !camera.videoHeight) {
        alert("Please wait for the camera to load.");
        return;
    }

    const canvas = document.createElement("canvas");

    canvas.width = camera.videoWidth;
    canvas.height = camera.videoHeight;

    const context = canvas.getContext("2d");
    context.drawImage(camera, 0, 0);

    canvas.toBlob(async function (blob) {
        if (blob) {
            await detectFaces(blob);
        }
    }, "image/jpeg");
});
