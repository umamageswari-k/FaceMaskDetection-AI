
import cv2
import numpy as np
import tensorflow as tf
import time
import os

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "saved_model/mask_detector.keras"
IMAGE_SIZE = (128, 128)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Please run python train.py first."
    )

print("Loading MobileNetV2 model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# ==========================================
# 3. LOAD FACE DETECTORS
# ==========================================

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

face_cascade = cv2.CascadeClassifier(cascade_path)

# Secondary detector used if the primary detector finds no face
cascade_alt_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_alt2.xml"
)

face_cascade_alt = cv2.CascadeClassifier(cascade_alt_path)

if face_cascade.empty():
    raise RuntimeError(
        "Could not load the primary Haar Cascade detector."
    )

print("Face detectors loaded successfully!")

# ==========================================
# 4. START WEBCAM
# ==========================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError(
        "Cannot access webcam. Close other camera applications."
    )

# Set a practical camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Webcam started.")
print("Press Q to quit.")

# Warm up model
dummy_input = np.zeros(
    (1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
    dtype=np.float32
)
model(dummy_input, training=False)

previous_time = time.time()
fps = 0.0

# ==========================================
# 5. REAL-TIME FACE MASK DETECTION
# ==========================================

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            print("Unable to read webcam frame.")
            break

        # Mirror the webcam image for a natural preview
        frame = cv2.flip(frame, 1)

        # --------------------------------------
        # FACE DETECTION
        # --------------------------------------

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        # First attempt: standard face detector
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        # Fallback: alternate Haar Cascade
        if len(faces) == 0 and not face_cascade_alt.empty():
            faces = face_cascade_alt.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(40, 40),
                flags=cv2.CASCADE_SCALE_IMAGE
            )

        # --------------------------------------
        # DISPLAY DETECTION STATUS
        # --------------------------------------

        cv2.putText(
            frame,
            f"Faces detected: {len(faces)}",
            (10, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # --------------------------------------
        # CLASSIFY EACH DETECTED FACE
        # --------------------------------------

        for (x, y, w, h) in faces:

            face = frame[y:y + h, x:x + w]

            if face.size == 0:
                continue

            # Training images were converted to RGB
            face_rgb = cv2.cvtColor(
                face,
                cv2.COLOR_BGR2RGB
            )

            face_rgb = cv2.resize(
                face_rgb,
                IMAGE_SIZE
            )

            # Training used pixel values in [0, 1]
            face_input = (
                face_rgb.astype(np.float32) / 255.0
            )

            face_input = np.expand_dims(
                face_input,
                axis=0
            )

            # Model output is the probability of WITH MASK
            prediction = model(
                face_input,
                training=False
            ).numpy()

            with_mask_probability = float(
                prediction[0][0]
            )

            # ----------------------------------
            # PREDICTION
            # ----------------------------------

            if with_mask_probability >= 0.5:

                label = "With Mask"
                confidence = with_mask_probability * 100
                color = (0, 200, 0)

            else:

                label = "Without Mask"
                confidence = (
                    1.0 - with_mask_probability
                ) * 100

                color = (0, 0, 255)

            # Draw face bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            # Put label above face
            label_y = max(y - 12, 25)

            cv2.putText(
                frame,
                f"{label}: {confidence:.1f}%",
                (x, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                color,
                2
            )

        # ======================================
        # 6. FPS DISPLAY
        # ======================================

        current_time = time.time()
        elapsed = current_time - previous_time

        if elapsed > 0:
            instantaneous_fps = 1.0 / elapsed
            fps = (
                instantaneous_fps
                if fps == 0
                else 0.8 * fps + 0.2 * instantaneous_fps
            )

        previous_time = current_time

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        # ======================================
        # 7. SHOW WEBCAM WINDOW
        # ======================================

        cv2.imshow(
            "VitalScan - Face Mask Detection",
            frame
        )

        # Press Q to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    cap.release()
    cv2.destroyAllWindows()

    print("Webcam closed.")
