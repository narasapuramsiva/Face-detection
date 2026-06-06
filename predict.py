import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model

# =====================================
# LOAD MODELS
# =====================================

face_model = load_model("models/face_model.h5")
gender_model = load_model("models/gender_model.h5")

# =====================================
# LOAD LABELS
# =====================================

with open("models/face_labels.pkl", "rb") as f:
    face_labels = pickle.load(f)

with open("models/gender_labels.pkl", "rb") as f:
    gender_labels = pickle.load(f)

# =====================================
# FACE DETECTOR
# =====================================

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

IMAGE_SIZE = 128

# =====================================
# PREDICTION FUNCTION
# =====================================

def predict_face_and_gender(face_img):

    face_img = cv2.resize(face_img, (IMAGE_SIZE, IMAGE_SIZE))

    face_img = face_img.astype("float32") / 255.0

    face_img = np.expand_dims(face_img, axis=0)

    # --------------------------
    # FACE RECOGNITION
    # --------------------------

    face_pred = face_model.predict(
        face_img,
        verbose=0
    )

    face_index = np.argmax(face_pred)

    face_confidence = float(
        np.max(face_pred) * 100
    )

    face_name = face_labels.inverse_transform(
        [face_index]
    )[0]

    if face_confidence < 60:
        face_name = "Unknown"

    # --------------------------
    # GENDER PREDICTION
    # --------------------------

    gender_pred = gender_model.predict(
        face_img,
        verbose=0
    )

    gender_index = np.argmax(gender_pred)

    gender_confidence = float(
        np.max(gender_pred) * 100
    )

    gender_name = gender_labels.inverse_transform(
        [gender_index]
    )[0]

    return (
        face_name,
        face_confidence,
        gender_name,
        gender_confidence
    )

# =====================================
# START CAMERA
# =====================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Cannot open webcam")
    exit()

print("Webcam Started")
print("Press ESC to Exit")

# =====================================
# REAL TIME LOOP
# =====================================

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(50, 50)
    )

    for (x, y, w, h) in faces:

        try:

            face_roi = frame[
                y:y+h,
                x:x+w
            ]

            (
                name,
                name_acc,
                gender,
                gender_acc
            ) = predict_face_and_gender(
                face_roi
            )

            # Bounding Box

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0, 255, 0),
                2
            )

            # Name

            cv2.putText(
                frame,
                f"{name} ({name_acc:.2f}%)",
                (x, y - 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Gender

            cv2.putText(
                frame,
                f"{gender} ({gender_acc:.2f}%)",
                (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 0, 0),
                2
            )

        except Exception as e:
            print("Prediction Error:", e)

    cv2.imshow(
        "Face Recognition + Gender Prediction",
        frame
    )

    key = cv2.waitKey(1)

    if key == 27:   # ESC
        break

cap.release()
cv2.destroyAllWindows()