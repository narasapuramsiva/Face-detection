import cv2
import os

name = input("Enter Name: ").strip()
gender = input("Enter Gender (Male/Female): ").strip()

person_folder = os.path.join("dataset", name)
gender_folder = os.path.join("gender_dataset", gender)

os.makedirs(person_folder, exist_ok=True)
os.makedirs(gender_folder, exist_ok=True)

face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

cap = cv2.VideoCapture(0)

count = 0
max_images = 50

print("Capturing images...")
print("Press Q to stop")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5
    )

    for (x, y, w, h) in faces:

        face = frame[y:y+h, x:x+w]

        count += 1

        person_path = os.path.join(
            person_folder,
            f"{count}.jpg"
        )

        gender_path = os.path.join(
            gender_folder,
            f"{name}_{count}.jpg"
        )

        cv2.imwrite(person_path, face)
        cv2.imwrite(gender_path, face)

        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"{name} | {gender} | {count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow("Face Capture", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

    if count >= max_images:
        break

cap.release()
cv2.destroyAllWindows()

print(f"{count} images saved.")