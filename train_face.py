# train_face.py

import os
import cv2
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Dense,
    Flatten,
    Dropout
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.optimizers import Adam

# ==========================
# CONFIGURATION
# ==========================

DATASET_PATH = "dataset"
IMAGE_SIZE = 128
MODEL_PATH = "models/face_model.h5"
LABEL_PATH = "models/face_labels.pkl"

# ==========================
# CREATE MODELS FOLDER
# ==========================

os.makedirs("models", exist_ok=True)

# ==========================
# LOAD DATASET
# ==========================

faces = []
labels = []

print("Loading dataset...")

for person_name in os.listdir(DATASET_PATH):

    person_folder = os.path.join(DATASET_PATH, person_name)

    if not os.path.isdir(person_folder):
        continue

    print(f"Processing: {person_name}")

    for image_name in os.listdir(person_folder):

        image_path = os.path.join(person_folder, image_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))

        image = image.astype("float32") / 255.0

        faces.append(image)
        labels.append(person_name)

print("Dataset Loaded Successfully")

# ==========================
# CONVERT TO NUMPY ARRAYS
# ==========================

faces = np.array(faces, dtype="float32")
labels = np.array(labels)

print("Total Images:", len(faces))

# ==========================
# ENCODE LABELS
# ==========================

label_encoder = LabelEncoder()

encoded_labels = label_encoder.fit_transform(labels)

num_classes = len(np.unique(encoded_labels))

categorical_labels = to_categorical(
    encoded_labels,
    num_classes=num_classes
)

# Save label encoder

with open(LABEL_PATH, "wb") as f:
    pickle.dump(label_encoder, f)

print("Labels saved successfully.")

# ==========================
# TRAIN TEST SPLIT
# ==========================

(
    X_train,
    X_test,
    y_train,
    y_test
) = train_test_split(
    faces,
    categorical_labels,
    test_size=0.20,
    random_state=42,
    stratify=encoded_labels
)

print("Training Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ==========================
# CNN MODEL
# ==========================

model = Sequential()

# Layer 1
model.add(
    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )
)
model.add(MaxPooling2D(pool_size=(2, 2)))

# Layer 2
model.add(
    Conv2D(
        64,
        (3, 3),
        activation="relu"
    )
)
model.add(MaxPooling2D(pool_size=(2, 2)))

# Layer 3
model.add(
    Conv2D(
        128,
        (3, 3),
        activation="relu"
    )
)
model.add(MaxPooling2D(pool_size=(2, 2)))

# Flatten
model.add(Flatten())

# Dense Layer
model.add(Dense(256, activation="relu"))

# Dropout
model.add(Dropout(0.5))

# Output Layer
model.add(
    Dense(
        num_classes,
        activation="softmax"
    )
)

# ==========================
# COMPILE MODEL
# ==========================

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================
# SAVE BEST MODEL
# ==========================

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ==========================
# TRAIN MODEL
# ==========================

print("\nTraining Started...\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=20,
    batch_size=32,
    callbacks=[checkpoint]
)

# ==========================
# EVALUATE MODEL
# ==========================

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n========================")
print("Training Completed")
print("========================")
print(f"Test Accuracy : {accuracy * 100:.2f}%")
print(f"Test Loss     : {loss:.4f}")

# ==========================
# SAVE FINAL MODEL
# ==========================

model.save(MODEL_PATH)

print("\nModel Saved Successfully")
print("Path :", MODEL_PATH)

print("\nLabel Encoder Saved")
print("Path :", LABEL_PATH)