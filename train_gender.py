import os
import cv2
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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

# ======================================
# CONFIGURATION
# ======================================

DATASET_PATH = "gender_dataset"
MODEL_PATH = "models/gender_model.h5"
LABEL_PATH = "models/gender_labels.pkl"

IMAGE_SIZE = 128
EPOCHS = 20
BATCH_SIZE = 32

# ======================================
# CREATE MODELS DIRECTORY
# ======================================

os.makedirs("models", exist_ok=True)

# ======================================
# LOAD DATASET
# ======================================

images = []
labels = []

print("Loading gender dataset...")

for gender in os.listdir(DATASET_PATH):

    folder_path = os.path.join(DATASET_PATH, gender)

    if not os.path.isdir(folder_path):
        continue

    print(f"Processing {gender}")

    for file_name in os.listdir(folder_path):

        image_path = os.path.join(folder_path, file_name)

        image = cv2.imread(image_path)

        if image is None:
            continue

        image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
        image = image.astype("float32") / 255.0

        images.append(image)
        labels.append(gender)

print("Dataset Loaded Successfully")

# ======================================
# CONVERT TO NUMPY ARRAYS
# ======================================

X = np.array(images, dtype="float32")
y = np.array(labels)

print("Total Images:", len(X))

# ======================================
# LABEL ENCODING
# ======================================

label_encoder = LabelEncoder()

encoded_labels = label_encoder.fit_transform(y)

num_classes = len(np.unique(encoded_labels))

y_cat = to_categorical(
    encoded_labels,
    num_classes=num_classes
)

with open(LABEL_PATH, "wb") as f:
    pickle.dump(label_encoder, f)

print("Gender labels saved.")

# ======================================
# TRAIN TEST SPLIT
# ======================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_cat,
    test_size=0.20,
    random_state=42,
    stratify=encoded_labels
)

print("Training Samples:", len(X_train))
print("Testing Samples :", len(X_test))

# ======================================
# CNN MODEL
# ======================================

model = Sequential()

model.add(
    Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(
    Conv2D(
        64,
        (3, 3),
        activation="relu"
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(
    Conv2D(
        128,
        (3, 3),
        activation="relu"
    )
)

model.add(MaxPooling2D(pool_size=(2, 2)))

model.add(Flatten())

model.add(Dense(256, activation="relu"))

model.add(Dropout(0.5))

model.add(Dense(num_classes, activation="softmax"))

# ======================================
# COMPILE MODEL
# ======================================

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ======================================
# SAVE BEST MODEL
# ======================================

checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor="val_accuracy",
    save_best_only=True,
    verbose=1
)

# ======================================
# TRAIN MODEL
# ======================================

print("Training Gender Model...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[checkpoint]
)

# ======================================
# EVALUATE MODEL
# ======================================

loss, accuracy = model.evaluate(
    X_test,
    y_test,
    verbose=0
)

print("\n==========================")
print("Gender Model Training Complete")
print("==========================")
print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Loss    : {loss:.4f}")

# ======================================
# SAVE MODEL
# ======================================

model.save(MODEL_PATH)

print("Model Saved:", MODEL_PATH)



print("Training Finished Successfully")