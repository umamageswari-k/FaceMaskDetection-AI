import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ----------------------------
# Load Dataset
# ----------------------------

images = []
labels = []

dataset_path = "dataset"

categories = ["without_mask", "with_mask"]

for label, category in enumerate(categories):

    folder = os.path.join(dataset_path, category)

    for file in os.listdir(folder):

        img_path = os.path.join(folder, file)

        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (128, 128))

        images.append(img)
        labels.append(label)

images = np.array(images, dtype="float32") / 255.0
labels = np.array(labels)

print("Total Images :", len(images))
print("Total Labels :", len(labels))

# ----------------------------
# Split Dataset
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    images,
    labels,
    test_size=0.2,
    random_state=42,
    stratify=labels
)

print("Training Images :", X_train.shape)
print("Testing Images  :", X_test.shape)

# ----------------------------
# Data Augmentation
# ----------------------------

datagen = ImageDataGenerator(
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2]
)

datagen.fit(X_train)

# ----------------------------
# CNN Model
# ----------------------------

model = Sequential()

model.add(Conv2D(32, (3,3), activation="relu", input_shape=(128,128,3)))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation="relu"))
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(128, activation="relu"))

model.add(Dense(2, activation="softmax"))

# ----------------------------
# Compile
# ----------------------------

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ----------------------------
# Train
# ----------------------------

history = model.fit(
    datagen.flow(X_train, y_train, batch_size=32),
    epochs=15,
    validation_data=(X_test, y_test)
)

# ----------------------------
# Evaluate
# ----------------------------

loss, accuracy = model.evaluate(X_test, y_test)

print("Test Accuracy :", accuracy)
print("Test Loss :", loss)

# ----------------------------
# Save Model
# ----------------------------

os.makedirs("saved_model", exist_ok=True)

model.save("saved_model/mask_detector.keras")

print("Model saved successfully!")