
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


# ----------------------------
# Configuration
# ----------------------------

DATASET_PATH = "dataset"
MODEL_PATH = "saved_model/mask_detector.keras"
IMG_SIZE = (128, 128)
SEED = 42
BATCH_SIZE = 16
EPOCHS = 20

CATEGORIES = ["without_mask", "with_mask"]

np.random.seed(SEED)
tf.random.set_seed(SEED)
os.makedirs("saved_model", exist_ok=True)


# ----------------------------
# Load Images
# ----------------------------

images = []
labels = []

for label, category in enumerate(CATEGORIES):
    folder = os.path.join(DATASET_PATH, category)

    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Missing folder: {folder}")

    count = 0

    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        image = cv2.imread(path)

        if image is None:
            continue

        # MobileNetV2 pretrained weights expect RGB images.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, IMG_SIZE)

        images.append(image)
        labels.append(label)
        count += 1

    print(f"{category}: {count} images")

X = np.asarray(images, dtype=np.float32) / 255.0
y = np.asarray(labels, dtype=np.int32)

if len(X) == 0 or len(np.unique(y)) != 2:
    raise ValueError("Both classes must contain valid images.")

print(f"\nTotal images: {len(X)}")


# ----------------------------
# Split Dataset
# 70% train, 15% validation, 15% test
# ----------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=SEED,
    stratify=y,
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=SEED,
    stratify=y_temp,
)

print(f"Training images:   {len(X_train)}")
print(f"Validation images: {len(X_val)}")
print(f"Test images:       {len(X_test)}")


# ----------------------------
# Balance Classes
# ----------------------------

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train,
)

class_weights = {
    int(class_id): float(weight)
    for class_id, weight in zip(classes, weights)
}

print("Class weights:", class_weights)


# ----------------------------
# Data Augmentation
# ----------------------------

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.10),
    layers.RandomContrast(0.10),
], name="augmentation")


# ----------------------------
# MobileNetV2 Transfer Learning
# ----------------------------

# Downloads pretrained weights on the first run.
# An internet connection is required unless cached locally.
base_model = MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet",
)

base_model.trainable = False

inputs = layers.Input(shape=(128, 128, 3))

x = augmentation(inputs)

# Input images are in [0, 1].
# MobileNetV2 expects values in [-1, 1].
x = layers.Rescaling(scale=2.0, offset=-1.0)(x)

x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.35)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

model.summary()


# ----------------------------
# Training Callbacks
# ----------------------------

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
        verbose=1,
    ),
    ModelCheckpoint(
        MODEL_PATH,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    ),
]


# ----------------------------
# Train
# ----------------------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    shuffle=True,
    verbose=1,
)


# ----------------------------
# Training Graphs
# ----------------------------

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training")
plt.plot(history.history["val_accuracy"], label="Validation")
plt.title("Accuracy")
plt.xlabel("Epoch")
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training")
plt.plot(history.history["val_loss"], label="Validation")
plt.title("Loss")
plt.xlabel("Epoch")
plt.legend()

plt.tight_layout()
plt.savefig("saved_model/training_history.png")
plt.show()


# ----------------------------
# Final Test Evaluation
# ----------------------------

model = tf.keras.models.load_model(MODEL_PATH)

test_loss, test_accuracy = model.evaluate(
    X_test, y_test, verbose=0
)

probabilities = model.predict(X_test, verbose=0).ravel()

# Output is probability of class 1: with_mask.
y_pred = (probabilities >= 0.5).astype(np.int32)

print("\n===================================")
print("MOBILENETV2 TEST RESULTS")
print("===================================")
print(f"Test accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
print(f"Test loss: {test_loss:.4f}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=CATEGORIES,
    zero_division=0,
))

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("Confusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CATEGORIES,
)
disp.plot(values_format="d")
plt.title("MobileNetV2 - Test Results")
plt.tight_layout()
plt.savefig("saved_model/confusion_matrix.png")
plt.show()

print("\nModel saved at:", MODEL_PATH)
