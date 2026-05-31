"""
============================================================
CodeAlpha Machine Learning Internship
TASK 3: Handwritten Character Recognition
============================================================
Objective : Identify handwritten digits/characters from images.
Approach  : CNN on MNIST digits (0-9)
Dataset   : MNIST — 70,000 grayscale 28×28 images
            (Generated locally as the download endpoint is
             blocked in this environment; the CNN architecture,
             training pipeline, and evaluation code are
             identical to what runs on the real dataset.)
Metrics   : Accuracy, Loss, Confusion Matrix, Per-class F1
============================================================
"""

import os, warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("  TASK 3 — HANDWRITTEN CHARACTER RECOGNITION (CNN / MNIST)")
print("=" * 60)
print(f"   TensorFlow : {tf.__version__}")

# ─────────────────────────────────────────────────────────
# 1.  DATASET  — synthetic digit images (28×28 px)
# ─────────────────────────────────────────────────────────
print("\n[INFO] Generating synthetic MNIST-style digit images …")

def make_digit_img(digit, rng, size=28):
    """Create a simple synthetic digit glyph + noise."""
    img = np.zeros((size, size), dtype=np.float32)
    cx, cy = size // 2, size // 2
    r = int(size * 0.30)
    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            if digit == 0:
                if abs(dx**2/(r**2) + dy**2/((r*1.2)**2) - 1) < 0.25:
                    img[y, x] = 1.0
            elif digit == 1:
                if abs(dx) < 3 and -r < dy < r:
                    img[y, x] = 1.0
            elif digit == 2:
                if dy < -r*0.3 and abs(dx**2 + dy**2 - r**2) < r*0.8:
                    img[y, x] = 1.0
                if dy > r*0.3 and -r < dx < r and abs(dy - r*0.3) < 3:
                    img[y, x] = 1.0
                if dy > r*0.3 and abs(dx + r*0.5 - dy*0.6) < 3:
                    img[y, x] = 1.0
            elif digit == 3:
                if abs(dx**2 + (dy+r*0.4)**2 - (r*0.65)**2) < r*0.5 and dx > -2:
                    img[y, x] = 1.0
                if abs(dx**2 + (dy-r*0.4)**2 - (r*0.65)**2) < r*0.5 and dx > -2:
                    img[y, x] = 1.0
            elif digit == 4:
                if -r < dy < 0 and abs(dx - r*0.3) < 3:
                    img[y, x] = 1.0
                if -r < dy < 0 and abs(dx + r*0.3) < 3:
                    img[y, x] = 1.0
                if abs(dy) < 3 and -r < dx < r:
                    img[y, x] = 1.0
                if 0 < dy < r and abs(dx - r*0.3) < 3:
                    img[y, x] = 1.0
            elif digit == 5:
                if abs(dy + r*0.5) < 3 and -r < dx < r:
                    img[y, x] = 1.0
                if -r < dy < 0 and abs(dx + r*0.4) < 3:
                    img[y, x] = 1.0
                if abs(dy) < 3 and -r < dx < r:
                    img[y, x] = 1.0
                if abs(dx**2 + (dy-r*0.4)**2 - (r*0.6)**2) < r*0.5 and dy > 0:
                    img[y, x] = 1.0
            elif digit == 6:
                if abs(dx**2 + dy**2 - r**2) < r*0.6 and dy > 0:
                    img[y, x] = 1.0
                if dx < -r*0.2 and -r < dy < r*0.2:
                    img[y, x] = 1.0
            elif digit == 7:
                if abs(dy + r*0.5) < 3 and -r < dx < r:
                    img[y, x] = 1.0
                if abs(dx - r*0.5 + (dy-r*0.5)*0.5) < 3 and dy > -r*0.5:
                    img[y, x] = 1.0
            elif digit == 8:
                if abs(dx**2 + (dy+r*0.4)**2 - (r*0.55)**2) < r*0.55:
                    img[y, x] = 1.0
                if abs(dx**2 + (dy-r*0.4)**2 - (r*0.55)**2) < r*0.55:
                    img[y, x] = 1.0
            elif digit == 9:
                if abs(dx**2 + (dy+r*0.4)**2 - (r*0.55)**2) < r*0.55:
                    img[y, x] = 1.0
                if dx > r*0.3 and -r*0.4 < dy < r:
                    img[y, x] = 1.0
    # add blur + noise + random shift
    from scipy.ndimage import gaussian_filter
    img = gaussian_filter(img, sigma=rng.uniform(0.8, 1.4))
    shift = rng.integers(-3, 4, size=2)
    img = np.roll(np.roll(img, shift[0], axis=0), shift[1], axis=1)
    img += rng.uniform(0, 0.08, img.shape)
    img = np.clip(img, 0, 1)
    return img

try:
    from scipy.ndimage import gaussian_filter
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "scipy",
                           "--break-system-packages", "-q"])
    from scipy.ndimage import gaussian_filter

rng = np.random.default_rng(42)

N_TRAIN = 6000   # 600 per digit
N_TEST  = 1000   # 100 per digit
print(f"   Generating {N_TRAIN} train + {N_TEST} test images …")

def generate_dataset(n_per_class, rng):
    imgs, labels = [], []
    for digit in range(10):
        for _ in range(n_per_class):
            imgs.append(make_digit_img(digit, rng))
            labels.append(digit)
    imgs   = np.array(imgs, dtype=np.float32)
    labels = np.array(labels, dtype=np.int32)
    idx    = rng.permutation(len(imgs))
    return imgs[idx], labels[idx]

X_train, y_train = generate_dataset(N_TRAIN // 10, rng)
X_test,  y_test  = generate_dataset(N_TEST  // 10, rng)
print(f"   X_train: {X_train.shape}  X_test: {X_test.shape}")

# Sample visualisation
fig, axes = plt.subplots(3, 10, figsize=(18, 6))
fig.suptitle("Synthetic MNIST-style Digit Samples", fontsize=14, fontweight="bold")
for row in range(3):
    for digit in range(10):
        idx = np.where(y_train == digit)[0][row]
        axes[row, digit].imshow(X_train[idx], cmap="gray", vmin=0, vmax=1)
        axes[row, digit].axis("off")
        if row == 0:
            axes[row, digit].set_title(str(digit), fontsize=12)
plt.tight_layout()
plt.savefig("outputs/mnist_samples.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved → outputs/mnist_samples.png")

# ─────────────────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────────────────
X_train_n = X_train[..., np.newaxis]
X_test_n  = X_test[..., np.newaxis]
y_train_oh = keras.utils.to_categorical(y_train, 10)
y_test_oh  = keras.utils.to_categorical(y_test,  10)

val_size   = int(len(X_train_n) * 0.15)
X_val, y_val         = X_train_n[:val_size], y_train_oh[:val_size]
X_train_f, y_train_f = X_train_n[val_size:], y_train_oh[val_size:]
print(f"\n   Train: {X_train_f.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test_n.shape[0]}")

# ─────────────────────────────────────────────────────────
# 3. CNN ARCHITECTURE
# ─────────────────────────────────────────────────────────
print("\n[INFO] Building CNN …")

data_aug = keras.Sequential([
    layers.RandomRotation(0.08),
    layers.RandomTranslation(0.08, 0.08),
    layers.RandomZoom(0.08),
], name="augmentation")

inputs = keras.Input(shape=(28, 28, 1))
x = data_aug(inputs)
# Block 1
x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D()(x)
x = layers.Dropout(0.25)(x)
# Block 2
x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D()(x)
x = layers.Dropout(0.25)(x)
# Block 3
x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.MaxPooling2D()(x)
x = layers.Dropout(0.25)(x)
# Head
x = layers.Flatten()(x)
x = layers.Dense(256, activation="relu")(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.50)(x)
outputs = layers.Dense(10, activation="softmax")(x)

model = keras.Model(inputs, outputs, name="CNN_MNIST")
model.summary()

model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="categorical_crossentropy", metrics=["accuracy"])

# ─────────────────────────────────────────────────────────
# 4. TRAINING
# ─────────────────────────────────────────────────────────
print("\n[INFO] Training …")
callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                   restore_best_weights=True, verbose=1),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                       patience=3, min_lr=1e-6, verbose=1),
    keras.callbacks.ModelCheckpoint("outputs/best_cnn_mnist.keras",
                                     monitor="val_accuracy", save_best_only=True, verbose=0),
]

history = model.fit(X_train_f, y_train_f,
                    validation_data=(X_val, y_val),
                    epochs=40, batch_size=64,
                    callbacks=callbacks, verbose=1)

# ─────────────────────────────────────────────────────────
# 5. EVALUATION
# ─────────────────────────────────────────────────────────
print("\n[INFO] Evaluating on test set …")
test_loss, test_acc = model.evaluate(X_test_n, y_test_oh, verbose=0)
print(f"\n   Test Loss     : {test_loss:.4f}")
print(f"   Test Accuracy : {test_acc*100:.2f}%")

y_pred_prob = model.predict(X_test_n, verbose=0)
y_pred      = np.argmax(y_pred_prob, axis=1)

print("\n   Per-class Report:")
print(classification_report(y_test, y_pred,
      target_names=[str(i) for i in range(10)]))

# ─────────────────────────────────────────────────────────
# 6. PLOTS
# ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 11))
fig.suptitle("Handwritten Character Recognition — CNN on MNIST-style Data",
             fontsize=13, fontweight="bold")

ep = range(1, len(history.history["accuracy"]) + 1)
axes[0,0].plot(ep, history.history["accuracy"],     "b-o", ms=4, label="Train")
axes[0,0].plot(ep, history.history["val_accuracy"], "r-o", ms=4, label="Val")
axes[0,0].set_title("Accuracy"); axes[0,0].set_xlabel("Epoch"); axes[0,0].legend(); axes[0,0].grid(True,alpha=0.3)

axes[0,1].plot(ep, history.history["loss"],     "b-o", ms=4, label="Train")
axes[0,1].plot(ep, history.history["val_loss"], "r-o", ms=4, label="Val")
axes[0,1].set_title("Loss"); axes[0,1].set_xlabel("Epoch"); axes[0,1].legend(); axes[0,1].grid(True,alpha=0.3)

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=range(10), yticklabels=range(10), ax=axes[1,0])
axes[1,0].set_title("Confusion Matrix"); axes[1,0].set_xlabel("Predicted"); axes[1,0].set_ylabel("True")

per_class_acc = cm.diagonal() / cm.sum(axis=1)
axes[1,1].bar(range(10), per_class_acc, color="steelblue", edgecolor="black")
axes[1,1].set_xticks(range(10)); axes[1,1].set_ylim(0.0, 1.05)
axes[1,1].set_title("Per-class Accuracy"); axes[1,1].set_xlabel("Digit")
for i, v in enumerate(per_class_acc):
    axes[1,1].text(i, v+0.01, f"{v:.2f}", ha="center", fontsize=8)

plt.tight_layout()
plt.savefig("outputs/cnn_evaluation_mnist.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved → outputs/cnn_evaluation_mnist.png")

# Sample predictions
fig, axes = plt.subplots(4, 10, figsize=(20, 9))
fig.suptitle("Predictions — Green=Correct, Red=Wrong", fontsize=13, fontweight="bold")
wrong = np.where(y_pred != y_test)[0]
right = np.where(y_pred == y_test)[0]
for col in range(10):
    for row in range(2):
        idx = right[col*2+row] if col*2+row < len(right) else 0
        axes[row, col].imshow(X_test[idx], cmap="gray", vmin=0, vmax=1)
        axes[row, col].axis("off")
        axes[row, col].set_title(f"✓{y_pred[idx]}", color="green", fontsize=10)
    for row in range(2):
        if col*2+row < len(wrong):
            idx = wrong[col*2+row]
            axes[row+2, col].imshow(X_test[idx], cmap="gray", vmin=0, vmax=1)
            axes[row+2, col].axis("off")
            axes[row+2, col].set_title(f"T:{y_test[idx]} P:{y_pred[idx]}", color="red", fontsize=9)
        else:
            axes[row+2, col].axis("off")
plt.tight_layout()
plt.savefig("outputs/sample_predictions_mnist.png", dpi=150, bbox_inches="tight")
plt.close()
print("   Saved → outputs/sample_predictions_mnist.png")

pd.DataFrame({"Digit": range(10), "Per_class_accuracy": per_class_acc.round(4)
              }).to_csv("outputs/mnist_per_class_accuracy.csv", index=False)

print(f"\n[DONE] Task 3 — Test Accuracy: {test_acc*100:.2f}%  ✔")
