import tensorflow as tf
from keras import layers, models
from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import preprocess_input
from keras.callbacks import ModelCheckpoint, EarlyStopping
import matplotlib.pyplot as plt
from class_weight import get_class_weights
import os

# ---------------- GPU CONFIGURATION ----------------
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU Available: {len(gpus)} GPU(s) detected.")
        DEVICE = '/GPU:0'
    except RuntimeError as e:
        print(e)
        DEVICE = '/CPU:0'
else:
    print("⚠️ No GPU detected, running on CPU.")
    DEVICE = '/CPU:0'

# ---------------- PATHS ----------------
train_dir = "preprocessed/train"
val_dir = "preprocessed/valid"
test_dir = "preprocessed/test"

# ---------------- HYPERPARAMETERS ----------------
IMG_SIZE = (640, 640)
BATCH_SIZE = 16
NUM_CLASSES = 4
EPOCHS = 20

# ---------------- DATASET LOADING ----------------
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=123
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True,
    seed=123
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

# ---------------- PERFORMANCE BOOST ----------------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(lambda x, y: (preprocess_input(x), y)).cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.map(lambda x, y: (preprocess_input(x), y)).cache().prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.map(lambda x, y: (preprocess_input(x), y)).cache().prefetch(buffer_size=AUTOTUNE)

# ---------------- MODEL DEFINITION ----------------
with tf.device(DEVICE):
    base_model = MobileNetV2(input_shape=IMG_SIZE + (3,), include_top=False, weights="imagenet")
    base_model.trainable = False  # Freeze base

    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(NUM_CLASSES, activation='softmax')
    ])

    model.compile(optimizer='adam',
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    model.summary()

# ---------------- CALLBACKS ----------------
checkpoint_cb = ModelCheckpoint("mobilenetv2_tobacco_model.h5", save_best_only=True)
earlystop_cb = EarlyStopping(patience=5, restore_best_weights=True)

# ---------------- CLASS WEIGHTS ----------------
class_weights_dict = get_class_weights()

# ---------------- TRAIN ----------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb, earlystop_cb],
    class_weight=class_weights_dict
)

# ---------------- PLOTS ----------------
def save_accuracy_loss_plots(history):
    plt.figure(figsize=(10, 4))

    # Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.legend()

    # Loss
    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Model Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig("accuracy_loss_plot.png")
    plt.show()

save_accuracy_loss_plots(history)

# ---------------- EVALUATE ----------------
test_loss, test_acc = model.evaluate(test_ds)
print(f"\n✅ Test Accuracy: {test_acc:.4f}")
