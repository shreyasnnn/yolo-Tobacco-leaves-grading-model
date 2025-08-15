import os
import numpy as np
import tensorflow as tf
from keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# === CONFIG ===
img_height = 640
img_width = 640
batch_size = 8

# === Load the model ===
model = load_model('mobilenetv2_model.h5')  # Change path if needed

# === Load the test dataset ===
test_data_dir = 'dataset/test'  # Make sure this path is correct

test_dataset = tf.keras.preprocessing.image_dataset_from_directory(
    test_data_dir,
    image_size=(img_height, img_width),
    batch_size=batch_size,
    shuffle=False
)

class_names = test_dataset.class_names
print("Class names:", class_names)

# === Normalize image pixel values ===
normalization_layer = tf.keras.layers.Rescaling(1./255)
test_dataset = test_dataset.map(lambda x, y: (normalization_layer(x), y))

# === Get predictions ===
y_true = []
y_pred = []

for images, labels in test_dataset:
    preds = model.predict(images)
    pred_labels = np.argmax(preds, axis=1)
    y_pred.extend(pred_labels)
    y_true.extend(labels.numpy())

# === Classification report ===
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# === Confusion matrix ===
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()