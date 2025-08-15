import sys
import os
import cv2
import numpy as np
import tensorflow as tf
from keras.models import load_model
from keras.applications.mobilenet_v2 import preprocess_input
from keras.preprocessing.image import img_to_array

# Load trained model
model = load_model("mobilenetv2_tobacco_model.h5")

# Define class labels
class_labels = ['ChengShu', 'JiaShu', 'QianShu', 'ShangShu']

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"❌ Failed to load image: {image_path}")
    
    # CLAHE preprocessing
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab = cv2.merge((cl, a, b))
    image = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Background removal using HSV
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower = np.array([25, 40, 40])
    upper = np.array([95, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        image = image[y:y+h, x:x+w]

    # Resize and preprocess for MobileNetV2
    image = cv2.resize(image, (640, 640))
    image = img_to_array(image)
    image = preprocess_input(image)
    image = np.expand_dims(image, axis=0)

    return image

def predict_image(image_path):
    image = preprocess_image(image_path)
    predictions = model.predict(image)[0]

    print(f"\n📷 Image: {os.path.basename(image_path)}")
    print("🔍 Classification Results:")
    for i, prob in enumerate(predictions):
        print(f"➡️ {class_labels[i]}: {prob * 100:.2f}%")

    best_idx = np.argmax(predictions)
    print(f"\n✅ Predicted Class: {class_labels[best_idx]}")
    return class_labels[best_idx]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("❌ Usage: python predict.py path/to/image.jpg")
        sys.exit(1)

    image_path = sys.argv[1]
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        sys.exit(1)

    predict_image(image_path)