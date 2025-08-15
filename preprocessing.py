import os
import cv2
import numpy as np
from tqdm import tqdm

def apply_clahe(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    return final

def remove_background_with_contour(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    cropped = img[y:y+h, x:x+w]
    return cropped

def preprocess_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        return None
    image = apply_clahe(image)
    image = remove_background_with_contour(image)
    image = cv2.resize(image, (640, 640))
    return image

def preprocess_and_save(src_folder, dst_folder):
    if not os.path.exists(dst_folder):
        os.makedirs(dst_folder)

    class_folders = [f for f in os.listdir(src_folder) if os.path.isdir(os.path.join(src_folder, f))]
    for class_name in class_folders:
        class_path = os.path.join(src_folder, class_name)
        output_class_path = os.path.join(dst_folder, class_name)
        os.makedirs(output_class_path, exist_ok=True)

        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

        print(f"Processing class '{class_name}' ({len(image_files)} images)...")
        for image_file in tqdm(image_files):
            image_path = os.path.join(class_path, image_file)
            processed = preprocess_image(image_path)
            if processed is not None:
                save_path = os.path.join(output_class_path, image_file)
                cv2.imwrite(save_path, processed)

# Process train, valid, test
preprocess_and_save("dataset/train", "preprocessed/train")
preprocess_and_save("dataset/valid", "preprocessed/valid")
preprocess_and_save("dataset/test", "preprocessed/test")