"""import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from keras.models import load_model
from keras.preprocessing import image
import os

def get_img_array(img_path, size):
    img = image.load_img(img_path, target_size=size)
    array = image.img_to_array(img)
    array = np.expand_dims(array, axis=0)
    return array / 255.

def make_gradcam_heatmap(img_array, model, last_conv_layer_name, pred_index=None):
    grad_model = tf.keras.models.Model(
        [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = tf.argmax(predictions[0])
        class_channel = predictions[:, pred_index]
    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy()

def overlay_heatmap(heatmap, img_path, alpha=0.4, cmap='jet'):
    img = cv2.imread(img_path)
    heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    overlayed = heatmap_colored * alpha + img
    output_path = f"gradcam_{os.path.basename(img_path)}"
    cv2.imwrite(output_path, overlayed)
    print(f"Saved Grad-CAM image: {output_path}")

# Example usage
model = load_model("mobilenetv2_tobacco_model.h5")
img_path = "preprocessed/test/ChengShu-biaozhu/092541551_14-68_png.rf.8eb61a2cde0a46e4ce5f4bd7111908b1.jpg"  # Use actual image path
img_array = get_img_array(img_path, size=(640, 640))
heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name="mobilenetv2_1.00_224/block_16_project")
overlay_heatmap(heatmap, img_path)
"""