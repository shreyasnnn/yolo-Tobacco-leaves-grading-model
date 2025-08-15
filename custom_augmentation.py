# custom_augmentation.py

import tensorflow as tf
from keras import layers

class AugmentLayer(tf.keras.layers.Layer):
    def __init__(self):
        super().__init__()
        self.augment = tf.keras.Sequential([
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
            layers.RandomContrast(0.1),
        ])

    def call(self, x):
        return self.augment(x)
