# load_data.py

import tensorflow as tf

def load_datasets(train_dir, val_dir, image_size=(640, 640), batch_size=32, num_classes=4):
    # Load training dataset
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        train_dir,
        label_mode='int',
        image_size=image_size,
        batch_size=batch_size,
        shuffle=True
    )

    # Load validation dataset
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        val_dir,
        label_mode='int',
        image_size=image_size,
        batch_size=batch_size,
        shuffle=False
    )

    # One-hot encode the labels
    train_ds = train_ds.map(lambda x, y: (x, tf.one_hot(y, depth=num_classes)))
    val_ds = val_ds.map(lambda x, y: (x, tf.one_hot(y, depth=num_classes)))

    return train_ds, val_ds
