"""tf.data input pipelines.

Images are stored as 256x256 JPEGs. Training takes a random 224x224 crop + horizontal flip
(the "standard" augmentation of the course slides, week 6); evaluation takes the centre crop.
Pixels stay in [0, 255]; each model does its own preprocessing inside the network, so the
same dataset feeds the small CNN, EfficientNet and ResNet50.
"""
import numpy as np
import pandas as pd
import tensorflow as tf

from . import config as C

LABEL_ID = {name: i for i, name in enumerate(C.CLASS_NAMES)}
AUTOTUNE = tf.data.AUTOTUNE


def load_splits():
    df = pd.read_csv(C.SPLITS_CSV)
    df["y"] = df.label.map(LABEL_ID)
    return df


def select(df, domain, split, fewshot_frac=None):
    """Rows of one domain/split, e.g. select(df, "pv", "train"). For the PlantDoc pool,
    fewshot_frac=0.25 returns the nested 25% subset."""
    out = df[(df.domain == domain) & (df.split == split)]
    if fewshot_frac is not None:
        out = out[out.fewshot_frac <= fewshot_frac]
    return out.reset_index(drop=True)


def _decode(path, y):
    img = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
    img.set_shape((C.IMG_STORE, C.IMG_STORE, 3))
    return img, y


def _train_aug(img, y):
    img = tf.image.random_crop(img, (C.IMG_SIZE, C.IMG_SIZE, 3))
    img = tf.image.random_flip_left_right(img)
    return tf.cast(img, tf.float32), y


def _center(img, y):
    off = (C.IMG_STORE - C.IMG_SIZE) // 2
    img = tf.image.crop_to_bounding_box(img, off, off, C.IMG_SIZE, C.IMG_SIZE)
    return tf.cast(img, tf.float32), y


def make_dataset(rows, training, batch_size=64, extra_aug=None, cache=True):
    """rows: DataFrame with `path` and `y`. extra_aug: optional function (img uint8, y) -> (img, y)
    applied before cropping (used by E3/E4). Decoded images are cached in RAM as uint8
    (~2 GB for the full lab train set), so only the first epoch reads from disk."""
    paths = [str(C.PROC_DIR / p) for p in rows.path]
    ds = tf.data.Dataset.from_tensor_slices((paths, rows.y.values.astype("int32")))
    ds = ds.map(_decode, num_parallel_calls=AUTOTUNE)
    if cache:
        ds = ds.cache()
    if training:
        ds = ds.shuffle(len(rows), seed=C.SEED, reshuffle_each_iteration=True)
        if extra_aug is not None:
            ds = ds.map(extra_aug, num_parallel_calls=AUTOTUNE)
        ds = ds.map(_train_aug, num_parallel_calls=AUTOTUNE)
    else:
        ds = ds.map(_center, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def class_weights(rows):
    """'Balanced' weights n / (k * n_c): rare classes count more in the loss."""
    counts = np.bincount(rows.y, minlength=C.NUM_CLASSES).astype(float)
    w = len(rows) / (C.NUM_CLASSES * np.maximum(counts, 1))
    return {i: float(w[i]) for i in range(C.NUM_CLASSES)}
