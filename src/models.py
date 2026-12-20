"""Model definitions.

- small_cnn: trained from scratch (E1). Conv-BN-ReLU-MaxPool blocks as in the course
  (week 3 CNNs), global average pooling instead of large FC layers, dropout.
- transfer_model: ImageNet-pretrained backbone + new softmax head (E2-E5). Follows the
  week-6 transfer-learning recipe: first freeze the backbone and train only the head,
  then unfreeze the last stage(s) and fine-tune with a 10x lower learning rate.
"""
import os

import keras
import numpy as np
from keras import layers

from . import config as C

# first layer of the part we unfreeze in stage 2 (everything from here on becomes trainable)
FINETUNE_FROM = {
    "efficientnet_b0": "block6a_expand_conv",   # blocks 6-7 + top conv  (3.1 M of 4.0 M parameters)
    "resnet50": "conv5_block1_1_conv",          # stage conv5             (15.0 M of 23.6 M parameters)
}


def small_cnn(num_classes=C.NUM_CLASSES, dropout=0.5):
    inp = keras.Input((C.IMG_SIZE, C.IMG_SIZE, 3))
    x = layers.Rescaling(1 / 255.0)(inp)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inp, out, name="small_cnn")


def transfer_model(name, num_classes=C.NUM_CLASSES, dropout=0.3):
    """Returns (model, backbone). The backbone starts frozen."""
    # CS466_WEIGHTS=none is only for offline smoke tests of the code; experiments use ImageNet.
    weights = None if os.environ.get("CS466_WEIGHTS") == "none" else "imagenet"
    inp = keras.Input((C.IMG_SIZE, C.IMG_SIZE, 3))           # pixels in [0, 255]
    if name == "efficientnet_b0":
        # Keras' EfficientNet contains its own rescaling/normalization layers
        base = keras.applications.EfficientNetB0(include_top=False, weights=weights,
                                                 input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3))
        x = inp
    elif name == "resnet50":
        base = keras.applications.ResNet50(include_top=False, weights=weights,
                                           input_shape=(C.IMG_SIZE, C.IMG_SIZE, 3))
        x = keras.applications.resnet50.preprocess_input(inp)  # RGB->BGR, ImageNet mean
    else:
        raise ValueError(name)
    base.trainable = False
    # training=False keeps BatchNorm in inference mode, also after unfreezing:
    # updating BN statistics on a small new dataset would wreck the pretrained features.
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inp, out, name=name), base


def unfreeze_top(base, name):
    """Stage 2: make layers from FINETUNE_FROM[name] onward trainable (BatchNorm stays frozen)."""
    base.trainable = True
    trainable = False
    for layer in base.layers:
        if layer.name == FINETUNE_FROM[name]:
            trainable = True
        layer.trainable = trainable and not isinstance(layer, layers.BatchNormalization)


def count_params(model):
    tr = sum(int(np.prod(w.shape)) for w in model.trainable_weights)
    total = sum(int(np.prod(w.shape)) for w in model.weights)
    return tr, total
