"""Training, evaluation and result logging shared by all experiment notebooks."""
import json
import time

import keras
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score

from . import config as C
from . import data as D
from . import models as M


def setup_runtime():
    """Fix all seeds; use mixed precision on a GPU (about 2x faster on a Colab T4)."""
    keras.utils.set_random_seed(C.SEED)
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        keras.mixed_precision.set_global_policy("mixed_float16")
    print("TensorFlow", tf.__version__, "| device:", "GPU " + gpus[0].name if gpus else "CPU only")
    return bool(gpus)


class EpochTimer(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self._t = time.time()

    def on_epoch_end(self, epoch, logs=None):
        logs["sec"] = time.time() - self._t


def fit(model, train_ds, val_ds, epochs, lr, class_weight=None, patience=4, stage="train"):
    """Adam + sparse categorical cross-entropy. Early stopping on val_loss restores the best
    epoch. Returns the history as a DataFrame (one row per epoch)."""
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [EpochTimer(),
           keras.callbacks.EarlyStopping("val_loss", patience=patience, restore_best_weights=True)]
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs,
                  class_weight=class_weight, callbacks=cbs, verbose=2)
    hist = pd.DataFrame(h.history)
    hist.insert(0, "stage", stage)
    return hist


def train_transfer(name, train_ds, val_ds, class_weight, head_epochs, ft_epochs,
                   lr=1e-3, patience=4):
    """Two-stage transfer learning (week 6): (1) frozen backbone, train the head;
    (2) unfreeze the last stage(s), fine-tune with lr/10."""
    model, base = M.transfer_model(name)
    h1 = fit(model, train_ds, val_ds, head_epochs, lr, class_weight, patience, stage="head")
    M.unfreeze_top(base, name)
    h2 = fit(model, train_ds, val_ds, ft_epochs, lr / 10, class_weight, patience, stage="finetune")
    hist = pd.concat([h1, h2], ignore_index=True)
    hist.insert(0, "epoch", np.arange(1, len(hist) + 1))
    return model, hist


def predict(model, rows, batch_size=64):
    ds = D.make_dataset(rows, training=False, batch_size=batch_size, cache=False)
    prob = model.predict(ds, verbose=0)
    return prob.argmax(1), prob


def evaluate(model, sets, batch_size=64):
    """sets: {"lab": rows, "field": rows, ...} -> ({"lab_acc": .., "lab_f1": .., ...}, preds)"""
    out, preds = {}, {}
    for key, rows in sets.items():
        y_pred, _ = predict(model, rows, batch_size)
        out[f"{key}_acc"] = accuracy_score(rows.y, y_pred)
        out[f"{key}_f1"] = f1_score(rows.y, y_pred, average="macro",
                                    labels=range(C.NUM_CLASSES), zero_division=0)
        preds[key] = y_pred
    if "lab_acc" in out and "field_acc" in out:
        out["gap_acc"] = out["lab_acc"] - out["field_acc"]
    return out, preds


def log_result(exp, model, hist, metrics, notes=""):
    """Append/replace one row in results/results.csv, save the history and predictions."""
    C.RESULTS_DIR.mkdir(exist_ok=True)
    tr, total = M.count_params(model)
    row = dict(exp=exp, model=model.name, params_total=total, params_trainable_last=tr,
               epochs=len(hist), sec_per_epoch=round(float(hist["sec"].mean()), 1),
               best_val_acc=round(float(hist["val_accuracy"].max()), 4),
               **{k: round(float(v), 4) for k, v in metrics.items()}, notes=notes)
    path = C.RESULTS_DIR / "results.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(table):
        table = table[table.exp != exp]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    table.to_csv(path, index=False)
    hist.to_csv(C.RESULTS_DIR / f"history_{exp}.csv", index=False)
    return row


def save_preds(exp, rows_by_set, preds):
    """Per-image predictions (for confusion matrices and failure cases in the report)."""
    frames = []
    for key, rows in rows_by_set.items():
        f = rows[["path", "label", "y"]].copy()
        f["set"], f["pred"] = key, preds[key]
        frames.append(f)
    pd.concat(frames).to_csv(C.RESULTS_DIR / f"preds_{exp}.csv", index=False)


def save_weights(model, exp):
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    p = C.MODELS_DIR / f"{exp}.weights.h5"
    model.save_weights(p)
    return p
