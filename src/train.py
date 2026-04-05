"""
Script Training UNETR 2D untuk Segmentasi Citra Medis.

Cara menjalankan:
    python src/train.py
"""

import os
import tensorflow as tf
from model import build_unetr_2d_adjusted, DEFAULT_CONFIG
from data_loader import get_train_val_generators
from metrics import get_all_metrics


# ─────────────────────────────────────────
# Konfigurasi
# ─────────────────────────────────────────

CONFIG = {
    **DEFAULT_CONFIG,

    # Path dataset
    "img_dir"  : "Dataset/Split/train/images/",
    "mask_dir" : "Dataset/Split/train/masks/",

    # Training hyperparameter
    "batch_size"  : 2,
    "epochs"      : 100,
    "val_size"    : 0.1,

    # Output
    "result_dir"  : "results/",
    "model_name"  : "unetr_2d_best.keras",
    "log_name"    : "training_log.csv",
}

os.makedirs(CONFIG["result_dir"], exist_ok=True)


# ─────────────────────────────────────────
# Data
# ─────────────────────────────────────────

train_gen, val_gen, X_train, X_val, _, _ = get_train_val_generators(
    img_dir    = CONFIG["img_dir"],
    mask_dir   = CONFIG["mask_dir"],
    batch_size = CONFIG["batch_size"],
    patch_size = CONFIG["patch_size"],
    val_size   = CONFIG["val_size"],
)

steps_per_epoch = len(X_train) // CONFIG["batch_size"]
val_steps       = len(X_val)   // CONFIG["batch_size"]


# ─────────────────────────────────────────
# Model
# ─────────────────────────────────────────

model = build_unetr_2d_adjusted(CONFIG)
model.compile(
    optimizer = "adam",
    loss      = "categorical_crossentropy",
    metrics   = get_all_metrics(CONFIG["num_channels"]),
)
model.summary()


# ─────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────

model_path = os.path.join(CONFIG["result_dir"], CONFIG["model_name"])
log_path   = os.path.join(CONFIG["result_dir"], CONFIG["log_name"])

callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        model_path,
        monitor          = "val_loss",
        save_best_only   = True,
        mode             = "min",
        verbose          = 1,
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor              = "val_loss",
        patience             = 10,
        restore_best_weights = True,
        verbose              = 1,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor  = "val_loss",
        factor   = 0.5,
        patience = 5,
        min_lr   = 1e-6,
        verbose  = 1,
    ),
    tf.keras.callbacks.CSVLogger(log_path, append=True),
]


# ─────────────────────────────────────────
# Training
# ─────────────────────────────────────────

history = model.fit(
    train_gen,
    steps_per_epoch  = steps_per_epoch,
    epochs           = CONFIG["epochs"],
    validation_data  = val_gen,
    validation_steps = val_steps,
    callbacks        = callbacks,
)

print(f"\n✅ Training selesai. Model tersimpan di: {model_path}")
print(f"📄 Log training tersimpan di          : {log_path}")
