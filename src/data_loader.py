"""
Data Loading, Augmentasi, dan Generator untuk UNETR 2D.
"""

import os
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────
# Augmentasi
# ─────────────────────────────────────────

def augment_image(image, mask):
    """
    Augmentasi acak: flip horizontal dan/atau vertikal.

    Args:
        image (np.ndarray): Array gambar (H, W, C).
        mask  (np.ndarray): Array mask (H, W, num_classes).

    Returns:
        Tuple (image, mask) yang sudah diaugmentasi.
    """
    import random
    if random.random() > 0.5:
        image = np.flip(image, axis=0)
        mask  = np.flip(mask,  axis=0)
    if random.random() > 0.5:
        image = np.flip(image, axis=1)
        mask  = np.flip(mask,  axis=1)
    return image, mask


# ─────────────────────────────────────────
# Loading Helper
# ─────────────────────────────────────────

def load_img(path, img_list):
    """
    Memuat daftar file .npy dari direktori.

    Args:
        path     (str)       : Path ke direktori.
        img_list (list[str]) : Nama-nama file .npy.

    Returns:
        np.ndarray dengan shape (N, H, W, C).
    """
    images = []
    for name in img_list:
        img = np.load(os.path.join(path, name))
        images.append(img)
    return np.array(images)


# ─────────────────────────────────────────
# Patch Preprocessing untuk UNETR
# ─────────────────────────────────────────

def preprocess_for_unetr(image_tensor, patch_size=16):
    """
    Mengubah satu gambar menjadi:
        - input_patches : patch yang sudah di-flatten
        - input_image   : gambar asli

    Args:
        image_tensor (tf.Tensor) : Tensor gambar (H, W, C).
        patch_size   (int)       : Ukuran setiap patch (default 16).

    Returns:
        Tuple (input_patches, input_image).
    """
    patches = tf.image.extract_patches(
        images=tf.expand_dims(image_tensor, axis=0),
        sizes  =[1, patch_size, patch_size, 1],
        strides=[1, patch_size, patch_size, 1],
        rates  =[1, 1, 1, 1],
        padding="VALID",
    )
    patch_dims   = patches.shape[-1]
    input_patches = tf.reshape(patches, [1, -1, patch_dims])
    input_patches = tf.squeeze(input_patches, axis=0)
    input_image   = image_tensor
    return input_patches, input_image


# ─────────────────────────────────────────
# Data Generator
# ─────────────────────────────────────────

def imageLoader(img_dir, img_list, mask_dir, mask_list, batch_size, patch_size=16):
    """
    Generator Python yang menghasilkan batch data untuk UNETR 2D.

    Setiap yield menghasilkan:
        ((batch_patches, batch_images), batch_masks)

    Args:
        img_dir    (str)  : Direktori gambar.
        img_list   (list) : Nama file gambar.
        mask_dir   (str)  : Direktori mask.
        mask_list  (list) : Nama file mask.
        batch_size (int)  : Ukuran batch.
        patch_size (int)  : Ukuran patch untuk ekstraksi (default 16).

    Yields:
        Tuple ((patches, images), masks)
    """
    L = len(img_list)

    while True:
        batch_start = 0
        batch_end   = batch_size

        while batch_start < L:
            limit = min(batch_end, L)

            X = load_img(img_dir,  img_list[batch_start:limit])
            Y = load_img(mask_dir, mask_list[batch_start:limit])

            # Augmentasi
            X_aug, Y_aug = [], []
            for i in range(X.shape[0]):
                x_a, y_a = augment_image(X[i], Y[i])
                X_aug.append(x_a)
                Y_aug.append(y_a)

            X_processed = np.array(X_aug)
            Y_processed = np.array(Y_aug)

            # Ekstraksi patch per gambar dalam batch
            batch_input_patches = []
            batch_input_images  = []

            for image in X_processed:
                image_tensor = tf.convert_to_tensor(image, dtype=tf.float32)
                patches, img = preprocess_for_unetr(image_tensor, patch_size)
                batch_input_patches.append(patches)
                batch_input_images.append(img)

            yield (
                (np.array(batch_input_patches), np.array(batch_input_images)),
                Y_processed,
            )

            batch_start += batch_size
            batch_end   += batch_size


# ─────────────────────────────────────────
# Dataset Split Helper
# ─────────────────────────────────────────

def get_train_val_generators(
    img_dir, mask_dir, batch_size, patch_size=16,
    val_size=0.1, random_state=42
):
    """
    Membuat train dan validasi generator sekaligus.

    Args:
        img_dir      (str)   : Direktori gambar training.
        mask_dir     (str)   : Direktori mask training.
        batch_size   (int)   : Ukuran batch.
        patch_size   (int)   : Ukuran patch (default 16).
        val_size     (float) : Proporsi data validasi (default 0.1).
        random_state (int)   : Seed untuk reproducibility.

    Returns:
        train_gen, val_gen, X_train, X_val, y_train, y_val
    """
    img_list  = sorted(os.listdir(img_dir))
    mask_list = sorted(os.listdir(mask_dir))

    X_train, X_val, y_train, y_val = train_test_split(
        img_list, mask_list,
        test_size=val_size,
        random_state=random_state,
    )

    train_gen = imageLoader(img_dir, X_train, mask_dir, y_train, batch_size, patch_size)
    val_gen   = imageLoader(img_dir, X_val,   mask_dir, y_val,   batch_size, patch_size)

    return train_gen, val_gen, X_train, X_val, y_train, y_val
