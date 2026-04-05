"""
Custom Metrics untuk segmentasi multi-kelas.

Metrik yang tersedia:
  - dice_score
  - specificity
  - g_mean
  - cohen_kappa
  - iou (IoU / Jaccard Index)
  - Wrapper untuk Precision dan Recall (dengan nama alias Bahasa Indonesia)
"""

import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.metrics import Precision, Recall, MeanIoU


# ─────────────────────────────────────────
# Helper Wrapper
# ─────────────────────────────────────────

def custom_metric_wrapper(func):
    """Decorator untuk memastikan y_true dan y_pred bertipe float32."""
    def wrapper(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)
        return func(y_true, y_pred)
    wrapper.__name__ = func.__name__
    return wrapper


def get_confusion_matrix_components(y_true, y_pred, num_classes):
    """
    Menghitung komponen confusion matrix: TP, FP, TN, FN per kelas.

    Args:
        y_true      : One-hot encoded ground truth.
        y_pred      : Softmax predictions.
        num_classes : Jumlah kelas.

    Returns:
        Tuple (tp, fp, tn, fn) masing-masing bertipe float32 tensor.
    """
    y_true_labels = K.argmax(y_true, axis=-1)
    y_pred_labels = K.argmax(y_pred, axis=-1)

    y_true_flat = K.flatten(y_true_labels)
    y_pred_flat = K.flatten(y_pred_labels)

    cm = tf.math.confusion_matrix(y_true_flat, y_pred_flat, num_classes=num_classes)

    tp_int = tf.linalg.diag_part(cm)
    fp_int = tf.reduce_sum(cm, axis=0) - tp_int
    fn_int = tf.reduce_sum(cm, axis=1) - tp_int

    tp = tf.cast(tp_int, tf.float32)
    fp = tf.cast(fp_int, tf.float32)
    fn = tf.cast(fn_int, tf.float32)

    num_pixels = tf.cast(tf.reduce_sum(cm), tf.float32)
    tn = num_pixels - (tp + fp + fn)

    return tp, fp, tn, fn


# ─────────────────────────────────────────
# Custom Metrics
# ─────────────────────────────────────────

@custom_metric_wrapper
def dice_score(y_true, y_pred, smooth=1e-6):
    """Dice Coefficient (F1 Score pada pixel level)."""
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2.0 * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)


def make_specificity(num_classes):
    """Factory untuk metrik specificity dengan num_classes tertentu."""
    @custom_metric_wrapper
    def specificity(y_true, y_pred, smooth=1e-6):
        _, fp, tn, _ = get_confusion_matrix_components(y_true, y_pred, num_classes)
        specificity_per_class = (tn + smooth) / (tn + fp + smooth)
        return K.mean(specificity_per_class)
    specificity.__name__ = "specificity"
    return specificity


def make_g_mean(num_classes):
    """Factory untuk metrik G-Mean (geometric mean of sensitivity & specificity)."""
    @custom_metric_wrapper
    def g_mean(y_true, y_pred, smooth=1e-6):
        tp, fp, tn, fn = get_confusion_matrix_components(y_true, y_pred, num_classes)
        sensitivity_per_class = (tp + smooth) / (tp + fn + smooth)
        specificity_per_class = (tn + smooth) / (tn + fp + smooth)
        g_mean_per_class = tf.sqrt(sensitivity_per_class * specificity_per_class)
        return K.mean(g_mean_per_class)
    g_mean.__name__ = "g_mean"
    return g_mean


def make_cohen_kappa(num_classes):
    """Factory untuk metrik Cohen's Kappa."""
    @custom_metric_wrapper
    def cohen_kappa(y_true, y_pred):
        tp, fp, tn, fn = get_confusion_matrix_components(y_true, y_pred, num_classes)
        total = tp + fp + tn + fn
        po = K.mean(tf.cast(tf.equal(
            K.argmax(y_true, axis=-1),
            K.argmax(y_pred, axis=-1)
        ), tf.float32))
        p_yes = K.mean(((tp + fn) / total) * ((tp + fp) / total))
        p_no  = K.mean(((fp + tn) / total) * ((fn + tn) / total))
        pe    = p_yes + p_no
        kappa = (po - pe) / (1.0 - pe + K.epsilon())
        return kappa
    cohen_kappa.__name__ = "cohen_kappa"
    return cohen_kappa


def make_iou(num_classes):
    """Factory untuk metrik IoU (Jaccard Index) menggunakan MeanIoU dari Keras."""
    iou_metric = MeanIoU(num_classes=num_classes, name="iou")

    @custom_metric_wrapper
    def iou(y_true, y_pred):
        y_true_labels = K.argmax(y_true, axis=-1)
        y_pred_labels = K.argmax(y_pred, axis=-1)
        iou_metric.reset_state()
        iou_metric.update_state(y_true_labels, y_pred_labels)
        return iou_metric.result()
    iou.__name__ = "iou"
    return iou


# ─────────────────────────────────────────
# Kumpulan Semua Metrik
# ─────────────────────────────────────────

def get_all_metrics(num_classes):
    """
    Mengembalikan list semua metrik yang siap di-pass ke model.compile().

    Args:
        num_classes (int): Jumlah kelas segmentasi.

    Returns:
        List metrik untuk digunakan di model.compile(metrics=...).
    """
    presisi    = Precision(name="presisi")
    sensitivitas = Recall(name="sensitivitas")

    return [
        "accuracy",
        presisi,
        sensitivitas,
        make_specificity(num_classes),
        dice_score,
        make_g_mean(num_classes),
        make_iou(num_classes),
        make_cohen_kappa(num_classes),
    ]
