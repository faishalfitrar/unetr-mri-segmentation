"""
UNETR 2D - UNEt TRansformer untuk Segmentasi Citra Medis 2D
Arsitektur yang mengombinasikan Vision Transformer sebagai encoder
dengan decoder berbasis CNN (mirip U-Net).
"""

import tensorflow as tf
import tensorflow.keras.layers as L
from tensorflow.keras.models import Model


# ─────────────────────────────────────────
# Transformer Blocks
# ─────────────────────────────────────────

def mlp(x, cf):
    """Multi-Layer Perceptron block untuk Transformer."""
    x = L.Dense(cf["mlp_dim"], activation="gelu")(x)
    x = L.Dropout(cf["dropout_rate"])(x)
    x = L.Dense(cf["hidden_dim"])(x)
    x = L.Dropout(cf["dropout_rate"])(x)
    return x


def transformer_encoder(x, cf):
    """Satu blok Transformer Encoder dengan Multi-Head Attention dan MLP."""
    skip_1 = x
    x = L.LayerNormalization()(x)
    x = L.MultiHeadAttention(
        num_heads=cf["num_heads"], key_dim=cf["hidden_dim"]
    )(x, x)
    x = L.Add()([x, skip_1])

    skip_2 = x
    x = L.LayerNormalization()(x)
    x = mlp(x, cf)
    x = L.Add()([x, skip_2])

    return x


# ─────────────────────────────────────────
# CNN Decoder Blocks
# ─────────────────────────────────────────

def conv_block(x, num_filters, kernel_size=3):
    """Blok konvolusi standar: Conv2D → BN → ReLU."""
    x = L.Conv2D(num_filters, kernel_size=kernel_size, padding="same")(x)
    x = L.BatchNormalization()(x)
    x = L.ReLU()(x)
    return x


def deconv_block(x, num_filters):
    """Blok transposed convolution untuk upsampling 2x."""
    x = L.Conv2DTranspose(num_filters, kernel_size=2, padding="same", strides=2)(x)
    return x


# ─────────────────────────────────────────
# UNETR 2D Model
# ─────────────────────────────────────────

def build_unetr_2d_adjusted(cf):
    """
    Membangun model UNETR 2D Adjusted.

    Menerima dua input:
        - input_patches : patch gambar yang sudah di-flatten untuk Transformer
        - input_image   : gambar asli untuk skip connection di decoder

    Args:
        cf (dict): Dictionary konfigurasi model. Kunci yang dibutuhkan:
            - image_size   : Ukuran gambar (H = W), misal 128
            - num_channels : Jumlah kelas segmentasi, misal 4
            - patch_size   : Ukuran patch, misal 16
            - num_patches  : Jumlah patch = (image_size // patch_size)^2
            - num_layers   : Jumlah Transformer layers, misal 12
            - hidden_dim   : Dimensi embedding Transformer, misal 768
            - mlp_dim      : Dimensi hidden MLP, misal 3072
            - num_heads    : Jumlah attention heads, misal 12
            - dropout_rate : Dropout rate, misal 0.1

    Returns:
        tf.keras.Model
    """
    # ── Inputs ──────────────────────────────
    input_shape_patches = (
        cf["num_patches"],
        cf["patch_size"] * cf["patch_size"] * cf["num_channels"]
    )
    inputs_patches = L.Input(input_shape_patches, name="input_patches")
    inputs_image   = L.Input(
        (cf["image_size"], cf["image_size"], cf["num_channels"]),
        name="input_image"
    )

    # ── Patch + Position Embeddings ─────────
    patch_embed = L.Dense(cf["hidden_dim"])(inputs_patches)

    positions  = tf.range(start=0, limit=cf["num_patches"], delta=1)
    pos_embed  = L.Embedding(
        input_dim=cf["num_patches"], output_dim=cf["hidden_dim"]
    )(positions)
    x = patch_embed + pos_embed

    # ── Transformer Encoder ─────────────────
    skip_connection_index = [3, 6, 9, 12]
    skip_connections = []

    for i in range(1, cf["num_layers"] + 1):
        x = transformer_encoder(x, cf)
        if i in skip_connection_index:
            skip_connections.append(x)

    # ── CNN Decoder ─────────────────────────
    z3, z6, z9, z12 = skip_connections
    patch_grid = int(cf["num_patches"] ** 0.5)  # misal: 64 → 8

    # Reshape output Transformer ke format grid 2D
    z3  = L.Reshape((patch_grid, patch_grid, cf["hidden_dim"]))(z3)
    z6  = L.Reshape((patch_grid, patch_grid, cf["hidden_dim"]))(z6)
    z9  = L.Reshape((patch_grid, patch_grid, cf["hidden_dim"]))(z9)
    z12 = L.Reshape((patch_grid, patch_grid, cf["hidden_dim"]))(z12)

    ## Decoder 1: 8×8 → 16×16
    x = deconv_block(z12, 512)
    s = deconv_block(z9, 512)
    s = conv_block(s, 512)
    x = L.Concatenate()([x, s])
    x = conv_block(x, 512)
    x = conv_block(x, 512)

    ## Decoder 2: 16×16 → 32×32
    x = deconv_block(x, 256)
    s = deconv_block(z6, 256)
    s = conv_block(s, 256)
    s = deconv_block(s, 256)
    s = conv_block(s, 256)
    x = L.Concatenate()([x, s])
    x = conv_block(x, 256)
    x = conv_block(x, 256)

    ## Decoder 3: 32×32 → 64×64
    x = deconv_block(x, 128)
    s = deconv_block(z3, 128)
    s = conv_block(s, 128)
    s = deconv_block(s, 128)
    s = conv_block(s, 128)
    s = deconv_block(s, 128)
    s = conv_block(s, 128)
    x = L.Concatenate()([x, s])
    x = conv_block(x, 128)
    x = conv_block(x, 128)

    ## Decoder 4: 64×64 → 128×128
    x = deconv_block(x, 64)
    s = conv_block(inputs_image, 64)
    s = conv_block(s, 64)
    x = L.Concatenate()([x, s])
    x = conv_block(x, 64)
    x = conv_block(x, 64)

    # ── Output Layer ─────────────────────────
    outputs = L.Conv2D(
        cf["num_channels"], kernel_size=1, padding="same", activation="softmax"
    )(x)

    return Model(
        inputs=[inputs_patches, inputs_image],
        outputs=outputs,
        name="UNETR_2D_Adjusted"
    )


# ─────────────────────────────────────────
# Default Config
# ─────────────────────────────────────────

DEFAULT_CONFIG = {
    "image_size"   : 128,
    "num_channels" : 4,
    "patch_size"   : 16,
    "num_patches"  : (128 // 16) ** 2,  # 64
    "num_layers"   : 12,
    "hidden_dim"   : 768,
    "mlp_dim"      : 3072,
    "num_heads"    : 12,
    "dropout_rate" : 0.1,
}


if __name__ == "__main__":
    model = build_unetr_2d_adjusted(DEFAULT_CONFIG)
    model.summary()
