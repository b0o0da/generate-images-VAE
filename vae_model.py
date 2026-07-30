"""
Residual Variational Autoencoder architecture.
Mirrors the architecture defined in `generate-images-variational-autoencoder.ipynb`
so that pretrained weights downloaded from Hugging Face can be loaded correctly.
"""

import tensorflow as tf
from tensorflow.keras.layers import (
    Input,
    Conv2D,
    Conv2DTranspose,
    BatchNormalization,
    Activation,
    Add,
    Flatten,
    Dense,
    Reshape,
    Rescaling,
)
from tensorflow.keras.regularizers import l2
from keras import ops

try:
    # Standalone Keras 3 (works whether tf.keras is Keras 2 or 3 under the hood)
    import keras
    register_keras_serializable = keras.saving.register_keras_serializable
except (ImportError, AttributeError):
    # Fallback for older environments where tf.keras.saving exists instead
    register_keras_serializable = tf.keras.saving.register_keras_serializable

IMG_SIZE = 256
LATENT_DIM = 128


def residual_block(x, filters, l2_reg):
    shortcut = x
    if shortcut.shape[-1] != filters:
        shortcut = Conv2D(filters, 1, padding="same", use_bias=False)(shortcut)

    x = Conv2D(
        filters, 3, padding="same", use_bias=False,
        kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg),
    )(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = Conv2D(
        filters, 3, padding="same", use_bias=False,
        kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg),
    )(x)
    x = BatchNormalization()(x)

    x = Add()([x, shortcut])
    x = Activation("relu")(x)
    return x


@register_keras_serializable()
class Sampling(tf.keras.layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


def encoder_VAE(input_shape=(IMG_SIZE, IMG_SIZE, 3), l2_reg=1e-3):
    inputs = tf.keras.Input(shape=input_shape)
    x = Rescaling(1.0 / 255)(inputs)

    x = Conv2D(32, 3, strides=2, padding="same", use_bias=False,
               kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 32, l2_reg)

    x = Conv2D(64, 3, strides=2, padding="same", use_bias=False,
               kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 64, l2_reg)

    x = Conv2D(128, 3, strides=2, padding="same", use_bias=False,
               kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 128, l2_reg)

    x = Conv2D(256, 3, strides=2, padding="same", use_bias=False,
               kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 256, l2_reg)

    x = Conv2D(512, 3, strides=2, padding="same", use_bias=False,
               kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 512, l2_reg)  # 8x8x512

    x = Flatten()(x)
    x = Dense(128, activation="relu", kernel_regularizer=l2(l2_reg))(x)

    z_mean = Dense(LATENT_DIM, name="z_mean")(x)
    z_log_var = Dense(LATENT_DIM, name="z_log_var")(x)
    z_log_var = ops.clip(z_log_var, -10.0, 10.0)
    z = Sampling()([z_mean, z_log_var])

    return tf.keras.Model(inputs, [z_mean, z_log_var, z], name="encoder")


def decoder_VAE(latent_dim=LATENT_DIM, l2_reg=1e-3):
    latent_inputs = tf.keras.Input(shape=(latent_dim,))
    x = Dense(8 * 8 * 512, activation="relu", kernel_regularizer=l2(l2_reg))(latent_inputs)
    x = Reshape((8, 8, 512))(x)

    x = Conv2DTranspose(256, 3, strides=2, padding="same", use_bias=False,
                         kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 256, l2_reg)  # 16x16x256

    x = Conv2DTranspose(128, 3, strides=2, padding="same", use_bias=False,
                         kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 128, l2_reg)  # 32x32x128

    x = Conv2DTranspose(64, 3, strides=2, padding="same", use_bias=False,
                         kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 64, l2_reg)  # 64x64x64

    x = Conv2DTranspose(32, 3, strides=2, padding="same", use_bias=False,
                         kernel_initializer="he_normal", kernel_regularizer=l2(l2_reg))(x)
    x = BatchNormalization()(x); x = Activation("relu")(x)
    x = residual_block(x, 32, l2_reg)  # 128x128x32

    outputs = Conv2DTranspose(3, 3, strides=2, padding="same", activation="sigmoid")(x)  # 256x256x3
    return tf.keras.Model(latent_inputs, outputs, name="decoder")


@register_keras_serializable()
class VAE(tf.keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.reconstruction_loss_tracker = tf.keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = tf.keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.reconstruction_loss_tracker, self.kl_loss_tracker]

    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        return self.decoder(z)

    def _compute_losses(self, data):
        target = data / 255.0
        z_mean, z_log_var, z = self.encoder(data)
        reconstruction = self.decoder(z)

        reconstruction_loss = ops.mean(
            ops.sum(tf.keras.losses.binary_crossentropy(target, reconstruction), axis=(1, 2))
        )
        kl_loss = -0.5 * ops.mean(
            ops.sum(1 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var), axis=1)
        )
        BETA = 0.5
        total_loss = reconstruction_loss + BETA * kl_loss
        return total_loss, reconstruction_loss, kl_loss

    def train_step(self, data):
        with tf.GradientTape() as tape:
            total_loss, reconstruction_loss, kl_loss = self._compute_losses(data)
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        total_loss, reconstruction_loss, kl_loss = self._compute_losses(data)
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def get_config(self):
        return super().get_config()

    @classmethod
    def from_config(cls, config):
        encoder = encoder_VAE()
        decoder = decoder_VAE()
        return cls(encoder=encoder, decoder=decoder)


def build_vae():
    encoder = encoder_VAE()
    decoder = decoder_VAE()
    vae = VAE(encoder, decoder)
    vae.build(input_shape=(None, IMG_SIZE, IMG_SIZE, 3))
    return vae, encoder, decoder


def load_vae_from_file(filepath):
    """
    Load a VAE saved as a FULL model (architecture + weights + optimizer state),
    which is what this project's ModelCheckpoint actually produces (it was created
    without save_weights_only=True, so the file is a full model despite its
    '.weights.h5' name). custom_objects lets Keras reconstruct our custom classes.
    """
    vae = tf.keras.models.load_model(
        filepath,
        custom_objects={"VAE": VAE, "Sampling": Sampling},
        compile=False,
    )
    return vae, vae.encoder, vae.decoder
