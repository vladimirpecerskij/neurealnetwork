import numpy as np
import tensorflow as tf
import keras
from keras import layers, models, ops
import matplotlib.pyplot as plt

# ==========================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==========================================
print("\n[1/4] Подготовка данных MNIST для Вариационного Автоэнкодера...")
(train_images, _), (test_images, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape((60000, 28, 28, 1)).astype('float32') / 255.0

latent_dim = 2 # Сжимаем в 2D-пространство

# ==========================================
# 2. ПОСТРОЕНИЕ КОМПОНЕНТОВ (ЭНКОДЕР И ДЕКОДЕР)
# ==========================================
print("[2/4] Сборка Энкодера и Декодера...")

# --- Слой Сэмплинга (Репараметризации) ---
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = ops.shape(z_mean)[0]
        dim = ops.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + ops.exp(0.5 * z_log_var) * epsilon

# --- ЭНКОДЕР ---
encoder_inputs = layers.Input(shape=(28, 28, 1))
x = layers.Flatten()(encoder_inputs)
x = layers.Dense(64, activation='relu')(x)
z_mean = layers.Dense(latent_dim, name="z_mean")(x)
z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])
encoder = models.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

# --- ДЕКОДЕР ---
latent_inputs = layers.Input(shape=(latent_dim,))
x = layers.Dense(64, activation='relu')(latent_inputs)
decoder_outputs = layers.Dense(28 * 28, activation='sigmoid')(x)
decoder_outputs = layers.Reshape((28, 28, 1))(decoder_outputs)
decoder = models.Model(latent_inputs, decoder_outputs, name="decoder")

# ==========================================
# 3. КАСТ СТРУКТУРА МОДЕЛИ VAE ДЛЯ KERAS 3
# ==========================================
class VAE(models.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker]

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            
            # Расчет ошибки восстановления с помощью операций Keras Ops
            reconstruction_loss = ops.mean(
                ops.sum(
                    keras.losses.binary_crossentropy(data, reconstruction),
                    axis=(1, 2)
                )
            )
            # Штраф KL-Divergence
            kl_loss = -0.5 * ops.mean(
                ops.sum(1 + z_log_var - ops.square(z_mean) - ops.exp(z_log_var), axis=1)
            )
            total_loss = reconstruction_loss + kl_loss
            
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        return {"loss": self.total_loss_tracker.result()}

# ==========================================
# 4. ОБУЧЕНИЕ С СИСТЕМОЙ КЛАССА VAE
# ==========================================
print("[3/4] Компиляция и запуск состязательно-вариационного обучения...")
vae = VAE(encoder, decoder)
vae.compile(optimizer=keras.optimizers.Adam())

# Запускаем быстрое обучение на 3 эпохи
vae.fit(train_images, epochs=3, batch_size=128, verbose=1)

# ==========================================
# 5. ГЕНЕРАЦИЯ ИЗ НЕПРЕРЫВНОГО ПРОСТРАНСТВА
# ==========================================
print("\n[4/4] Открытие окна генерации: Сетка цифр из латентного пространства...")

n = 5  # Сетка 5x5
digit_size = 28
figure = np.zeros((digit_size * n, digit_size * n))

grid_x = np.linspace(-1.5, 1.5, n)
grid_y = np.linspace(-1.5, 1.5, n)

for i, yi in enumerate(grid_x):
    for j, xi in enumerate(grid_y):
        z_sample = np.array([[xi, yi]])
        x_decoded = decoder.predict(z_sample, verbose=0)
        digit = x_decoded.reshape(digit_size, digit_size)
        figure[i * digit_size: (i + 1) * digit_size, j * digit_size: (j + 1) * digit_size] = digit

plt.figure(figsize=(6, 6))
plt.imshow(figure, cmap='Greys_r')
plt.axis('off')
plt.title("Плавная генерация цифр через VAE (Keras 3)")
plt.show()
