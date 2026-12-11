import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. ПОДГОТОВКА ДАННЫХ
# ==========================================
print("\n[1/5] Загрузка данных MNIST для обучения GAN...")
(train_images, _), (_, _) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape(train_images.shape[0], 28, 28, 1).astype('float32')
# Важно: GAN лучше всего работают, когда данные нормализованы в диапазоне [-1, 1]
train_images = (train_images - 127.5) / 127.5 

BUFFER_SIZE = 60000
BATCH_SIZE = 256
train_dataset = tf.data.Dataset.from_tensor_slices(train_images).shuffle(BUFFER_SIZE).batch(BATCH_SIZE)

# ==========================================
# 2. ПОСТРОЕНИЕ СЕТЕЙ (ГЕНЕРАТОР И ДИСКРИМИНАТОР)
# ==========================================
print("[2/5] Сборка сетей: Генератора и Дискриминатора...")

def build_generator():
    model = models.Sequential([
        layers.Dense(7 * 7 * 256, use_bias=False, input_shape=(100,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Reshape((7, 7, 256)),
        # Conv2DTranspose увеличивает размер картинки (апсэмплинг)
        layers.Conv2DTranspose(128, (5, 5), strides=(1, 1), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        # Выходной слой выдает картинку 28x28 с одним каналом цвета и активацией tanh [-1, 1]
        layers.Conv2DTranspose(1, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh')
    ])
    return model

def build_discriminator():
    model = models.Sequential([
        layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same', input_shape=[28, 28, 1]),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(1, activation='sigmoid') # Выход: 1 — реальное фото, 0 — подделка
    ])
    return model

generator = build_generator()
discriminator = build_discriminator()

# ==========================================
# 3. ФУНКЦИИ ПОТЕРЬ И ОПТИМИЗАТОРЫ
# ==========================================
cross_entropy = tf.keras.losses.BinaryCrossentropy(from_logits=False)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

generator_optimizer = tf.keras.optimizers.Adam(1e-4)
discriminator_optimizer = tf.keras.optimizers.Adam(1e-4)

# ==========================================
# 4. ПРОЦЕДУРА ОБУЧЕНИЯ
# ==========================================
@tf.function
def train_step(images):
    noise = tf.random.normal([BATCH_SIZE, 100])
    
    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator(noise, training=True)
        
        real_output = discriminator(images, training=True)
        fake_output = discriminator(generated_images, training=True)
        
        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)
        
    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)
    
    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

def train(dataset, epochs):
    print("[3/5] Запуск состязательного обучения GAN (это может занять время)...")
    for epoch in range(epochs):
        for image_batch in dataset:
            train_step(image_batch)
        print(f'Эпоха {epoch + 1} из {epochs} завершена')

# Для быстроты выставим 10 эпох (в книге 50). Чтобы цифры были чёткими, нужно больше эпох.
EPOCHS = 10
train(train_dataset, EPOCHS)

# ==========================================
# 5. ГЕНЕРАЦИЯ И ОТОБРАЖЕНИЕ РЕЗУЛЬТАТОВ
# ==========================================
print("\n[4/5] Обучение завершено! Генерация новых изображений...")
def generate_and_show_images(model, test_input):
    predictions = model(test_input, training=False)
    fig = plt.figure(figsize=(4, 4))
    
    for i in range(predictions.shape[0]):
        plt.subplot(4, 4, i+1)
        # Переводим обратно из диапазона [-1, 1] в [0, 255] для отрисовки
        plt.imshow(predictions[i, :, :, 0] * 127.5 + 127.5, cmap='gray')
        plt.axis('off')
    
    plt.suptitle("Цифры, сгенерированные ИИ с нуля")
    plt.show()

# Генерируем сетку 4x4 из 16 случайных векторов шума
noise = tf.random.normal([16, 100])
print("[5/5] Открытие графического окна с результатами творчества ИИ...")
generate_and_show_images(generator, noise)
