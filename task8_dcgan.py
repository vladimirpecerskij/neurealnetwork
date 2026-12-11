import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import os
import matplotlib.pyplot as plt

# ==========================================
# 0. СИМУЛЯЦИЯ И АВТОГЕНЕРАЦИЯ ДАННЫХ CELEBA
# ==========================================
print("\n[0/5] Создание временной папки и генерация тестовых картинок лиц...")
DATA_DIR = 'img_align_celeba/img_align_celeba'
os.makedirs(DATA_DIR, exist_ok=True)

# Генерируем 200 случайных цветных изображений, чтобы симулировать датасет
np.random.seed(42)
for i in range(200):
    # Создаем случайную текстуру 64x64x3 (RGB)
    random_face = np.random.randint(0, 256, (64, 64, 3), dtype=np.uint8)
    plt.imsave(os.path.join(DATA_DIR, f'face_{i:04d}.jpg'), random_face)

IMG_HEIGHT = 64
IMG_WIDTH = 64
BATCH_SIZE = 32 # Уменьшили батч для стабильности на виртуальной машине
BUFFER_SIZE = 200

# ==========================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ИЗОБРАЖЕНИЙ
# ==========================================
print("[1/5] Настройка конвейера данных TensorFlow Dataset...")
def load_image(image_path):
    image = tf.io.read_file(image_path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMG_HEIGHT, IMG_WIDTH])
    # Переводим пиксели в диапазон [-1, 1], критически важный для стабильности GAN
    image = (image - 127.5) / 127.5
    return image

image_paths = [os.path.join(DATA_DIR, img) for img in os.listdir(DATA_DIR)]
image_dataset = tf.data.Dataset.from_tensor_slices(image_paths)
image_dataset = image_dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
train_dataset = image_dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# ==========================================
# 2. АРХИТЕКТУРА МОЩНОГО ГЕНЕРАТОРА И ДИСКРИМИНАТОРA
# ==========================================
print("[2/5] Сборка глубоких свёрточных сетей (DCGAN)...")

def build_generator():
    model = models.Sequential([
        # Начальный слой разворачивает шум в уменьшенную карту признаков 8x8
        layers.Dense(8 * 8 * 256, use_bias=False, input_shape=(100,)),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        layers.Reshape((8, 8, 256)),
        
        # Постепенно увеличиваем картинку: 8x8 -> 16x16
        layers.Conv2DTranspose(128, (5, 5), strides=(2, 2), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        
        # 16x16 -> 32x32
        layers.Conv2DTranspose(64, (5, 5), strides=(2, 2), padding='same', use_bias=False),
        layers.BatchNormalization(),
        layers.LeakyReLU(),
        
        # Финальное увеличение: 32x32 -> 64x64 с 3 каналами цвета (RGB)
        layers.Conv2DTranspose(3, (5, 5), strides=(2, 2), padding='same', use_bias=False, activation='tanh')
    ])
    return model

def build_discriminator():
    model = models.Sequential([
        # Принимает цветные изображения размером 64x64x3
        layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same', input_shape=[64, 64, 3]),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        
        layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        
        layers.Conv2D(256, (5, 5), strides=(2, 2), padding='same'),
        layers.LeakyReLU(),
        layers.Dropout(0.3),
        
        layers.Flatten(),
        layers.Dense(1, activation='sigmoid') # 1 - похоже на лицо, 0 - фальшивка
    ])
    return model

generator = build_generator()
discriminator = build_discriminator()

# ==========================================
# 3. КОМПИЛЯЦИЯ, ФУНКЦИИ ПОТЕРЬ И ШАГ ТРЕНИРОВКИ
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

# ==========================================
# 4. ЗАПУСК СОСТЯЗАТЕЛЬНОГО ОБУЧЕНИЯ
# ==========================================
def train(dataset, epochs):
    print("[3/5] Запуск состязательного обучения цветной сети DCGAN...")
    for epoch in range(epochs):
        for image_batch in dataset:
            # Если батч меньше нужного размера (в конце датасета), пропускаем его для стабильности
            if image_batch.shape[0] == BATCH_SIZE:
                train_step(image_batch)
        print(f'Эпоха {epoch + 1} из {epochs} успешно завершена')

# Поставим 5 эпох для быстрой демонстрации работы тяжелой сети
EPOCHS = 5
train(train_dataset, EPOCHS)

# ==========================================
# 5. СГЕНЕРИРОВАТЬ ЦВЕТНЫЕ РЕЗУЛЬТАТЫ
# ==========================================
print("\n[4/5] Генерация финальной матрицы цветных изображений...")
noise = tf.random.normal([16, 100])
predictions = generator(noise, training=False)

print("[5/5] Открытие графического окна с результатами творчества DCGAN...")
fig = plt.figure(figsize=(4, 4))
for i in range(predictions.shape[0]):
    plt.subplot(4, 4, i+1)
    # Возвращаем пиксели обратно в диапазон [0, 255] и конвертируем в целые числа
    img_to_show = ((predictions[i] * 127.5 + 127.5).numpy()).astype(np.uint8)
    plt.imshow(img_to_show)
    plt.axis('off')

plt.suptitle("Цветные структуры, созданные ИИ")
plt.show()
