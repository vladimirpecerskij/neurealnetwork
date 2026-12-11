import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. ГЕНЕРАЦИЯ ИСКУССТВЕННЫХ МАСОК И КАРТИНОК
# ==========================================
print("\n[1/4] Симуляция датасета для сегментации (Объекты-Квадраты)...")
np.random.seed(42)

NUM_SAMPLES = 200
IMG_HEIGHT, IMG_WIDTH = 64, 64

X_train_seg = np.zeros((NUM_SAMPLES, IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)
y_train_seg = np.zeros((NUM_SAMPLES, IMG_HEIGHT, IMG_WIDTH, 1), dtype=np.float32)

# Создаем простые картинки: на фоне случайным образом рисуем яркий квадрат (объект)
# А в маске (y) закрашиваем эту же область единицей (целевая маска объекта)
for i in range(NUM_SAMPLES):
    # Случайный размер и координаты квадрата
    size = np.random.randint(10, 30)
    x = np.random.randint(0, IMG_WIDTH - size)
    y = np.random.randint(0, IMG_HEIGHT - size)
    
    # Рисуем объект на картинке (с добавлением небольшого шума)
    X_train_seg[i, y:y+size, x:x+size, 0] = 1.0 + np.random.normal(0, 0.2, (size, size))
    # Рисуем идеальную маску для этого объекта
    y_train_seg[i, y:y+size, x:x+size, 0] = 1.0

# Разделяем на тренировочную и тестовую выборки
X_train, X_test = X_train_seg[:160], X_train_seg[160:]
y_train, y_test = y_train_seg[:160], y_train_seg[160:]

# ==========================================
# 2. СБОРКА НЕЙРОСЕТИ СЕГМЕНТАЦИИ (U-NET STYLE)
# ==========================================
print("[2/4] Конструирование архитектуры Энкодер-Декодер...")
model = models.Sequential([
    # --- ЭНКОДЕР (Извлечение признаков и сжатие) ---
    layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=(64, 64, 1)),
    layers.MaxPooling2D((2, 2), padding='same'), # Размер стал 32x32
    
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.MaxPooling2D((2, 2), padding='same'), # Размер стал 16x16
    
    # --- ДЕКОДЕР (Восстановление пространственного разрешения) ---
    # Conv2DTranspose плавно увеличивает картинку обратно
    layers.Conv2DTranspose(64, (3, 3), strides=(2, 2), activation='relu', padding='same'), # Назад к 32x32
    layers.Conv2DTranspose(32, (3, 3), strides=(2, 2), activation='relu', padding='same'), # Назад к 64x64
    
    # Финальный слой выдает маску: для каждого пикселя вероятность от 0 до 1 (Sigmoid)
    layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/4] Компиляция и запуск попиксельного обучения нейросети...")
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Обучаем модель 5 эпох
model.fit(X_train, y_train, epochs=5, batch_size=16, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# 4. СРАВНЕНИЕ РЕЗУЛЬТАТОВ (ВИЗУАЛИЗАЦИЯ)
# ==========================================
print("\n[4/4] Открытие окна демонстрации попиксельной сегментации...")
# Берем один тестовый образец и заставляем сеть построить маску
test_img = np.expand_dims(X_test[0], axis=0)
predicted_mask = model.predict(test_img, verbose=0)[0]

# Выводим три картинки для сравнения
plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(X_test[0].reshape(64, 64), cmap='gray')
plt.title("Что видит ИИ (Вход)")
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(y_test[0].reshape(64, 64), cmap='gray')
plt.title("Идеальная маска (Эталон)")
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(predicted_mask.reshape(64, 64), cmap='gray')
plt.title("Результат сегментации ИИ")
plt.axis('off')

plt.show()
