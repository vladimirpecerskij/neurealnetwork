import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ==========================================
# 1. ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ
# ==========================================
# Загружаем датасет MNIST (60 000 обучающих и 10 000 тестовых изображений)
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

# Нормализуем значения пикселей в диапазон [0, 1]
train_images_norm = train_images / 255.0
test_images_norm = test_images / 255.0

# Преобразуем двумерные изображения 28x28 в одномерные массивы (векторы) длиной 784
train_images_flat = train_images_norm.reshape((60000, 28 * 28))
test_images_flat = test_images_norm.reshape((10000, 28 * 28))

# Альтернативный вариант: Стандартизация данных с помощью StandardScaler
scaler = StandardScaler()
train_images_scaled = scaler.fit_transform(train_images_flat)
test_images_scaled = scaler.transform(test_images_flat)

# ==========================================
# 2. СОЗДАНИЕ И ОБУЧЕНИЕ БАЗОВОЙ МОДЕЛИ
# ==========================================
print("\n--- Обучение базовой модели ---")
model_base = models.Sequential([
    layers.Dense(512, activation='relu', input_shape=(28 * 28,)),
    layers.Dense(10, activation='softmax')
])

model_base.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Обучаем модель на нормализованных данных (5 эпох, батч 128)
model_base.fit(train_images_flat, train_labels, epochs=5, batch_size=128, verbose=1)

# Оценка точности базовой модели
test_loss, test_acc = model_base.evaluate(test_images_flat, test_labels, verbose=0)
print(f"Точность базовой модели на тестовых данных: {test_acc:.4f}")

# ==========================================
# 3. ВИЗУАЛИЗАЦИЯ ПРЕДСКАЗАНИЙ
# ==========================================
predictions = model_base.predict(test_images_flat, verbose=0)

def plot_image_predictions(images, labels, preds, num_images=10):
    plt.figure(figsize=(10, 5))
    for i in range(num_images):
        plt.subplot(2, 5, i + 1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        # Возвращаем форму 28x28 для корректного отображения
        plt.imshow(images[i].reshape(28, 28), cmap=plt.cm.binary)
        true_label = labels[i]
        pred_label = np.argmax(preds[i])
        
        # Подсвечиваем зеленым правильные и красным — ошибочные предсказания
        color = 'green' if true_label == pred_label else 'red'
        plt.xlabel(f"True: {true_label}\nPred: {pred_label}", color=color)
    plt.tight_layout()
    plt.show()

# Отобразим первые 10 цифровых изображений и результаты распознавания
print("\nОтображение графического окна с предсказаниями...")
plot_image_predictions(test_images_flat, test_labels, predictions)

# ==========================================
# 4. ЭКСПЕРИМЕНТЫ И УЛУЧШЕНИЯ ИЗ КНИГИ
# ==========================================

# Модификация А: Уменьшение количества нейронов (256) и Dropout (регуляризация)
print("\n--- Обучение модели с 256 нейронами и Dropout ---")
model_dropout = models.Sequential([
    layers.Dense(256, activation='relu', input_shape=(28 * 28,)),
    layers.Dropout(0.5), # Случайное отключение 50% нейронов для борьбы с переобучением
    layers.Dense(10, activation='softmax')
])
model_dropout.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_dropout.fit(train_images_flat, train_labels, epochs=5, batch_size=128, verbose=0)
_, acc_drop = model_dropout.evaluate(test_images_flat, test_labels, verbose=0)
print(f"Точность с Dropout: {acc_drop:.4f}")

# Модификация Б: Изменение функции активации на 'tanh' и оптимизатора на 'SGD'
print("\n--- Обучение модели с активацией Tanh и оптимизатором SGD ---")
model_tanh_sgd = models.Sequential([
    layers.Dense(512, activation='tanh', input_shape=(28 * 28,)),
    layers.Dense(10, activation='softmax')
])
model_tanh_sgd.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_tanh_sgd.compile(optimizer='sgd', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model_tanh_sgd.fit(train_images_flat, train_labels, epochs=5, batch_size=128, verbose=0)
_, acc_tanh = model_tanh_sgd.evaluate(test_images_flat, test_labels, verbose=0)
print(f"Точность с Tanh + SGD: {acc_tanh:.4f}")

# Модификация В: Обучение на стандартизированных данных (StandardScaler)
print("\n--- Обучение базовой модели на стандартизированных данных ---")
model_base.fit(train_images_scaled, train_labels, epochs=5, batch_size=128, verbose=0)
_, acc_scaled = model_base.evaluate(test_images_scaled, test_labels, verbose=0)
print(f"Точность после стандартизации данных: {acc_scaled:.4f}")