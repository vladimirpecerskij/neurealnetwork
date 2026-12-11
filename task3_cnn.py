import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ЦВЕТНЫХ ДАННЫХ
# ==========================================
print("\n[1/4] Загрузка датасета CIFAR-10 (цветные картинки)...")
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

# Нормализуем пиксели (в цветных картинках три канала: Красный, Зеленый, Синий)
train_images, test_images = train_images / 255.0, test_images / 255.0

# Названия классов для наглядности
class_names = ['самолет', 'автомобиль', 'птица', 'кошка', 'олень',
               'собака', 'лягушка', 'лошадь', 'корабль', 'грузовик']

# ==========================================
# 2. СБОРКА СВЁРТОЧНОЙ НЕЙРОСЕТИ (CNN)
# ==========================================
print("[2/4] Проектирование архитектуры CNN...")
model = models.Sequential([
    # Первый свёрточный слой ищет простые линии (вход: 32x32 пикселя, 3 цветовых канала)
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)), # Сжимает картинку, оставляя самые важные признаки
    
    # Второй и третий слои комбинируют линии в сложные формы (текстуры, углы)
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    
    # Сглаживание 3D-карты признаков в 1D-вектор для финальной классификации
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax') # 10 выходов для 10 классов животных и машин
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ МОДЕЛИ
# ==========================================
print("[3/4] Компиляция и запуск обучения на 10 эпох (это может занять пару минут)...")
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Обучаем 10 эпох. Сохраняем историю обучения для графика.
history = model.fit(train_images, train_labels, epochs=10, validation_data=(test_images, test_labels), batch_size=64)

# ==========================================
# 4. ОЦЕНКА КАЧЕСТВА И СТРОИТЕЛЬСТВО ГРАФИКА
# ==========================================
print("\n[4/4] Тестирование обученной нейросети...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f"\nТочность свёрточной сети на тестовых объектах: {test_acc:.4f}")

# Выводим график того, как сеть училась с каждой эпохой
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Точность при обучении (Train)')
plt.plot(history.history['val_accuracy'], label='Точность на экзамене (Validation)')
plt.xlabel('Эпоха')
plt.ylabel('Точность (Accuracy)')
plt.ylim([0, 1])
plt.legend(loc='lower right')
plt.title('График процесса обучения CNN')
plt.grid(True)
plt.show()
