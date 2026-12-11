import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ==========================================
# 1. ГЕНЕРАЦИЯ ДАТАСЕТА С КООРДИНАТАМИ РАМОК
# ==========================================
print("\n[1/4] Симуляция датасета для детекции (Случайные Квадраты)...")
np.random.seed(42)

NUM_SAMPLES = 300
IMG_SIZE = 64

X_data = np.zeros((NUM_SAMPLES, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
y_boxes = np.zeros((NUM_SAMPLES, 4), dtype=np.float32) # Координаты: [x, y, w, h]

for i in range(NUM_SAMPLES):
    # Генерируем случайный размер и положение квадрата
    w = np.random.randint(10, 25)
    h = w # Пусть пока будет ровный квадрат
    x = np.random.randint(0, IMG_SIZE - w)
    y = np.random.randint(0, IMG_SIZE - h)
    
    # Рисуем объект на картинке
    X_data[i, y:y+h, x:x+w, 0] = 1.0
    
    # Нормализуем координаты рамки в диапазон [0, 1] (критически важно для нейросетей)
    y_boxes[i] = [x / IMG_SIZE, y / IMG_SIZE, w / IMG_SIZE, h / IMG_SIZE]

# Разделяем на обучение и тест
X_train, X_test = X_data[:240], X_data[240:]
y_train, y_test = y_boxes[:240], y_boxes[240:]

# ==========================================
# 2. СБОРКА НЕЙРОСЕТИ С ДВУМЯ ВЫХОДАМИ (REGRESSION)
# ==========================================
print("[2/4] Проектирование свёрточной архитектуры для регрессии координат...")
model = models.Sequential([
    layers.Conv2D(16, (3, 3), activation='relu', input_shape=(64, 64, 1)),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    # Выходной слой имеет 4 нейрона (без функции активации или с sigmoid, 
    # так как мы предсказываем непрерывные координаты от 0 до 1)
    layers.Dense(4, activation='sigmoid')
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/4] Компиляция и запуск обучения (минимизация среднеквадратичной ошибки MSE)...")
# Используем 'mse' (Mean Squared Error), так как нам нужно подогнать числа координат как можно точнее
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

history = model.fit(X_train, y_train, epochs=8, batch_size=16, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# 4. ПРОВЕРКА РАБОТЫ И ОТРИСОВКА РАМОК
# ==========================================
print("\n[4/4] Открытие графического окна с результатами детекции...")
# Возьмем одну тестовую картинку и получим предсказание рамки от ИИ
sample_idx = 0
test_img = np.expand_dims(X_test[sample_idx], axis=0)
pred_box = model.predict(test_img, verbose=0)[0]

# Восстанавливаем реальные пиксельные координаты из нормализованных
x_p, y_p, w_p, h_p = pred_box * IMG_SIZE
x_t, y_t, w_t, h_t = y_test[sample_idx] * IMG_SIZE

fig, ax = plt.subplots(1, figsize=(6, 6))
ax.imshow(X_test[sample_idx].reshape(64, 64), cmap='gray')

# Рисуем зеленую рамку (Идеал из датасета)
rect_true = patches.Rectangle((x_t, y_t), w_t, h_t, linewidth=2, edgecolor='g', facecolor='none', label='Эталон')
# Рисуем красную пунктирную рамку (То, что насчитал ИИ)
rect_pred = patches.Rectangle((x_p, y_p), w_p, h_p, linewidth=2, edgecolor='r', linestyle='--', facecolor='none', label='Предсказание ИИ')

ax.add_patch(rect_true)
ax.add_patch(rect_pred)
plt.legend()
plt.title("Детекция объектов: Определение Bounding Box")
plt.show()
