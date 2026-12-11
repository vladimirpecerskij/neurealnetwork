import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. СИМУЛЯЦИЯ КАСТОМНОГО ДАТАСЕТА ДЕТАЛЕЙ
# ==========================================
print("\n[1/5] Генерация кастомных изображений (Класс 0: Норма, Класс 1: Трещина)...")
np.random.seed(42)

# Перенос обучения чаще всего требует стандартный размер картинок (например, 224x224 пикселя)
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Генерируем случайные матрицы, имитирующие кастомный датасет из 100 картинок
X_custom = np.random.rand(100, 224, 224, 3).astype(np.float32)
# Первые 50 — нормальные детали, вторые 50 — с дефектом
y_custom = np.array([0]*50 + [1]*50)

# Разделяем на обучающую и тестовую выборку
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_custom, y_custom, test_size=0.2, random_state=42)

# ==========================================
# 2. ЗАГРУЗКА ПРЕДОБУЧЕННОЙ СЕТИ MOBILENETV2
# ==========================================
print("[2/5] Загрузка «умных» весов MobileNetV2 из репозитория Google...")
# include_top=False отрезает финальный классификатор Google (1000 классов ImageNet),
# оставляя только мощное «тело» сети, извлекающее признаки.
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights='imagenet'
)

# Замораживаем веса базовой модели, чтобы наше обучение не стёрло её опыт
base_model.trainable = False

# ==========================================
# 3. СБОРКА КОМБИНИРОВАННОЙ НЕЙРОСЕТИ
# ==========================================
print("[3/5] Конструирование кастомной головы классификатора...")
model = models.Sequential([
    base_model,
    # Пулинг усредняет пространственные признаки, переводя их в компактный вектор
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.2), # Защита от переобучения
    # 1 выходной нейрон с сигмоидой для бинарной классификации (0 или 1)
    layers.Dense(1, activation='sigmoid')
])

# ==========================================
# 4. КОМПИЛЯЦИЯ И КОРОТКОЕ ОБУЧЕНИЕ
# ==========================================
print("[4/5] Компиляция и обучение верхних слоев (дообучение займет мало времени)...")
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Обучаем всего 3 эпохи, так как базовые слои уже обучены экспертами Google
history = model.fit(
    X_train, y_train,
    epochs=3,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test)
)

# ==========================================
# 5. ЭКЗАМЕН И СТРОИТЕЛЬСТВО ОТЧЕТА
# ==========================================
print("\n[5/5] Финальная проверка качества Transfer Learning...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Точность распознавания дефектов на нашей новой сети: {accuracy:.4f}")

# Отображение графиков
plt.figure(figsize=(7, 4))
plt.plot(history.history['accuracy'], label='Точность обучения')
plt.plot(history.history['val_accuracy'], label='Точность валидации')
plt.title('Обучение кастомного слоя поверх MobileNetV2')
plt.xlabel('Эпоха')
plt.ylabel('Точность')
plt.legend()
plt.grid(True)
plt.show()
