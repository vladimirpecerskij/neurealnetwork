import tensorflow as tf
from tensorflow.keras import datasets, layers, models
import matplotlib.pyplot as plt

# ==========================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==========================================
print("\n[1/4] Загрузка данных CIFAR-10...")
(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

# Нормализуем данные, чтобы ускорить процесс сходимости весов
train_images, test_images = train_images / 255.0, test_images / 255.0

# ==========================================
# 2. ПОСТРОЕНИЕ БОЛЕЕ СЛОЖНОЙ CNN
# ==========================================
print("[2/4] Создание углубленной архитектуры сети...")
model = models.Sequential([
    # Первый блок: 32 фильтра для поиска первичных геометрических линий
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),
    
    # Второй блок: Увеличиваем до 64 фильтров для сборки линий в текстуры
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    # Третий блок: Еще один слой на 64 фильтра для извлечения сложных форм
    layers.Conv2D(64, (3, 3), activation='relu'),
    
    # Переходим к классификации: выравниваем 3D слои в 1D вектор
    layers.Flatten(),
    
    # Полносвязный слой для обучения нелинейным комбинациям признаков
    layers.Dense(64, activation='relu'),
    
    # Выходной слой (from_logits=True означает, что мы передаем сырые значения,
    # а функцию потерь настроим на их прием, что математически более стабильно)
    layers.Dense(10)
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ МОДЕЛИ
# ==========================================
print("[3/4] Компиляция и обучение глубокой модели (10 эпох)...")
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# Обучаем модель и сохраняем историю
history = model.fit(
    train_images, 
    train_labels, 
    epochs=10, 
    validation_data=(test_images, test_labels),
    batch_size=64
)

# ==========================================
# 4. ОЦЕНКА И ТЕСТИРОВАНИЕ ГЛУБОКОЙ CNN
# ==========================================
print("\n[4/4] Финальный экзамен для углубленной нейросети...")
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=2)
print(f'\nТочность сложной CNN на тестовых данных: {test_acc:.4f}')

# Отображение графиков точности обучения и валидации
plt.figure(figsize=(8, 5))
plt.plot(history.history['accuracy'], label='Точность на обучающем наборе')
plt.plot(history.history['val_accuracy'], label='Точность на валидационном наборе')
plt.xlabel('Эпоха')
plt.ylabel('Точность')
plt.title('Процесс обучения углубленной CNN')
plt.legend(loc='lower right')
plt.grid(True)
plt.show()
