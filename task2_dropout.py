import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
import numpy as np

# 1. Загрузка данных
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape((60000, 28 * 28)) / 255.0
test_images = test_images.reshape((10000, 28 * 28)) / 255.0

print("\n--- Обучение продвинутой модели (L2 Регуляризация + Dropout) ---")

# 2. Создание сети со штрафами L2 и слоем Dropout
model = models.Sequential([
    # kernel_regularizer добавляет штраф за слишком большие веса, чтобы сеть не "накручивала" себя
    layers.Dense(512, activation='relu', input_shape=(28 * 28,), kernel_regularizer=regularizers.l2(0.001)),
    
    # Dropout(0.5) во время каждой итерации обучения случайно "выключает" половину нейронов.
    # Это заставляет сеть быть устойчивой к шуму и не полагаться на отдельные пиксели.
    layers.Dropout(0.5), 
    
    layers.Dense(10, activation='softmax')
])

# 3. Компиляция и обучение
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Обучаем 5 эпох
model.fit(train_images, train_labels, epochs=5, batch_size=128)

# 4. Проверка качества
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"\nФинальная точность улучшенной модели: {test_acc:.4f}")
