import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ АУДИОСИГНАЛОВ
# ==========================================
print("\n[1/4] Генерация тестовых аудиосигналов (Класс 0: Гул, Класс 1: Писк)...")
np.random.seed(42)

NUM_SAMPLES = 200
SAMPLE_RATE = 1000 # Частота дискретизации (1000 отсчетов в секунду)
DURATION = 1       # Длительность звука в секундах
TIME = np.linspace(0, DURATION, SAMPLE_RATE)

X_audio = np.zeros((NUM_SAMPLES, SAMPLE_RATE, 1), dtype=np.float32)
y_audio = np.zeros((NUM_SAMPLES, 1), dtype=np.float32)

for i in range(NUM_SAMPLES):
    if i < 100:
        # Класс 0: Низкочастотный гул (синусоида 10 Гц + случайный шум)
        signal = np.sin(2 * np.pi * 10 * TIME) + np.random.normal(0, 0.5, SAMPLE_RATE)
        y_audio[i] = 0.0
    else:
        # Класс 1: Высокочастотный писк (синусоида 80 Гц + случайный шум)
        signal = np.sin(2 * np.pi * 80 * TIME) + np.random.normal(0, 0.5, SAMPLE_RATE)
        y_audio[i] = 1.0
        
    X_audio[i, :, 0] = signal

# Разделяем на обучающую и тестовую выборку
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X_audio, y_audio, test_size=0.2, random_state=42)

# ==========================================
# 2. ПОСТРОЕНИЕ 1D СВЁРТОЧНОЙ НЕЙРОСЕТИ (1D CNN)
# ==========================================
print("[2/4] Проектирование одномерной свёрточной архитектуры (Conv1D) для аудио...")
# Вместо обычных слоев Conv2D мы используем Conv1D, так как звук — это одномерный временной поток
model = models.Sequential([
    layers.Conv1D(16, kernel_size=15, activation='relu', input_shape=(SAMPLE_RATE, 1)),
    layers.MaxPooling1D(pool_size=4),
    
    layers.Conv1D(32, kernel_size=10, activation='relu'),
    layers.MaxPooling1D(pool_size=4),
    
    layers.Flatten(),
    layers.Dense(32, activation='relu'),
    # 1 выход с сигмоидой для бинарной классификации типа звука
    layers.Dense(1, activation='sigmoid')
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/4] Компиляция и запуск обучения аудио-нейросети...")
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Обучаем 5 эпох
history = model.fit(X_train, y_train, epochs=5, batch_size=16, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# 4. ТЕСТИРОВАНИЕ И ВИЗУАЛИЗАЦИЯ СИГНАЛА
# ==========================================
print("\n[4/4] Тестирование ИИ и открытие окна визуализации звуковой волны...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Точность классификации аудиосигналов: {accuracy:.4f}")

# Выведем график одного из аудиосигналов, который только что проанализировал ИИ
plt.figure(figsize=(10, 4))
plt.plot(TIME[:200], X_test[0, :200, 0], color='blue') # Показываем первые 200 отсчетов звука
plt.title(f"Фрагмент звуковой волны в векторе времени (Истинный Класс: {int(y_test[0, 0])})")
plt.xlabel("Время (секунды)")
plt.ylabel("Амплитуда сигнала")
plt.grid(True)
plt.show()
