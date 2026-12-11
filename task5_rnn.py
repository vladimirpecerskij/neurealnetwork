import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ==========================================
# 0. ГЕНЕРАЦИЯ ТЕСТОВОГО CSV ДЛЯ АКЦИЙ
# ==========================================
print("\n[0/5] Создание искусственного файла stock_prices.csv...")
np.random.seed(42)
# Симулируем случайное блуждание цены (акции) в течение 500 дней
days = 500
start_price = 100
price_changes = np.random.normal(0.1, 2, days) 
prices_sim = start_price + np.cumsum(price_changes)

df_sim = pd.DataFrame({
    'Date': pd.date_range(start='2022-01-01', periods=days),
    'Close': prices_sim
})
df_sim.to_csv('stock_prices.csv', index=False)

# ==========================================
# 1. ПОДГОТОВКА ДАННЫХ
# ==========================================
print("[1/5] Загрузка и нормализация временного ряда...")
data = pd.read_csv('stock_prices.csv')
prices = data['Close'].values.reshape(-1, 1)

# LSTM очень чувствительны к масштабу, сжимаем данные в диапазон [0, 1]
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_prices = scaler.fit_transform(prices)

# Функция для нарезки временных рядов на "окна" по 60 дней
def create_sequences(data, sequence_length):
    sequences = []
    targets = []
    for i in range(len(data) - sequence_length):
        sequences.append(data[i:i + sequence_length])
        targets.append(data[i + sequence_length])
    return np.array(sequences), np.array(targets)

sequence_length = 60  # На основе истории за 60 дней предсказываем 61-й день
X, y = create_sequences(scaled_prices, sequence_length)

# Перемешивать (shuffle=False) нельзя, так как это хронологическая последовательность!
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# ==========================================
# 2. ПОСТРОЕНИЕ МОДЕЛИ RNN (LSTM)
# ==========================================
print("[2/5] Проектирование архитектуры LSTM сети...")
model = models.Sequential([
    # Первый слой LSTM возвращает всю последовательность для передачи следующему слою
    layers.LSTM(50, return_sequences=True, input_shape=(sequence_length, 1)),
    # Второй слой LSTM возвращает только финальный вектор памяти
    layers.LSTM(50, return_sequences=False),
    layers.Dense(25),
    layers.Dense(1) # На выходе одно число — прогноз цены
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/5] Компиляция и обучение рекуррентной сети...")
model.compile(optimizer='adam', loss='mean_squared_error')
history = model.fit(X_train, y_train, batch_size=32, epochs=10, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# 4. СТРОИТЕЛЬСТВО ПРОГНОЗОВ И ВИЗУАЛИЗАЦИЯ
# ==========================================
print("[4/5] Расчет прогнозов и денормализация цен...")
predictions = model.predict(X_test, verbose=0)
# Возвращаем цены из диапазона [0,1] обратно к реальным долларам/рублям
predictions = scaler.inverse_transform(predictions)

print("[5/5] Отображение графика результатов прогнозирования...")
plt.figure(figsize=(10, 6))

# Отрисовка исторической части
train_len = len(scaled_prices) - len(y_test)
plt.plot(data.index[:train_len], prices[:train_len], color='blue', label='Исторические данные (Обучение)')
# Отрисовка реального продолжения
plt.plot(data.index[train_len:], prices[train_len:], color='orange', label='Истинные значения (Экзамен)')
# Отрисовка того, что предсказал наш ИИ
plt.plot(data.index[train_len:], predictions, color='red', linestyle='--', label='Прогнозы нейросети')

plt.xlabel('Дни')
plt.ylabel('Цена акции')
plt.title('Анализ временных рядов с помощью LSTM')
plt.legend()
plt.grid(True)
plt.show()
