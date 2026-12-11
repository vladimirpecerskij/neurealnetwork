import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ==========================================
# 0. ГЕНЕРАЦИЯ ТЕСТОВОГО CSV С ТЕКСТАМИ
# ==========================================
print("\n[0/5] Создание искусственного датасета sentiment_data.csv...")
# Генерируем простые шаблоны отзывов (1 - позитивный, 0 - негативный)
good_reviews = ["This movie was great and wonderful", "I loved this film so much", "Amazing acting and great plot"] * 100
bad_reviews = ["I did not like this movie at all", "Worst film ever terrible acting", "This movie was boring and awful"] * 100

texts_sim = good_reviews + bad_reviews
labels_sim = [1] * len(good_reviews) + [0] * len(bad_reviews)

df_sim = pd.DataFrame({'text': texts_sim, 'sentiment': labels_sim})
df_sim.to_csv('sentiment_data.csv', index=False)

# ==========================================
# 1. ПОДГОТОВКА И ТОКЕНИЗАЦИЯ ТЕКСТА
# ==========================================
print("[1/5] Загрузка и токенизация текстовых данных...")
data = pd.read_csv('sentiment_data.csv')
texts = data['text'].values
labels = data['sentiment'].values

# Создаем Токенайзер, который выберет до 10 000 самых частых слов
tokenizer = Tokenizer(num_words=10000)
tokenizer.fit_on_texts(texts)
# Переводим слова в последовательности чисел (например, "This movie" ->)
sequences = tokenizer.texts_to_sequences(texts)

# Ограничиваем длину каждого отзыва до 100 слов (дописываем нули, если отзыв короче)
maxlen = 100
X = pad_sequences(sequences, maxlen=maxlen)

# Разделяем на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42)

# ==========================================
# 2. ПОСТРОЕНИЕ СЕТИ LSTM ДЛЯ ТЕКСТА
# ==========================================
print("[2/5] Проектирование архитектуры текстовой LSTM сети...")
model = models.Sequential([
    # Слой Embedding превращает индексы слов в плотные векторы размерности 128
    layers.Embedding(input_dim=10000, output_dim=128, input_length=maxlen),
    # Первый слой LSTM возвращает последовательность для обработки вторым слоем
    layers.LSTM(128, return_sequences=True),
    # Второй слой LSTM выдает финальный контекстный вектор
    layers.LSTM(128, return_sequences=False),
    # Выходной нейрон с сигмоидой выдает число от 0 до 1 (вероятность позитивного отзыва)
    layers.Dense(1, activation='sigmoid')
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/5] Компиляция и запуск обучения текстовой нейросети...")
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Обучаем модель 5 эпох (в книге 10, но для теста уменьшим, чтобы ускорить процесс)
history = model.fit(X_train, y_train, epochs=5, batch_size=32, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# 4. ОЦЕНКА И ТЕСТИРОВАНИЕ
# ==========================================
print("\n[4/5] Тестирование ИИ на скрытых отзывах...")
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f'Точность распознавания настроения текста: {accuracy:.4f}')

# ==========================================
# 5. ПРОВЕРКА НА СОБСТВЕННОМ ОТЗЫВЕ
# ==========================================
print("\n[5/5] Интерактивный тест нейросети...")
my_review = ["This movie was great"]
my_seq = tokenizer.texts_to_sequences(my_review)
my_padded = pad_sequences(my_seq, maxlen=maxlen)
prediction = model.predict(my_padded, verbose=0)[0][0]

sentiment = "ПОЛОЖИТЕЛЬНЫЙ" if prediction > 0.5 else "ОТРИЦАТЕЛЬНЫЙ"
print(f"Отзыв: '{my_review[0]}'")
print(f"Анализ ИИ: Это {sentiment} отзыв! (Уверенность: {prediction:.2f})")
