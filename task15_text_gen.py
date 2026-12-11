import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# ==========================================
# 1. ПОДГОТОВКА СИНТЕТИЧЕСКОГО ТЕКСТА
# ==========================================
print("\n[1/4] Подготовка текстовой базы данных для обучения генератора...")

# Создаем повторяющийся обучающий текст
text = "hello world! hello ai! hello deep learning! welcome to neural networks! " * 50
chars = sorted(list(set(text))) # Список всех уникальных символов
char_indices = dict((c, i) for i, c in enumerate(chars))
indices_char = dict((i, c) for i, c in enumerate(chars))

# Нарезаем текст на избыточные последовательности фиксированной длины
maxlen = 20
step = 3
sentences = []
next_chars = []

for i in range(0, len(text) - maxlen, step):
    sentences.append(text[i: i + maxlen])
    next_chars.append(text[i + maxlen])

# Векторизация: переводим буквы в формат One-Hot Encoding
X = np.zeros((len(sentences), maxlen, len(chars)), dtype=np.bool_)
y = np.zeros((len(sentences), len(chars)), dtype=np.bool_)

for i, sentence in enumerate(sentences):
    for t, char in enumerate(sentence):
        X[i, t, char_indices[char]] = 1
    y[i, char_indices[next_chars[i]]] = 1

# ==========================================
# 2. ПОСТРОЕНИЕ РЕКУРРЕНТНОЙ СЕТИ ГЕНЕРАЦИИ
# ==========================================
print("[2/4] Проектирование архитектуры текстового генератора на базе LSTM...")
model = models.Sequential([
    # LSTM слой принимает последовательность векторов символов
    layers.Input(shape=(maxlen, len(chars))),
    layers.LSTM(128),
    # Выходной слой выдает распределение вероятностей для следующего символа
    layers.Dense(len(chars), activation='softmax')
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/4] Компиляция и запуск обучения (5 эпох)...")
model.compile(optimizer='adam', loss='categorical_crossentropy')

# Обучаем модель
model.fit(X, y, batch_size=64, epochs=5, verbose=1)

# ==========================================
# 4. ПОСИМВОЛЬНАЯ ГЕНЕРАЦИЯ ТЕКСТА
# ==========================================
print("\n[4/4] Запуск творческого процесса генерации текста ИИ...")

# Берем стартовую фразу (длиной строго maxlen = 20 символов)
generated = "hello world! hello a"
print(f"--- Стартовая фраза (Seed): '{generated}'")
print("--- Сгенерированное продолжение: ", end="")

# Посимвольно генерируем следующие 40 символов
for i in range(40):
    x_pred = np.zeros((1, maxlen, len(chars)))
    for t, char in enumerate(generated):
        if char in char_indices:
            x_pred[0, t, char_indices[char]] = 1.0
            
    # Получаем распределение вероятностей букв от ИИ
    preds = model.predict(x_pred, verbose=0)[0]
    # Выбираем букву с максимальной вероятностью
    next_index = np.argmax(preds)
    next_char = indices_char[next_index]
    
    # Выводим букву в консоль без переноса строки
    print(next_char, end="", flush=True)
    
    # Сдвигаем окно текста вперед, добавляя новую букву
    generated = generated[1:] + next_char

print("\n\nГенерация завершена!")
