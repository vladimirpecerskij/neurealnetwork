import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# 1. ПОДГОТОВКА ДАННЫХ И МАСКИРОВАНИЕ
# ==========================================
print("\n[1/4] Инициализация текстовых шаблонов и создание масок...")

# Обучающие фразы с четкой логикой
phrases = [
    "the cat sat on the mat",
    "the dog sat on the rug",
    "the bird flew in the sky",
    "the fish swam in the water",
    "the programmer wrote the code"
] * 40 # Размножим датасет для обучения

# Создаем словарь слов
tokenizer = Tokenizer(filters='')
tokenizer.fit_on_texts(phrases)
vocab_size = len(tokenizer.word_index) + 1

# Искусственно маскируем предпоследнее слово во всех фразах
# Например, "the cat sat on [MASK] mat"
processed_phrases = []
targets = []

for phrase in phrases:
    words = phrase.split()
    target_word = words[-2] # Слово, которое будем угадывать (напр. "the" или "in")
    targets.append(tokenizer.word_index[target_word])
    
    words[-2] = "[mask]" # Заменяем кодовым словом-маской
    processed_phrases.append(" ".join(words))

# Переводим тексты в числовые последовательности
sequences = tokenizer.texts_to_sequences(processed_phrases)
maxlen = 7
X_data = pad_sequences(sequences, maxlen=maxlen)
y_data = np.array(targets)

# ==========================================
# 2. ПОСТРОЕНИЕ МОДЕЛИ BERT-LIGHT
# ==========================================
print("[2/4] Проектирование архитектуры модели предсказания контекста...")
model = models.Sequential([
    layers.Input(shape=(maxlen,)),
    layers.Embedding(input_dim=vocab_size, output_dim=16),
    layers.Flatten(),
    layers.Dense(32, activation='relu'),
    # На выходе столько нейронов, сколько слов в нашем словаре
    layers.Dense(vocab_size, activation='softmax')
])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/4] Компиляция и запуск обучения заполнения пропусков...")
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.fit(X_data, y_data, epochs=8, batch_size=16, verbose=1)

# ==========================================
# 4. ТЕСТИРОВАНИЕ ИИ НА ПРОВЕРОЧНОЙ ФРАЗЕ
# ==========================================
print("\n[4/4] Проверка работы ИИ на новой замаскированной фразе...")

# Даем ИИ фразу: "the dog sat on [MASK] rug" (угадываем слово под маской)
test_phrase = "the dog sat on [mask] rug"
test_seq = tokenizer.texts_to_sequences([test_phrase])
test_padded = pad_sequences(test_seq, maxlen=maxlen)

# Делаем предсказание
prediction = model.predict(test_padded, verbose=0)
predicted_word_index = np.argmax(prediction)

# Ищем слово по его индексу в словаре обратно
predicted_word = "НЕИЗВЕСТНО"
for word, index in tokenizer.word_index.items():
    if index == predicted_word_index:
        predicted_word = word
        break

print(f"\nИсходный шаблон: 'the dog sat on [MASK] rug'")
print(f"Предсказание ИИ вместо [MASK]: '{predicted_word}'")
