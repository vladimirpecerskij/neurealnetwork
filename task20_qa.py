import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ==========================================
# 1. ПОДГОТОВКА ДАННЫХ (БАЗА ЗНАНИЙ И ВОПРОСЫ)
# ==========================================
print("\n[1/4] Подготовка обучающих пар Контекст-Вопрос-Ответ...")

# Наш контекст всегда один: "ai is developed by programmers in California" (8 слов)
# Индексы слов: ai(0) is(1) developed(2) by(3) programmers(4) in(5) California(6)
context = "ai is developed by programmers in California"

# Генерируем тренировочные пары вопросов и правильных позиций ответов в контексте
# Вопрос 1: "who developed ai" -> Ответ: "programmers" (индекс слова: 4)
# Вопрос 2: "where is ai developed" -> Ответ: "California" (индекс слова: 6)

questions = [
    "who developed ai",
    "where is ai developed"
] * 100 # Размножаем датасет для обучения

# Координаты ответов: [индекс_начала, индекс_конца]
# Для "who..." ответ "programmers" занимает позицию [4, 4]
# Для "where..." ответ "California" занимает позицию [6, 6]
answers_pos = [[4, 4], [6, 6]] * 100

# Создаем общий токенайзер для вопросов и контекста
tokenizer = Tokenizer()
tokenizer.fit_on_texts([context] + questions)
vocab_size = len(tokenizer.word_index) + 1

# Переводим вопросы в числовые векторы одинаковой длины
X_seq = tokenizer.texts_to_sequences(questions)
X_pad = pad_sequences(X_seq, maxlen=5)

y_start = np.array([pos[0] for pos in answers_pos])
y_end = np.array([pos[1] for pos in answers_pos])

# ==========================================
# 2. СБОРКА СЕТИ С ДВУМЯ ВЫХОДАМИ (НАЧАЛО И КОНЕЦ)
# ==========================================
print("[2/4] Конструирование архитектуры Вопросно-Ответной нейросети...")

input_layer = layers.Input(shape=(5,))
embedding = layers.Embedding(input_dim=vocab_size, output_dim=16)(input_layer)
flat = layers.Flatten()(embedding)
dense = layers.Dense(32, activation='relu')(flat)

# Сеть разделяется на две ветки: одна ищет начало ответа, вторая — конец
start_output = layers.Dense(8, activation='softmax', name='start')(dense) # 8 возможных позиций слов
end_output = layers.Dense(8, activation='softmax', name='end')(dense)

model = models.Model(inputs=input_layer, outputs=[start_output, end_output])

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ
# ==========================================
print("[3/4] Компиляция и запуск обучения вопросно-контекстного анализа...")
model.compile(
    optimizer='adam',
    loss={'start': 'sparse_categorical_crossentropy', 'end': 'sparse_categorical_crossentropy'},
     metrics={'start': 'accuracy', 'end': 'accuracy'}
)

model.fit(X_pad, {'start': y_start, 'end': y_end}, epochs=10, batch_size=16, verbose=0)

# ==========================================
# 4. ТЕСТИРОВАНИЕ ИИ НА НОВОМ ВОПРОСЕ
# ==========================================
print("\n[4/4] Тестирование системы живым вопросом...")

# Задаем ИИ вопрос, которого не было в чистом виде при обучении (но слова те же)
user_question = "where is ai"
test_seq = tokenizer.texts_to_sequences([user_question])
test_padded = pad_sequences(test_seq, maxlen=5)

# Просим ИИ найти индексы ответа в контексте
pred_start, pred_end = model.predict(test_padded, verbose=0)

idx_start = np.argmax(pred_start)
idx_end = np.argmax(pred_end)

# Вытаскиваем слова из исходного контекста по найденным индексам
context_words = context.split()
# Защита от выхода за границы массива
idx_start = min(idx_start, len(context_words)-1)
idx_end = min(max(idx_end, idx_start), len(context_words)-1)

extracted_answer = context_words[idx_start : idx_end + 1]

print(f"\nБаза знаний (Контекст): '{context}'")
print(f"Вопрос пользователя: '{user_question}?'")
print(f"Найденный ИИ ответ:  '{' '.join(extracted_answer)}'")
print(f"(Координаты ответа в тексте: от слова №{idx_start} до слова №{idx_end})")
