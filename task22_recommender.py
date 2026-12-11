import numpy as np
import tensorflow as tf
import keras
from keras import layers, models, ops
import matplotlib.pyplot as plt

# ==========================================
# 1. ГЕНЕРАЦИЯ ДАННЫХ ОЦЕНОК (USER-ITEM INTERACTION)
# ==========================================
print("\n[1/4] Симуляция истории оценок пользователей для базы фильмов...")
np.random.seed(42)

NUM_USERS = 100
NUM_MOVIES = 50
NUM_RATINGS = 2000

# Генерируем случайные пары: Пользователь ИД -> Фильм ИД
user_ids = np.random.randint(0, NUM_USERS, NUM_RATINGS)
movie_ids = np.random.randint(0, NUM_MOVIES, NUM_RATINGS)

# Генерируем оценки от 1.0 до 5.0 звезд (нормализуем в диапазон [0, 1] для стабильности обучения)
ratings = np.random.randint(1, 6, NUM_RATINGS).astype(np.float32) / 5.0

# ==========================================
# 2. ПОСТРОЕНИЕ НЕЙРОСЕТИ С ДВУМЯ ВЕТКАМИ ЭМБЕДДИНГОВ
# ==========================================
print("[2/4] Проектирование двухвекторной архитектуры рекомендаций...")
embedding_size = 8

# Ветка пользователя
user_input = layers.Input(shape=(1,), name="user_input")
user_embedding = layers.Embedding(input_dim=NUM_USERS, output_dim=embedding_size, name="user_embedding")(user_input)
user_vec = layers.Flatten()(user_embedding)

# Ветка фильма
movie_input = layers.Input(shape=(1,), name="movie_input")
movie_embedding = layers.Embedding(input_dim=NUM_MOVIES, output_dim=embedding_size, name="movie_embedding")(movie_input)
movie_vec = layers.Flatten()(movie_embedding)

# Вычисляем скалярное произведение (схожесть) векторов пользователя и фильма через Keras 3 Ops
dot_product = layers.Dot(axes=1)([user_vec, movie_vec])

# Выходной нейрон с сигмоидой предсказывает оценку (вероятность близости от 0 до 1)
output = layers.Dense(1, activation="sigmoid")(dot_product)

model = models.Model(inputs=[user_input, movie_input], outputs=output)

# ==========================================
# 3. КОМПИЛЯЦИЯ И ОБУЧЕНИЕ ДВИЖКА
# ==========================================
print("[3/4] Компиляция и обучение рекомендательного ИИ...")
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# Обучаем модель 8 эпох
history = model.fit(
    x=[user_ids, movie_ids],
    y=ratings,
    epochs=8,
    batch_size=32,
    validation_split=0.1,
    verbose=1
)

# ==========================================
# 4. ПРОГНОЗИРОВАНИЕ ДЛЯ КОНКРЕТНОГО ЮЗЕРА
# ==========================================
print("\n[4/4] Запуск движка: Расчет рекомендации фильма для тестового пользователя...")

# Допустим, мы хотим узнать, какую оценку Пользователь №5 поставит Фильму №12
test_user = np.array([5])
test_movie = np.array([12])

predicted_rating_normalized = model.predict([test_user, test_movie], verbose=0)[0][0]
# Возвращаем оценку обратно к шкале от 1 до 5 звезд
predicted_rating = predicted_rating_normalized * 5.0

print(f"\n================ РЕЗУЛЬТАТ РЕКОМЕНДАЦИИ ================")
print(f"-> ИД Пользователя: {test_user[0]}")
print(f"-> ИД Фильма:       {test_movie[0]}")
print(f"-> Прогноз ИИ:      {predicted_rating:.2f} из 5.0 звезд ⭐️")
print("========================================================")

# Выводим график обучения системы
plt.figure(figsize=(7, 4))
plt.plot(history.history['loss'], label='Ошибка обучения (MSE)')
plt.plot(history.history['val_loss'], label='Ошибка валидации (MSE)')
plt.title('Процесс сходимости рекомендательного движка')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
