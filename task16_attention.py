import tensorflow as tf
import numpy as np

print("\n[1/3] Симуляция векторных представлений слов (Эмбеддингов)...")
# Допустим, у нас есть предложение из 3 слов, и каждое слово представлено вектором из 4 чисел
# Форма тензора: (размер_батча=1, длина_последовательности=3, размер_вектора=4)
np.random.seed(42)
sample_input = np.random.rand(1, 3, 4).astype(np.float32)

print("[2/3] Инициализация матриц весов для Queries, Keys и Values...")
# Создаем три полносвязных слоя без активации, которые проецируют входные слова
# в пространства Запросов (Q), Ключей (K) и Значений (V)
size_dim = 4

query_layer = tf.keras.layers.Dense(size_dim)
key_layer = tf.keras.layers.Dense(size_dim)
value_layer = tf.keras.layers.Dense(size_dim)

Q = query_layer(sample_input)
K = key_layer(sample_input)
V = value_layer(sample_input)

print("[3/3] Расчет математического механизма Scaled Dot-Product Attention...")

# Шаг 1: Скалярное произведение Запросов и Ключей (находим степень схожести каждого слова с каждым)
# Перемножаем матрицы Q и транспонированную K
matmul_qk = tf.matmul(Q, K, transpose_b=True)

# Шаг 2: Масштабирование (деление на корень из размерности векторов, чтобы градиенты не взрывались)
dk = tf.cast(tf.shape(K)[-1], tf.float32)
scaled_attention_logits = matmul_qk / tf.math.sqrt(dk)

# Шаг 3: Softmax (переводим полученные веса связей в нормализованные вероятности от 0 до 1)
attention_weights = tf.nn.softmax(scaled_attention_logits, axis=-1)

# Шаг 4: Умножаем веса внимания на матрицу Значений (V) для получения итогового контекстного вектора
output = tf.matmul(attention_weights, V)

print("\n========== МАТЕМАТИЧЕСКИЙ ОТЧЕТ СЛОЯ ВНИМАНИЯ ==========")
print("\n1. Матрица весов внимания (Attention Weights, форма 3x3):")
print(attention_weights.numpy()[0])
print("\n*Каждая строка показывает, сколько внимания (в процентах) ИИ уделяет другим словам при обработке текущего слова.*")

print("\n2. Выходной тензор слоя Self-Attention (форма 1x3x4):")
print(output.numpy())
print("=======================================================")
