import tensorflow as tf
from tensorflow.keras import layers, models
import keras_tuner as kt
import numpy as np

# ==========================================
# 1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ
# ==========================================
print("\n[1/4] Подготовка данных MNIST для автоматического подбора...")
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()
train_images = train_images.reshape((60000, 28 * 28)) / 255.0
test_images = test_images.reshape((10000, 28 * 28)) / 255.0

# Сократим выборку для теста, чтобы тюнинг прошел за полминуты
X_train, y_train = train_images[:2000], train_labels[:2000]
X_test, y_test = test_images[:500], test_labels[:500]

# ==========================================
# 2. ФУНКЦИЯ-КОНСТРУКТОР МОДЕЛИ С ВАРИАНТАМИ
# ==========================================
# Аргумент 'hp' (Hyperparameters) позволяет задавать диапазоны для выбора параметров
def build_model(hp):
    model = models.Sequential()
    
    # Тюнер выберет количество нейронов из вариантов: 32, 128 или 256
    hp_units = hp.Choice('units', values=[32, 128, 256])
    model.add(layers.Dense(units=hp_units, activation='relu', input_shape=(28 * 28,)))
    
    model.add(layers.Dense(10, activation='softmax'))
    
    # Тюнер выберет лучший шаг обучения из вариантов: 0.01, 0.001 или 0.0001
    hp_learning_rate = hp.Choice('learning_rate', values=[1e-2, 1e-3, 1e-4])
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=hp_learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ==========================================
# 3. НАСТРОЙКА И ЗАПУСК ПОИСКА (TUNER)
# ==========================================
print("[2/4] Инициализация алгоритма Random Search...")
tuner = kt.RandomSearch(
    build_model,
    objective='val_accuracy', # Ищем параметры, которые максимизируют точность на экзамене
    max_trials=3,             # Сколько случайных комбинаций параметров протестировать
    executions_per_trial=1,   # Сколько раз переобучать каждую комбинацию для проверки стабильности
    directory='my_tuner_dir', # Папка, куда сохранятся отчеты
    project_name='mnist_tuning'
)

print("[3/4] Запуск перебора комбинаций архитектуры...")
# Тюнер сам запустит обучение несколько раз, тестируя разные нейроны и learning rate
tuner.search(X_train, y_train, epochs=2, validation_data=(X_test, y_test), verbose=1)

# ==========================================
# 4. ПОДВЕДЕНИЕ ИТОГОВ ПОИСКА
# ==========================================
print("\n[4/4] Автоматический перебор завершен! Результаты:")
best_hps = tuner.get_best_hyperparameters(num_trials=1)[0]

print("\n================ ИДЕАЛЬНАЯ АРХИТЕКТУРА ИИ ================")
print(f"-> Лучшее количество нейронов в скрытом слое: {best_hps.get('units')}")
print(f"-> Лучший шаг обучения (learning rate) для Adam: {best_hps.get('learning_rate')}")
print("==========================================================")
