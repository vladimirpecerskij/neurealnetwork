import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from flask import Flask, request, jsonify
import threading
import time
import json

# ==========================================
# 0. ПОДГОТОВКА И СОХРАНЕНИЕ ТЕСТОВОЙ МОДЕЛИ
# ==========================================
print("\n[0/4] Быстрое создание и сохранение базовой модели ИИ...")
# Создаем простую модель для распознавания цифр 28x28 (как в Задаче №1)
model_to_save = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Flatten(),
    layers.Dense(32, activation='relu'),
    layers.Dense(10, activation='softmax')
])
model_to_save.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
# Сохраняем её в стандартном формате Keras (.h5)
MODEL_PATH = 'my_mnist_model.h5'
model_to_save.save(MODEL_PATH)

# ==========================================
# 1. ЗАГРУЗКА МОДЕЛИ И НАСТРОЙКА FLASK API
# ==========================================
print("[1/4] Инициализация веб-сервера Flask и загрузка сохраненного ИИ...")
model = tf.keras.models.load_model(MODEL_PATH)

app = Flask(__name__)

# Маршрут для проверки того, что сервер вообще живой
@app.route('/', methods=['GET'])
def home():
    return "API для предсказаний работает! Сервер активен."

# Маршрут для предсказаний нейросети
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Получаем данные в формате JSON из POST-запроса
        data = request.get_json()
        
        # Извлекаем массив пикселей картинки
        image_list = data['image']
        
        # Преобразуем список обратно в NumPy-массив и подгоняем под форму (1, 28, 28, 1)
        # где 1 — это размер батча (одна картинка)
        image_data = np.array(image_list).reshape((1, 28, 28, 1))
        
        # Заставляем нейросеть сделать предсказание
        prediction = model.predict(image_data, verbose=0)
        
        # Находим класс (цифру) с наибольшей вероятностью
        predicted_digit = int(np.argmax(prediction[0]))
        
        # Возвращаем ответ клиенту в формате JSON
        return jsonify({
            'status': 'success',
            'predicted_digit': predicted_digit,
            'probabilities': prediction[0].tolist()
        })
        
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

# ==========================================
# 2. ФУНКЦИЯ ДЛЯ ЗАПУСКА СЕРВЕРА
# ==========================================
def run_server():
    # Запускаем Flask на локальном хосте на порту 5000
    app.run(host='127.0.0.1', port=5000, debug=False, use_reloader=False)

# ==========================================
# 3. АВТОМАТИЧЕСКИЙ ТЕСТ КЛИЕНТА (ДЛЯ ПРОВЕРКИ API)
# ==========================================
def run_client_test():
    # Ждем 2 секунды, чтобы сервер успел запуститься в параллельном потоке
    time.sleep(2)
    print("\n[3/4] Автоматический тест: Имитируем отправку картинки на наш REST API...")
    
    import urllib.request
    
    # Создаем фейковую "картинку" (массив 28x28 из случайных пикселей от 0.0 до 1.0)
    fake_image = np.random.rand(28, 28, 1).tolist()
    
    # Формируем JSON-тело запроса
    payload = json.dumps({'image': fake_image}).encode('utf-8')
    
    req = urllib.request.Request(
        'http://127.0.0', 
        data=payload, 
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    
    try:
        # Отправляем запрос на наш сервер
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            print("\n[4/4] 🎉 ОТВЕТ ОТ НАШЕГО ИИ СЕРВЕРА УСПЕШНО ПОЛУЧЕН:")
            print(json.dumps(result, indent=4))
    except Exception as e:
        print(f"Ошибка при отправке тестового запроса: {e}")
        
    print("\nТест завершен. Для остановки веб-сервера нажмите Ctrl + C в терминале.")

# ==========================================
# 4. ЗАПУСК ВСЕЙ СИСТЕМЫ В ДВА ПОТОКА
# ==========================================
if __name__ == '__main__':
    # 1. Запускаем клиентский тест в фоновом потоке
    client_thread = threading.Thread(target=run_client_test)
    client_thread.start()
    
    # 2. Запускаем веб-сервер в основном потоке
    print("[2/4] Запуск веб-сервера Flask...")
    run_server()
