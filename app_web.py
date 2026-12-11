import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from flask import Flask, request, jsonify, render_template
import os

# Сначала быстро обучим и сохраним стабильную MNIST модель, если её вдруг нет в папке
MODEL_PATH = 'my_stable_mnist_model.h5'
if not os.path.exists(MODEL_PATH):
    print("\nПодготовка базовой нейросети для веб-приложения...")
    (train_images, train_labels), _ = tf.keras.datasets.mnist.load_data()
    train_images = train_images.reshape((60000, 28, 28, 1)) / 255.0
    
    model_mnist = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])
    model_mnist.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    model_mnist.fit(train_images, train_labels, epochs=3, batch_size=128, verbose=0)
    model_mnist.save(MODEL_PATH)

# Загружаем ИИ
print("Загрузка нейросети в веб-сервер...")
ai_model = tf.keras.models.load_model(MODEL_PATH)

app = Flask(__name__)

@app.route('/')
def home():
    # Отдает созданную HTML-страницу из папки templates
    return render_template('index.html')

@app.route('/predict_web', methods=['POST'])
def predict_web():
    data = request.get_json()
    image_list = data['image']
    
    # Преобразуем одномерный массив из 784 пикселей, присланный с сайта, в форму (1, 28, 28, 1)
    image_data = np.array(image_list).reshape((1, 28, 28, 1))
    
    # Прогноз ИИ
    prediction = ai_model.predict(image_data, verbose=0)
    predicted_digit = int(np.argmax(prediction))
    
    return jsonify({'predicted_digit': predicted_digit})

if __name__ == '__main__':
    print("\n🚀 Веб-сайт успешно запущен! Откройте браузер по адресу: http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000)
