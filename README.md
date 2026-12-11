# 🐍 120 практических задач: Создавай нейросети (Джейд Картер)

Практический репозиторий с решениями и примерами архитектур нейронных сетей на **Python**, **TensorFlow / Keras**, **PyTorch**, **Transformers (Hugging Face)** и **Scikit-learn** по книге Джейда Картера *«120 практических задач. Создавай нейросети»*.

![Python](https://shields.io)
![TensorFlow](https://shields.io)
![PyTorch](https://shields.io)
![HuggingFace](https://shields.io)

---

## 🛠 Технологический стек

* **Глубокое обучение (Deep Learning):** TensorFlow, Keras, PyTorch
* **Компьютерное зрение (CV):** OpenCV (`cv2`), Pillow, MobileNetV2, ResNet50, VGG16/19, InceptionV3, EfficientNet, U-Net, Mask R-CNN, YOLO/SSD
* **Обработка естественного языка (NLP):** Hugging Face `transformers` (BERT, GPT-2/3, T5, MarianMT), NLTK, `Tokenizer`
* **Аудио и речь:** `librosa`, `SpeechRecognition`, Tacotron 2, WaveNet / WaveGlow
* **Анализ данных и классический ML:** NumPy, Pandas, Scikit-learn, XGBoost, Statsmodels (SARIMA, Holt-Winters), Surprise, NetworkX
* **Деплой и визуализация:** Flask (REST API), Gunicorn, Matplotlib, Seaborn, WordCloud

---

---

## 💻 Реализованные скрипты, веб-приложение и графики в репозитории

### Практические задачи и модели (`Python`)

| Задача / Тема | Файл с кодом | Датасет / Артефакт | График обучения |
| :--- | :--- | :--- | :--- |
| **1. Полносвязная сеть (MNIST MLP)** | [`ex1.py`](ex1.py) | [`my_mnist_model.h5`](my_mnist_model.h5), [`my_stable_mnist_model.h5`](my_stable_mnist_model.h5) | [`Figure_1.png`](Figure_1.png) |
| **2. Регуляризация и Dropout** | [`task2_dropout.py`](task2_dropout.py) | — | [`Figure_2.png`](Figure_2.png) |
| **3. Свёрточная сеть (CNN CIFAR-10)** | [`task3_cnn.py`](task3_cnn.py) | — | [`Figure_3.png`](Figure_3.png) |
| **4. Глубокая многослойная CNN** | [`task4_deep_cnn.py`](task4_deep_cnn.py) | — | — |
| **5. Рекуррентная сеть (RNN / LSTM)** | [`task5_rnn.py`](task5_rnn.py) | [`stock_prices.csv`](stock_prices.csv) | — |
| **6. Анализ тональности текста** | [`task6_sentiment.py`](task6_sentiment.py) | [`sentiment_data.csv`](sentiment_data.csv) | — |
| **7. Генеративная сеть (GAN MNIST)** | [`task7_gan.py`](task7_gan.py) | — | [`Figure_7.png`](Figure_7.png) |
| **8. Глубокая свёрточная GAN (DCGAN)** | [`task8_dcgan.py`](task8_dcgan.py) | [`img_align_celeba/`](img_align_celeba/) | [`Figure_8.png`](Figure_8.png) |
| **9. REST API для инференса модели** | [`task9_api.py`](task9_api.py) | — | — |
| **10. Transfer Learning** | [`task10_transfer.py`](task10_transfer.py) | — | [`Figure_10.png`](Figure_10.png) |
| **11. Сегментация изображений (U-Net)** | [`task11_segmentation.py`](task11_segmentation.py) | — | [`Figure_11.png`](Figure_11.png) |
| **12. Обучение с подкреплением (Q-Learning)** | [`task12_qlearning.py`](task12_qlearning.py) | — | — |
| **13. Детекция объектов (Object Detection)** | [`task13_detection.py`](task13_detection.py) | — | [`Figure_13.png`](Figure_13.png) |
| **14. Классификация аудиоспектрограмм** | [`task14_audio.py`](task14_audio.py) | — | [`Figure_14.png`](Figure_14.png) |
| **15. Генерация текста (Text Generation)** | [`task15_text_gen.py`](task15_text_gen.py) | — | — |
| **16. Механизм внимания (Attention)** | [`task16_attention.py`](task16_attention.py) | — | — |
| **17. Подбор гиперпараметров (Keras Tuner)** | [`task17_tuner.py`](task17_tuner.py) | — | — |
| **18. Маскированное языковое моделирование (MLM)** | [`task18_mlm.py`](task18_mlm.py) | — | — |
| **19. Поиск аномалий (Autoencoder)** | [`task19_anomalies.py`](task19_anomalies.py) | — | [`Figure_19.png`](Figure_19.png) |
| **20. Система вопрос-ответ (QA)** | [`task20_qa.py`](task20_qa.py) | — | — |
| **21. Вариационный автоэнкодер (VAE)** | [`task21_vae.py`](task21_vae.py) | — | [`Figure_21.png`](Figure_21.png) |
| **22. Рекомендательная система** | [`task22_recommender.py`](task22_recommender.py) | — | [`Figure_22.png`](Figure_22.png) |
| **24. Интеграция с LLM (API / HF / Local)** | [`task24_llm_api.py`](task24_llm_api.py), [`task24_hf_api.py`](task24_hf_api.py), [`task24_local_llm.py`](task24_local_llm.py) | — | — |
| **Веб-приложение с интерфейсом** | [`app_web.py`](app_web.py) | [`templates/`](templates/) | — |

### Примеры визуализации результатов

| Классификация (MLP) | Генерация цифр (GAN) | Генерация лиц (DCGAN) |
| :---: | :---: | :---: |
| ![MLP](Figure_1.png) | ![GAN](Figure_7.png) | ![DCGAN](Figure_8.png) |

| Сегментация (U-Net) | Поиск аномалий | Вариационный автоэнкодер (VAE) |
| :---: | :---: | :---: |
| ![UNet](Figure_11.png) | ![Anomalies](Figure_19.png) | ![VAE](Figure_21.png) |


## 📚 Полный каталог 120 практических задач

### 1. Базовые нейронные сети, регуляризация и основы CV / NLP (Задачи 1–10)

| № | Название задачи | Архитектура / Метод | Ключевые инструменты |
| :-: | :--- | :--- | :--- |
| **1** | Классификация рукописных цифр (MNIST) | Полносвязная сеть (MLP) | `Keras Sequential`, `Dense`, `ReLU`, `Softmax` |
| **2** | Повышение точности классификации | Регуляризация L2 и Dropout | `regularizers.l2`, `Dropout(0.5)` |
| **3** | Распознавание изображений CIFAR-10 | Свёрточная сеть (CNN) | `Conv2D`, `MaxPooling2D`, `Flatten` |
| **4** | Углубленная классификация изображений | Многослойная CNN | Блоки `Conv2D` + `MaxPooling2D` + `Dense` |
| **5** | Прогнозирование цен на акции | Рекуррентная сеть (RNN / LSTM) | `LSTM`, `MinMaxScaler` |
| **6** | Анализ настроений в текстах | Текстовая LSTM-сеть | `Embedding`, `Tokenizer`, `pad_sequences` |
| **7** | Генерация рукописных цифр (MNIST) | Генеративно-состязательная сеть (GAN) | `Conv2DTranspose`, `BatchNormalization`, `LeakyReLU` |
| **8** | Генерация реалистичных изображений лиц (CelebA) | Глубокая свёрточная GAN (DCGAN) | `GradientTape`, `Conv2DTranspose` |
| **9** | Развертывание модели в продакшн | REST API для инференса | `Flask`, `Gunicorn`, `/predict` |
| **10** | Комбинация моделей для повышения точности | Ансамбли (Bagging, Boosting, Voting) | `RandomForest`, `GradientBoosting`, `VotingClassifier` |

### 2. Последовательности, аудио, трансформеры и мультимодальные модели (Задачи 11–30)

| № | Название задачи | Архитектура / Метод | Ключевые инструменты |
| :-: | :--- | :--- | :--- |
| **11** | Классификация новостных статей | RNN + пространственный отсев | `Embedding`, `SpatialDropout1D`, `LSTM` |
| **12** | Уменьшение размерности и сжатие данных | Автоэнкодер (Autoencoder) | `Encoder` / `Decoder`, `binary_crossentropy` |
| **13** | Распознавание речи (аудио в текст) | Гибридная сеть CNN + LSTM | MFCC-спектрограммы, `Conv2D`, `LSTM` |
| **14** | Поиск аномалий в финансовых транзакциях | Автоэнкодер (порог ошибки MSE) | `Dense`, `np.percentile(mse, 95)` |
| **15** | Прогнозирование погоды | Многослойная LSTM с Dropout | `LSTM`, `MinMaxScaler`, скользящее окно |
| **16** | Машинный перевод текста | Seq2Seq (Encoder–Decoder) | `Embedding`, `LSTM(return_state=True)` |
| **17** | Классификация медицинских изображений (рентген, КТ, МРТ) | Глубокая CNN | `Conv2D`, `MaxPooling2D`, `Dropout` |
| **18** | Синтез и генерация текста | Генеративная LSTM-сеть | `Embedding`, двухслойный `LSTM` |
| **19** | Определение стиля текста | Одномерная свёрточная сеть | `Embedding`, `Conv1D`, `GlobalMaxPooling1D` |
| **20** | Рекомендация фильмов | Коллаборативная фильтрация | `Embedding`, скалярное произведение (`Dot`) |
| **21** | Генерация мелодий по заданному стилю | Трёхслойная LSTM-сеть | MIDI-последовательности, `LSTM`, `Softmax` |
| **22** | Обнаружение и классификация объектов | Многослойная CNN | `Conv2D`, `MaxPooling2D`, `Dropout` |
| **23** | Определение пола и возраста по фото | Transfer Learning (Multi-output) | `MobileNetV2` (ImageNet), два выхода `Softmax` |
| **24** | Выявление спама в сообщениях | Рекуррентная сеть (LSTM) | `Tokenizer`, `Embedding`, `LSTM` |
| **25** | Анализ тональности отзывов | Векторизация + LSTM | `TfidfVectorizer`, `LabelEncoder`, `LSTM` |
| **26** | Обнаружение и отслеживание лиц в видео | Детектор SSD + трекер SORT | `MobileNetV2`, `SORT` (Kalman Filter) |
| **27** | Оценка стоимости недвижимости | Регрессионный перцептрон (MLP) | `StandardScaler`, `Dense`, `MSE` / `MAE` |
| **28** | Классификация последовательностей ДНК | Одномерная CNN | `Conv1D`, `MaxPooling1D`, `LabelEncoder` |
| **29** | Выявление фейковых новостей | Двунаправленная LSTM | `Embedding`, `Bidirectional(LSTM)` |
| **30** | Генерация реалистичных ландшафтов | Генеративно-состязательная сеть (GAN) | `Generator` / `Discriminator`, `Tanh` |

### 3. Прикладные задачи: медицина, финансы, NLP и компьютерное зрение (Задачи 31–60)

| № | Название задачи | Архитектура / Метод | Ключевые инструменты |
| :-: | :--- | :--- | :--- |
| **31** | Прогнозирование спортивных результатов | Классификация исходов | `LogisticRegression`, `StandardScaler` |
| **32** | Автоматическое описание изображений (Image Captioning) | Encoder (CNN) + Decoder (RNN) | `InceptionV3`, `LSTM`, `Add` |
| **33** | Выявление киберугроз и сетевых атак | Градиентный бустинг | `XGBClassifier`, `ROC-AUC` |
| **34** | Сегментация медицинских снимков | Архитектура U-Net | `Conv2D`, `Conv2DTranspose`, `concatenate` |
| **35** | Генерация рецептов по ингредиентам | Трансформер GPT-2 | `GPT2LMHeadModel`, `GPT2Tokenizer` |
| **36** | Классификация звуковых сигналов | CNN по Мел-спектрограммам | `librosa.feature.melspectrogram`, `Conv2D` |
| **37** | Определение авторства текста | TF-IDF + LSTM | `TfidfVectorizer`, `LogisticRegression`, `LSTM` |
| **38** | Исправление грамматических ошибок | Трансформер Seq2Seq (T5) | `T5ForConditionalGeneration`, `T5Tokenizer` |
| **39** | Анализ настроений и связей в соцсетях | LSTM + графовая аналитика | `Keras LSTM`, `NetworkX` |
| **40** | Синтез искусственных голосов (TTS) | Tacotron 2 и WaveNet | `Tacotron 2`, `WaveNet` (Magenta) |
| **41** | Прогнозирование спроса на продукты | Временные ряды на LSTM | `LSTM`, `MinMaxScaler`, `MSE` |
| **42** | Перенос художественного стиля на фото | Neural Style Transfer | `VGG19`, матрица Грама, `GradientTape` |
| **43** | Перевод жестового языка в текст | Гибрид CNN + LSTM | `Conv2D`, `RepeatVector`, `TimeDistributed` |
| **44** | Распознавание эмоций на лицах | Классификатор на CNN | `Conv2D`, `MaxPooling2D`, `Dropout` |
| **45** | Классификация текстовых документов | Текстовая LSTM-модель | `Embedding`, `LSTM`, `Softmax` |
| **46** | Автоматическая генерация метаданных к фото | Мультимодальная CNN + LSTM | `VGG16`, `Embedding`, `LSTM` |
| **47** | Анализ дорожного движения и заторов | Классификация кадров CNN | `Conv2D`, `MaxPooling2D` |
| **48** | Прогнозирование урожайности культур | Ансамбль решающих деревьев | `RandomForestRegressor` |
| **49** | Система автоматического ответа на вопросы (QA) | Трансформер BERT | `TFAutoModelForQuestionAnswering` |
| **50** | Классификация и сортировка почты | TF-IDF + линейная модель | `TfidfVectorizer`, `LogisticRegression` |
| **51** | Генерация синтетических табличных/визуальных данных | GAN (Generator + Discriminator) | `Conv2DTranspose`, `LeakyReLU` |
| **52** | Распознавание и перевод рукописного текста | OCR + нейронный переводчик | `pytesseract`, `MarianMTModel` |
| **53** | Влияние финансовых новостей на рынки | TF-IDF + LSTM регрессия | `TfidfVectorizer`, `LSTM`, `StandardScaler` |
| **54** | Персонализированный маркетинг | Коллаборативная фильтрация | `cosine_similarity`, матрица рейтингов |
| **55** | Диагностика заболеваний по медзаписям | Многослойный перцептрон (MLP) | `Dense`, `Dropout`, `StandardScaler` |
| **56** | Анализ потребительских отзывов | Трансформер BERT + WordCloud | `TFBertForSequenceClassification`, `WordCloud` |
| **57** | Распознавание автомобильных номеров (ANPR) | Детектор MobileNetV2 + CRNN | `MobileNetV2`, `Conv2D`, `GRU` |
| **58** | Автоматическая коррекция цветов на фото | Автоэнкодер U-Net | `Conv2D`, `UpSampling2D`, `Concatenate` |
| **59** | Классификация звуков окружающей среды | CNN по аудиоспектрограммам | `librosa`, `Conv2D`, `confusion_matrix` |
| **60** | Автоматическое составление резюме текста | Абстрактная суммаризация T5 | `T5ForConditionalGeneration`, метрика `ROUGE` |
