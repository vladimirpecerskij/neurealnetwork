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
