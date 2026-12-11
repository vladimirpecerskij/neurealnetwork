import os
import sys
from google import genai
from google.genai import types

# ==========================================
# ПОДГОТОВКА И КЛЮЧИ БЕЗОПАСНОСТИ
# ==========================================
# В реальных проектах API-ключи никогда не пишут прямо в коде, чтобы их не украли.
# Системы читают их из переменных окружения.
API_KEY = os.environ.get("GEMINI_API_KEY")

if not API_KEY:
    print("\n⚠️ ВНИМАНИЕ: Переменная окружения GEMINI_API_KEY не найдена!")
    print("Чтобы скрипт отправил реальный запрос в Google Cloud, вам нужно получить")
    print("бесплатный ключ на сайте https://google.com и ввести в терминале:")
    print("export GEMINI_API_KEY='ваш_ключ'\n")
    print("Сейчас скрипт завершит работу в режиме имитации структуры.")
    sys.exit(0)

# Инициализируем официальный клиент
client = genai.Client(api_key=API_KEY)

# ==========================================
# ОТПРАВКА ЗАПРОСА В СОВРЕМЕННУЮ LLM (GEMINI 2.5)
# ==========================================
print("\n[1/2] Отправка контекстного запроса на сервера ИИ...")

prompt_text = "Объясни простыми словами, что такое механизм Attention в нейросетях. Дай ответ в 3 емких предложениях."

try:
    # Используем стабильную флагманскую модель gemini-2.5-flash
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt_text,
        # Мы можем тонко настраивать параметры генерации (креативность, температуру)
        config=types.GenerateContentConfig(
            temperature=0.7, 
            max_output_tokens=300
        )
    )
    
    print("\n[2/2] 🎉 ОТВЕТ ОТ БОЛЬШОЙ ЯЗЫКОВОЙ МОДЕЛИ (LLM):")
    print("--------------------------------------------------")
    print(response.text)
    print("--------------------------------------------------")

except Exception as e:
    print(f"Произошла ошибка при обращении к API Google: {e}")
