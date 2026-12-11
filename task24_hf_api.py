import urllib.request
import json

print("\n[1/2] Отправка запроса к бесплатной языковой модели Qwen...")

# Используем публичный демонстрационный эндпоинт, работающий без ограничений
url = "https://hf.space"

headers = {"Content-Type": "application/json"}
data = {
    "data": [
        "Объясни простыми словами, что такое механизм Attention в нейросетях. Дай ответ на русском языке в 3 емких предложениях.",
        "",
        []
    ]
}

req = urllib.request.Request(url, data=json.dumps(data).encode('utf-8'), headers=headers)

try:
    with urllib.request.urlopen(req, timeout=15) as response:
        result = json.loads(response.read().decode('utf-8'))
        # Вытаскиваем сгенерированный текст из ответа сервера
        llm_response = result['data'][0]
        
        print("\n[2/2] 🎉 ОТВЕТ ОТ БОЛЬШОЙ ЯЗЫКОВОЙ МОДЕЛИ (LLM):")
        print("--------------------------------------------------")
        print(llm_response)
        print("--------------------------------------------------")

except Exception as e:
    print(f"\nПроизошла ошибка при обращении к API: {e}")
    print("Возможно, сервер временно перегружен. Попробуйте повторить запуск через 10-15 секунд.")
