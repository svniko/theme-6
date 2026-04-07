import requests
import os
from dotenv import load_dotenv 


load_dotenv() 

api_key = os.environ.get("GROQ_API_KEY")
url = "https://api.groq.com/openai/v1/models"

headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

# response = requests.get(url, headers=headers).json()
# models = response.get('data')

# print([m['id'] for m in models])

response = requests.get(url, headers=headers).json()
models = response.get('data', [])

# Створюємо список ID
model_ids = [m['id'] for m in models]

# Зберігаємо у файл
with open("groq_models.txt", "w", encoding="utf-8") as f:
    for model_id in model_ids:
        f.write(model_id + "\n")

print(f"Збережено {len(model_ids)} моделей у файл groq_models.txt")
