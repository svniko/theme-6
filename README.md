# Тема 6 🦜⛓️

Набір практичних прикладів використання **LangChain** з різними LLM-провайдерами (Groq, MistralAI, HuggingFace), що надають безкоштовні API

---

## Структура проєкту

```
.
├── first.py          # LCEL-ланцюг: invoke / batch / stream
├── second.py         # Багатокроковий ланцюг з RunnablePassthrough
├── rag.py            # RAG-пайплайн з векторним пошуком
├── agent_weather.py  # Агент з інструментами для погодних запитів
├── groq_models.py    # Отримання списку доступних моделей Groq
└── .env_example      # структура файлі .ennv
```

---

## Файли

### `first.py` — LCEL Chain (invoke / batch / stream)

Демонструє базову роботу з **LangChain Expression Language (LCEL)**. Будує простий ланцюг `prompt → llm → parser` і показує три способи виклику:

- `invoke` — одиничний запит
- `batch` — пакетна обробка кількох вхідних даних
- `stream` — потокова передача токенів відповіді

---

### `second.py` — Багатокроковий ланцюг з `RunnablePassthrough`

Показує, як будувати ланцюги зі збагаченням стану через `RunnablePassthrough.assign`. Реалізує двокроковий пайплайн

---

### `rag.py` — RAG-пайплайн

Повноцінний **Retrieval-Augmented Generation** пайплайн з локальним векторним сховищем

---

### `agent_weather.py` — Погодний агент

LangChain-агент з набором інструментів (`@tool`) для отримання погодних даних у реальному часі:

| Інструмент      | Опис                                      | API                          |
|-----------------|-------------------------------------------|------------------------------|
| `geocode_city`  | Перетворює назву міста на координати      | Nominatim (OpenStreetMap)    |
| `get_weather`   | Отримує поточну погоду за координатами    | Open-Meteo                   |
| `get_forecast`  | 7-денний прогноз (температура, опади)     | Open-Meteo                   |

**Модель:** `llama-3.1-8b-instant` через Groq  


---

### `groq_models.py` — Список моделей Groq

Утиліта для отримання актуального списку доступних моделей через Groq API. Зберігає результат у файл `groq_models.txt`.

---

## Встановлення

```bash
pip install langchain langchain-groq langchain-mistralai langchain-huggingface langchain-classic python-dotenv 
```

---

## Налаштування

Замініть назву з  `.env_example` на `.env` у корені проєкту і додайте туди відповідні ключі та токен:

```env
GROQ_API_KEY=your_groq_api_key
MISTRAL_API_KEY=your_mistral_api_key
```

---

## Запуск

```bash
# Базовий LCEL-ланцюг
python first.py

# Багатокроковий ланцюг
python second.py

# RAG-пайплайн
python rag.py

# Погодний агент
python agent_weather.py

# Список моделей Groq
python groq_models.py
```

---

## Зовнішні API (без ключів)

- **[Nominatim](https://nominatim.openstreetmap.org/)** — геокодування міст (безкоштовно, OpenStreetMap)
- **[Open-Meteo](https://open-meteo.com/)** — погода та прогноз (безкоштовно, без реєстрації)

---

