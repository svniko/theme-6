import os
from dotenv import load_dotenv

# from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# У реальному коді ключ краще зберігати у змінних середовища,
# .env або секретах — тут для простоти встановлюємо напряму.
# os.environ["OPENAI_API_KEY"] = "API_КЛЮЧ"

# 1. Окрема модель, шаблон та парсер – усі вони є Runnable-компонентами.

# ChatOpenAI — адаптер до чат-моделі OpenAI.
# model="gpt-4o-mini" — сучасна легша модель для демо;
# temperature=0.0 — максимальна детермінованість відповіді.
load_dotenv()

# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
# llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)
llm = ChatGroq(model="qwen/qwen3-32b", temperature=0.0)


# ChatPromptTemplate — декларативний опис підказки.
# {product} — плейсхолдер, який буде заповнено значенням зі словника вводу.
prompt = ChatPromptTemplate.from_template(
    "Сформулюй одне речення українською мовою про продукт: {product}"
)


# StrOutputParser — простий парсер, який дістає текстовий контент
# з відповіді моделі (ігнорує ролі, метадані тощо).
parser = StrOutputParser()

# 2. LCEL-ланцюг: prompt → llm → parser
# Оператор | з’єднує Runnable-компоненти в один пайплайн.
chain = prompt | llm | parser

# 3. Підготуємо конкретні значення для product, щоб приклад був повноцінним.
single_input = {"product": "розумна лампа"}          # один продукт
batch_inputs = [                                     # два продукти для batch
    {"product": "розумна лампа"},
    {"product": "сонячна панель"},
]
stream_input = {"product": "робот-пилосос"}          # продукт для стримінгу

print("invoke:")
# invoke — одиничний виклик з одним словником вводу.
# print(chain.invoke(single_input), "\n")
full_response = chain.invoke(single_input)
if "</think>" in full_response:
    clear_response = full_response.split("</think>")[-1].strip()
else:
    clear_response = full_response

print(clear_response)


print("batch:")
# batch — пакетна обробка: список словників із різними product.
print(chain.batch(batch_inputs), "\n")

print("stream:")
# stream — стримінг частин відповіді (токенів/фрагментів) для stream_input.
for chunk in chain.stream(stream_input):
    print(chunk, end="", flush=True)
print()  # фінальний перехід рядка після стримінгу