import os
from dotenv import load_dotenv

from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ------------------------------------------------------------
# 0. Налаштування OpenAI API
# ------------------------------------------------------------
# os.environ["OPENAI_API_KEY"] = "API_КЛЮЧ"
load_dotenv()

# ------------------------------------------------------------
# 1. Базові компоненти: модель та парсер
# ------------------------------------------------------------
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.5)
llm = ChatMistralAI(model="mistral-medium-latest", temperature=0.5)
parser = StrOutputParser()  # дістає «голий» текст із відповіді моделі

# ------------------------------------------------------------
# 2. Перший крок: назва компанії за product
# ------------------------------------------------------------
name_prompt = ChatPromptTemplate.from_template(
    "Вигадай креативну назву компанії, що виробляє {product}."
)

# name_chain:
#   input:  {"product": "..."}
#   output: "<згенерована назва компанії>"
name_chain = name_prompt | llm | parser

# ------------------------------------------------------------
# 3. Другий крок: слоган за назвою компанії
# ------------------------------------------------------------
slogan_prompt = ChatPromptTemplate.from_template(
    "Напиши короткий рекламний слоган українською мовою "
    "для компанії під назвою {company_name}."
)

# slogan_chain:
#   input:  {"company_name": "..."}
#   output: "<згенерований слоган>"
slogan_chain = slogan_prompt | llm | parser

# ------------------------------------------------------------
# 4. Ланцюг зі збагаченням стану через RunnablePassthrough.assign
# ------------------------------------------------------------
# RunnablePassthrough.assign({...}) під капотом будує RunnableAssign, який:
#   - запускає вказані підланцюги для поточного стану,
#   - додає нові пари ключ-значення до словника,
#   - повертає оновлений стан.
combined_chain = (
    # Крок 1: додаємо company_name у стан,
    # викликавши name_chain з повним словником (бачить product).
    RunnablePassthrough.assign(
        company_name=name_chain
    )
    # Крок 2: додаємо slogan у стан,
    # тепер slogan_chain бачить company_name у тому ж словнику.
    | RunnablePassthrough.assign(
        slogan=slogan_chain
    )
)

# ------------------------------------------------------------
# 5. Виклик комбінованого ланцюга
# ------------------------------------------------------------
input_data = {"product": "парасольки"}
print("Вхідні дані для ланцюга:", input_data)
state = combined_chain.invoke(input_data)
print("\nПроміжний стан після виконання ланцюга:")
print(state)
print("\nЗгенерована назва компанії:")
print(state["company_name"])
print("\nЗгенерований слоган:")
print(state["slogan"])