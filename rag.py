import os
from dotenv import load_dotenv

# from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain
load_dotenv() 
# ------------------------------------------------------------
# 0. Налаштування OpenAI API
# ------------------------------------------------------------
# os.environ["OPENAI_API_KEY"] = "API_КЛЮЧ"

# ------------------------------------------------------------
# 1. Підготовка документів (наші «внутрішні знання»
#    про RAG та розробку ПЗ)
# ------------------------------------------------------------
documents = [
    Document(
        page_content=(
            "Штучний інтелект змінює розробку програмного забезпечення. "
            "RAG дозволяє відповідати на специфічні питання, використовуючи "
            "внутрішню документацію компанії."
        ),
        metadata={"source": "kb/ai_and_rag_intro"},
    ),
    Document(
        page_content=(
            "У 2-step RAG спочатку виконується retrieval: за запитом шукають "
            "релевантні фрагменти векторного індексу. Потім LLM генерує "
            "відповідь, спираючись на знайдений контекст."
        ),
        metadata={"source": "kb/rag_architecture"},
    ),
    Document(
        page_content=(
            "RAG добре підходить для побудови внутрішніх чат-ботів з документації, "
            "оскільки дозволяє оновлювати базу знань незалежно від навчання "
            "основної мовної моделі."
        ),
        metadata={"source": "kb/rag_internal_bots"},
    ),
    Document(
        page_content=(
            "Документні ланцюги в LangChain беруть список документів, формують "
            "контекст і передають його разом із запитом у LLM. Це ядро фази "
            "Generation у RAG-пайплайні."
        ),
        metadata={"source": "kb/doc_chains_role"},
    ),
    Document(
        page_content=(
            "Для коректної роботи RAG важливо забезпечити якісну індексацію: "
            "розбивати довгі тексти на смислові фрагменти, обирати відповідну "
            "модель ембеддингів та налаштовувати кількість сусідів k при пошуку."
        ),
        metadata={"source": "kb/rag_best_practices"},
    ),
]

# ------------------------------------------------------------
# 2. Embeddings + векторне сховище + ретрівер
# ------------------------------------------------------------
# англомовна модель:
# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

vector_store = InMemoryVectorStore(embeddings)

# Індексування документів
vector_store.add_documents(documents)

# Перетворення на ретрівер:
# тепер retriever(query_text) -> List[Document]
retriever = vector_store.as_retriever()

# ------------------------------------------------------------
# 3. LLM та документний "stuff"-ланцюг
# ------------------------------------------------------------
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.0)

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.0)

rag_prompt = ChatPromptTemplate.from_template(
    "Ти асистент з питань розробки ПЗ.\n"
    "Використовуй ТІЛЬКИ наведений контекст для відповіді.\n\n"
    "Контекст:\n{context}\n\n"
    "Питання: {input}\n\n"
    "Відповідай українською, лаконічно та по суті."
)

# document_chain: (input, context=List[Document]) -> текст відповіді
document_chain = create_stuff_documents_chain(llm, rag_prompt)

# ------------------------------------------------------------
# 4. Побудова повного RAG-ланцюга
# ------------------------------------------------------------
# create_retrieval_chain:
#   - на першому кроці викликає retriever
#   - додає знайдені документи як "context"
#   - запускає document_chain
rag_chain = create_retrieval_chain(retriever, document_chain)

# ------------------------------------------------------------
# 5. Виклик RAG-ланцюга
# ------------------------------------------------------------
question = "Що таке 2-step RAG і як він використовується в розробці ПЗ?"

result = rag_chain.invoke({"input": question})

print("Питання:", question)
print("\nВідповідь моделі:")
print(result["answer"])

print("\nСкільки фрагментів контексту було використано:", len(result["context"]))
for i, doc in enumerate(result["context"], start=1):
    print(f"\n--- Документ {i} (source={doc.metadata.get('source')}) ---")
    print(doc.page_content)