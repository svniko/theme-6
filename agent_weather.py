import requests
from langchain.tools import tool

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model


from langchain_groq import ChatGroq
# from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

load_dotenv('.env') 

@tool
def geocode_city(city: str) -> dict:
    """Перетворює назву міста на координати."""
    url = "https://nominatim.openstreetmap.org/search"
    resp = requests.get(url, params={
        "q": city, "format": "json", "limit": 1
    }, headers={"User-Agent": "weather-agent/1.0"})
    data = resp.json()
    if not data:
        return {"error": f"Місто '{city}' не знайдено"}
    return {
        "lat": float(data[0]["lat"]),
        "lon": float(data[0]["lon"]),
        "name": data[0]["display_name"]
    }

@tool
def get_weather(lat: float, lon: float) -> dict:
    """Отримує поточну погоду за координатами."""
    url = "https://api.open-meteo.com/v1/forecast"
    resp = requests.get(url, params={
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,windspeed_10m,weathercode,relativehumidity_2m",
        "timezone": "auto"
    })
    data = resp.json()
    c = data["current"]
    return {
        "temperature": c["temperature_2m"],
        "wind_speed": c["windspeed_10m"],
        "humidity": c["relativehumidity_2m"],
        "weather_code": c["weathercode"]
    }

@tool
def get_forecast(lat: float, lon: float) -> dict:
    """Отримує 7-денний прогноз погоди."""
    url = "https://api.open-meteo.com/v1/forecast"
    resp = requests.get(url, params={
        "latitude": lat,
        "longitude": lon,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": "auto",
        "forecast_days": 7
    })
    data = resp.json()
    daily = data["daily"]
    return {
        "dates": daily["time"],
        "max_temp": daily["temperature_2m_max"],
        "min_temp": daily["temperature_2m_min"],
        "precipitation": daily["precipitation_sum"]
    }




# Ініціалізація моделі
model = init_chat_model("groq:llama-3.1-8b-instant")

# Створення агента — новий спрощений API
agent = create_agent(
    model=model,
    tools=[geocode_city, get_weather, get_forecast],
    system_prompt="Ти корисний погодний асистент. "
                  "Завжди спочатку геокодуй місто, потім отримуй погоду. "
                  "Відповідай українською."
                  "Надавай детальний прогноз. "
)

# Запуск
result = agent.invoke({"messages": "Чи треба брати парасольку наступного тижня у Львові?"})
# print(result["messages"][-1].content)



for msg in result["messages"]:
    if isinstance(msg, HumanMessage):
        print(f"Користувач: {msg.content}")
    elif isinstance(msg, AIMessage) and msg.content:
        print(f"Агент: {msg.content}")
    elif isinstance(msg, ToolMessage):
        print(f"Інструмент [{msg.name}]: {msg.content}")