from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
import os

import requests

from dotenv import load_dotenv
load_dotenv()

os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["OPENAI_API_BASE"] = os.getenv("OPENAI_API_BASE")

PAGE_URL = "https://my-travel-diary.by/"
MAX_HTML_CHARS = 40000


@tool("fetch_html")
def fetch_html(url: str) -> str:
    """Скачивает HTML-код страницы по указанному URL и возвращает его для дальнейшего разбора."""
    try:
        response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        response.raise_for_status()
    except Exception as error:
        return f"Не удалось загрузить {url}: {error}"

    response.encoding = response.apparent_encoding or response.encoding
    html = response.text

    body_start = html.lower().find("<body")
    if body_start != -1:
        html = html[body_start:]

    if len(html) > MAX_HTML_CHARS:
        return html[:MAX_HTML_CHARS] + f"\n\n[...HTML обрезан, всего {len(html)} символов]"
    return html


reader = Agent(
    role="HTML-сборщик",
    goal="Парсить HTML-текст по ссылке и извлекать ключевые слова из кода",
    backstory="Вы — специалист по анализу HTML-контента, извлечению текста и выбору релевантных слов.",
    verbose=True,
)

analyst = Agent(
    role="SEO-аналитик",        
    goal="Анализировать ключевые слова и оптимизировать контент для поисковых систем",
    backstory="Вы — опытный SEO-аналитик, который понимает алгоритмы поисковых систем и может эффективно оптимизировать контент.",
    verbose=True,
)

core_engineer = Agent(
    role="Разработчик SEO-ядер",
    goal="Формировать семантическое SEO-ядро и группировать ключевые слова по поисковым интентам",
    backstory="Вы — технический SEO-специалист, который строит семантические кластеры, определяет приоритеты запросов и формирует структуру контента.",
    verbose=True,
)     

task1 = Task(
    description=(
        f"Получить HTML-код страницы по ссылке: {PAGE_URL} "
        "с помощью инструмента fetch_html."
    ),
    expected_output="HTML-код страницы",
    agent=reader,
    tools=[fetch_html],
)

task_parse = Task(
    description=(
        f"Распарсить HTML-код страницы {PAGE_URL}: извлечь из него title, meta description, "
        "заголовки h1-h6, видимый текст страницы и ссылки. На основе текста выделить ключевые "
        "слова и фразы, отражающие тематику страницы."
    ),
    expected_output=(
        "Результат разбора HTML: title, meta description, список заголовков h1-h6, "
        "видимый текст и список ключевых слов с частотностью."
    ),
    agent=reader,
    context=[task1],
)

task2 = Task(
    description=(
        f"Проанализировать ключевые слова и разобранные данные страницы {PAGE_URL} и оценить, "
        "насколько текущий контент оптимизирован под поисковые системы. Дать конкретные "
        "рекомендации по улучшению."
    ),
    expected_output=(
        "Краткий SEO-аудит страницы (title, meta description, заголовки, плотность ключевых слов) "
        "и перечень рекомендаций."
    ),
    agent=analyst,
    context=[task_parse],
)

task3 = Task(
    description=(
        "На основе ключевых слов и SEO-аудита сформировать семантическое ядро сайта: "
        "сгруппировать запросы по поисковым интентам (информационные, навигационные, "
        "транзакционные, коммерческие), выделить кластеры и определить приоритеты запросов. "
        "Предложить структуру контента (разделы и страницы) под каждый кластер."
    ),
    expected_output=(
        "Семантическое ядро в виде таблицы: кластер, интент, список запросов, приоритет. "
        "Плюс предложенная структура контента по кластерам."
    ),
    agent=core_engineer,
    context=[task_parse, task2],
)

crew = Crew(
    agents=[reader, analyst, core_engineer],
    tasks=[task1, task_parse, task2, task3],
    verbose=True,
    process=Process.sequential
)

if __name__ == "__main__":
    result = crew.kickoff()
    print(result)
