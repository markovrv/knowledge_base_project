import os
import tempfile

# Настройки OpenAI
OPENAI_API_BASE = 'https://api.proxyapi.ru/openai/v1'
OPENAI_API_KEY = 'my-key'
OPENAI_MODEL = "gpt-4o-mini"

# Настройки векторной БД
VECTOR_DB_PATH = "data/vector_db"
DOCUMENTS_PATH = "data/documents"

# Настройки поиска
SIMILARITY_TOP_K = 3
MAX_CONTEXT_LENGTH = 4000

# Создаем директории если их нет
os.makedirs(VECTOR_DB_PATH, exist_ok=True)
os.makedirs(DOCUMENTS_PATH, exist_ok=True)

print(f"Конфигурация загружена:")
print(f"База данных: {VECTOR_DB_PATH}")
print(f"Документы: {DOCUMENTS_PATH}")