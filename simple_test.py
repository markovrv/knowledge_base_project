import asyncio
import logging
import os
from knowledge_base import KnowledgeBase
from chatgpt_client import ChatGPTClient
from config import DOCUMENTS_PATH

class KnowledgeBaseServer:
    def __init__(self):
        self.kb = KnowledgeBase()
        self.chatgpt = ChatGPTClient()
        self.context = "Магазин меда. Товары: 1) Мёд цветочный (650 руб/кг), 2) Мёд липовый (700 руб/кг), 3) Мёд гречишный (700 руб/кг)."
        self.conversation_history = []  # Храним историю диалога
    
    async def initialize(self):
        """Инициализация системы"""
        logging.info("Инициализация системы базы знаний...")
        
        # Создаем тестовые документы
        await self.create_test_documents()
        
        # Загружаем документы в БД
        self.kb.load_documents(DOCUMENTS_PATH)
        info = self.kb.get_collection_info()
        logging.info(f"База знаний готова. Статус: {info}")
        
        return info["has_documents"]
    
    async def create_test_documents(self):
        """Создание тестовых документов"""
        test_docs = {
            "honey_storage.txt": """Хранение меда. Мед следует хранить в сухом, прохладном и темном месте. Идеальная температура для хранения меда - от 5°C до 20°C. Не допускайте попадания прямых солнечных лучей на мед. Тара для хранения: лучше всего подходит стеклянная посуда с плотной крышкой. Также можно использовать керамическую или эмалированную посуду. Не рекомендуется хранить мед в металлической таре. Срок хранения: при правильных условиях мед может храниться годами без потери качества.""",

            "honey_types.txt": """Виды и сорта меда. Цветочный мед - собран с различных цветущих растений. Имеет светлый цвет и нежный аромат. Цена: 650 рублей за килограмм. Липовый мед - производится пчелами из нектара цветков липы. Имеет светлый янтарный цвет и характерный аромат липы. Обладает успокаивающими свойствами. Цена: 700 рублей за килограмм. Гречишный мед - темный мед с насыщенным вкусом и ароматом. Богат железом и другими минералами. Особенно полезен при анемии. Цена: 700 рублей за килограмм.""",

            "honey_benefits.txt": """Полезные свойства меда. Мед содержит более 300 биологически активных веществ: витамины (B1, B2, B6, C, E, K), минералы (калий, кальций, магний, железо), ферменты и антиоксиданты. Основные полезные свойства: антибактериальное и противовоспалительное действие, укрепление иммунной системы, улучшение пищеварения, источник быстрой энергии, улучшение качества сна.""",

            "honey_usage.txt": """Применение меда. Мед используется как натуральный подсластитель для чая и напитков, добавка к кашам и творогу, ингредиент для выпечки. В лечебных целях: при простуде и кашле (мед с теплым молоком), для укрепления иммунитета, при бессоннице. Противопоказания: индивидуальная непереносимость, аллергия на продукты пчеловодства, возраст до 1 года."""
        }
        
        # Создаем директорию для документов
        os.makedirs(DOCUMENTS_PATH, exist_ok=True)
        
        for filename, content in test_docs.items():
            file_path = os.path.join(DOCUMENTS_PATH, filename)
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            logging.info(f"Создан тестовый документ: {filename}")
    
    async def process_query(self, user_query: str) -> str:
        """Обработка запроса пользователя с сохранением контекста"""
        try:
            # Добавляем запрос пользователя в историю
            self.conversation_history.append({"role": "user", "content": user_query})
            
            # Шаг 1: Генерация промпта для поиска
            logging.info("Генерация поискового промпта...")
            search_prompt = await self.chatgpt.generate_search_prompt(user_query)
            logging.info(f"Сгенерированный промпт: {search_prompt}")
            
            # Шаг 2: Поиск в векторной БД
            logging.info("Поиск в базе знаний...")
            search_results = self.kb.search(search_prompt)
            logging.info(f"Найдено результатов: {len(search_results)}")
            
            # Шаг 3: Корректировка ответа с учетом истории диалога
            logging.info("Формирование ответа...")
            final_answer = await self.chatgpt.refine_answer(
                user_query, 
                search_results, 
                self.context, 
                self.conversation_history
            )
            
            # Добавляем ответ ассистента в историю
            self.conversation_history.append({"role": "assistant", "content": final_answer})
            
            # Ограничиваем размер истории (последние 10 сообщений)
            if len(self.conversation_history) > 10:
                self.conversation_history = self.conversation_history[-10:]
            
            return final_answer
            
        except Exception as e:
            logging.error(f"Ошибка обработки запроса: {e}")
            error_msg = "Извините, произошла ошибка при обработке вашего запроса."
            self.conversation_history.append({"role": "assistant", "content": error_msg})
            return error_msg

async def simple_test():
    """Простой тест системы без сохранения контекста"""
    print("=" * 70)
    print("ПРОСТОЙ ТЕСТ СИСТЕМЫ")
    print("=" * 70)
    
    server = KnowledgeBaseServer()
    
    # Инициализация
    print("Инициализация системы...")
    success = await server.initialize()
    
    if not success:
        print("❌ Ошибка инициализации базы знаний!")
        return
    
    print("✅ Система успешно инициализирована!")
    
    # Тестовые запросы
    test_queries = [
        "Как хранить мед?",
        "Какие виды меда есть?",
        "Чем полезен мед?",
        "Можно ли давать мед детям?",  # Этого нет в базе знаний
        "Какой мед лучше для иммунитета?"
    ]
    
    for query in test_queries:
        print(f"\n🧪 Тестовый запрос: {query}")
        print("-" * 50)
        
        answer = await server.process_query(query)
        print(f"🤖 Ответ: {answer}")
        print("=" * 70)

if __name__ == "__main__":
    asyncio.run(simple_test())