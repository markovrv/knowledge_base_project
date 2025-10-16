import openai
from config import OPENAI_API_BASE, OPENAI_API_KEY, OPENAI_MODEL

class ChatGPTClient:
    def __init__(self):
        openai.api_base = OPENAI_API_BASE
        openai.api_key = OPENAI_API_KEY
        self.model = OPENAI_MODEL
    
    async def generate_search_prompt(self, user_query: str) -> str:
        """Генерация промпта для поиска в базе знаний"""
        system_prompt = """Ты - помощник для формирования поисковых запросов к базе знаний о меде и продуктах пчеловодства.
        
        Задача: преобразовать запрос пользователя в эффективный поисковый запрос для семантического поиска.
        
        Правила:
        1. Выдели ключевые понятия из запроса
        2. Расширь синонимами и связанными терминами
        3. Сохрани исходный смысл
        4. Верни только поисковый запрос, без пояснений
        
        Примеры:
        - "Как хранить мед?" -> "хранение меда условия температура срок годности"
        - "Виды меда" -> "разновидности сорта виды меда цветочный липовый гречишный"
        - "Польза меда" -> "полезные свойства мед здоровье витамины минералы"
        """
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_query}
                ],
                max_tokens=200,
                temperature=0.3
            )
            
            return response['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"Ошибка при генерации промпта: {e}")
            # Возвращаем упрощенный запрос в случае ошибки
            return user_query
    
    async def refine_answer(self, user_query: str, search_results: list, context: str, conversation_history: list = None) -> str:
        """Корректировка ответа на основе результатов поиска"""
        system_prompt = """Ты - помощник в магазине меда. Отвечай на вопросы пользователя, используя предоставленную информацию из базы знаний.
        
        Правила:
        1. Отвечай точно на основе предоставленной информации из базы знаний
        2. Если информации в базе знаний недостаточно, ты можешь дать свой ответ, но обязательно предупреди, что это твоя личная рекомендация
        3. Будь вежливым и полезным
        4. Не придумывай информацию, которой нет в базе знаний, если вопрос касается конкретных товаров магазина
        5. Если вопрос не по теме меда, вежливо откажись отвечать
        6. Учитывай контекст предыдущих сообщений в разговоре
        """
        
        context_text = "\n\n".join([f"Документ {i+1}:\n{result}" for i, result in enumerate(search_results)]) if search_results else "В базе знаний не найдено информации по данному запросу."
        
        # Формируем историю диалога
        messages = [{"role": "system", "content": system_prompt}]
        
        # Добавляем историю разговора если есть
        if conversation_history:
            for msg in conversation_history[-6:]:  # Берем последние 6 сообщений для контекста
                messages.append(msg)
        
        # Добавляем текущий запрос и контекст
        user_message = f"""
        Текущий запрос пользователя: {user_query}
        
        Информация из базы знаний:
        {context_text}
        
        Дополнительный контекст магазина:
        {context}
        
        Важные правила:
        - Если информации из базы знаний достаточно, используй её
        - Если информации недостаточно, можешь дать общий ответ, но предупреди: "На основе моих знаний (не из базы):"
        - Не придумывай цены, характеристики товаров если их нет в базе знаний
        - Будь честным о источниках информации
        """
        
        messages.append({"role": "user", "content": user_message})
        
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                max_tokens=800,
                temperature=0.7
            )
            
            return response['choices'][0]['message']['content'].strip()
        except Exception as e:
            print(f"Ошибка при формировании ответа: {e}")
            return "Извините, произошла ошибка при обработке вашего запроса."