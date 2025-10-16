import os
import json
import chromadb
from sentence_transformers import SentenceTransformer
from config import VECTOR_DB_PATH as CONFIG_VECTOR_DB_PATH, DOCUMENTS_PATH, SIMILARITY_TOP_K
import logging
import tempfile
import uuid

class KnowledgeBase:
    def __init__(self):
        # Используем глобальную константу из config
        self.vector_db_path = CONFIG_VECTOR_DB_PATH
        
        # Убедимся, что директория существует и доступна для записи
        os.makedirs(self.vector_db_path, exist_ok=True)
        
        # Проверим права доступа
        if not os.access(self.vector_db_path, os.W_OK):
            logging.error(f"Нет прав на запись в директорию: {self.vector_db_path}")
            # Используем временную директорию
            self.vector_db_path = os.path.join(tempfile.gettempdir(), "honey_knowledge_db")
            os.makedirs(self.vector_db_path, exist_ok=True)
            logging.info(f"Используем временную директорию: {self.vector_db_path}")
        
        try:
            self.client = chromadb.PersistentClient(path=self.vector_db_path)
            self.collection = self.client.get_or_create_collection(
                name="honey_knowledge",
                metadata={"description": "База знаний о меде и продуктах пчеловодства"}
            )
            logging.info(f"Векторная база знаний инициализирована в {self.vector_db_path}")
        except Exception as e:
            logging.error(f"Ошибка инициализации ChromaDB: {e}")
            raise
        
    def load_documents(self, documents_path: str):
        """Загрузка документов в векторную БД"""
        if not os.path.exists(documents_path):
            os.makedirs(documents_path, exist_ok=True)
            logging.warning(f"Директория {documents_path} создана. Добавьте документы.")
            return
        
        documents = []
        metadatas = []
        ids = []
        
        doc_count = 0
        
        for filename in os.listdir(documents_path):
            if filename.endswith('.txt'):
                file_path = os.path.join(documents_path, filename)
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                        
                    # Разбиваем на чанки для лучшего поиска
                    chunks = self._split_text(content, chunk_size=500)
                    
                    for i, chunk in enumerate(chunks):
                        documents.append(chunk)
                        metadatas.append({
                            "source": filename, 
                            "chunk": i,
                            "type": "document"
                        })
                        # Генерируем уникальные ID
                        ids.append(f"{filename}_{i}_{uuid.uuid4().hex[:8]}")
                        doc_count += 1
                        
                except Exception as e:
                    logging.error(f"Ошибка чтения файла {filename}: {e}")
                    continue
        
        if documents:
            try:
                # Загружаем документы небольшими батчами
                batch_size = 10
                for i in range(0, len(documents), batch_size):
                    end_idx = min(i + batch_size, len(documents))
                    batch_docs = documents[i:end_idx]
                    batch_metas = metadatas[i:end_idx]
                    batch_ids = ids[i:end_idx]
                    
                    self.collection.add(
                        documents=batch_docs,
                        metadatas=batch_metas,
                        ids=batch_ids
                    )
                    logging.info(f"Загружено {end_idx}/{len(documents)} документов")
                
                logging.info(f"Успешно загружено {len(documents)} чанков из {doc_count} документов в векторную БД")
                
            except Exception as e:
                logging.error(f"Ошибка загрузки документов в ChromaDB: {e}")
                # Попробуем создать новую коллекцию
                try:
                    self.client.delete_collection("honey_knowledge")
                    self.collection = self.client.get_or_create_collection(
                        name="honey_knowledge",
                        metadata={"description": "База знаний о меде"}
                    )
                    logging.info("Коллекция пересоздана")
                    
                    # Повторная попытка загрузки
                    self.collection.add(
                        documents=documents,
                        metadatas=metadatas,
                        ids=ids
                    )
                    logging.info("Документы успешно загружены после пересоздания коллекции")
                    
                except Exception as e2:
                    logging.error(f"Не удалось загрузить документы даже после пересоздания коллекции: {e2}")
        else:
            logging.warning("Не найдено документов для загрузки")
    
    def _split_text(self, text: str, chunk_size: int = 500) -> list:
        """Разбивка текста на чанки"""
        import re
        
        # Разделяем на предложения
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        current_chunk = []
        current_size = 0
        
        for sentence in sentences:
            sentence_size = len(sentence)
            
            # Если добавление предложения превысит размер чанка и у нас уже есть контент
            if current_size + sentence_size > chunk_size and current_chunk:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_size = sentence_size
            else:
                current_chunk.append(sentence)
                current_size += sentence_size + 1  # +1 для пробела
        
        # Добавляем последний чанк
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks
    
    def search(self, query: str, n_results: int = SIMILARITY_TOP_K) -> list:
        """Поиск в векторной БД"""
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results,
                include=["documents", "metadatas", "distances"]
            )
            
            if results and results['documents']:
                logging.info(f"Найдено {len(results['documents'][0])} релевантных документов")
                return results['documents'][0]
            else:
                logging.info("Поиск не дал результатов")
                return []
                
        except Exception as e:
            logging.error(f"Ошибка при поиске в векторной БД: {e}")
            return []
    
    def get_collection_info(self) -> dict:
        """Информация о коллекции"""
        try:
            count = self.collection.count()
            return {
                "document_count": count, 
                "has_documents": count > 0,
                "status": "active",
                "location": self.vector_db_path
            }
        except Exception as e:
            logging.error(f"Ошибка при получении информации о коллекции: {e}")
            return {
                "document_count": 0, 
                "has_documents": False,
                "status": "error",
                "location": self.vector_db_path
            }