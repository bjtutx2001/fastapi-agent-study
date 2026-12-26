"""Long-term memory service using mem0 and pgvector with optional cache layer."""

from langchain_core.messages import BaseMessage
#Mem0 是一个为 AI Agent 提供长期记忆管理能力的框架，可以帮助我们完成记忆的提取、存储、检索和更新
from mem0 import AsyncMemory

from app.core.cache import (
    cache_key,
    cache_service,
)
#cache_service是main.py 中初始化的对象，在 memory.py 中可以直接使用
#因为Python 在同一个进程中首次导入模块时，会执行模块中的顶层代码并将模块对象缓存到 sys.modules 中。后续再次正常导入同一个模块时，会直接复用已经加载的模块。
#在不同模块使用同一个对象，这种设计实现了进程内的单例复用。
from app.core.config import settings
from app.core.logging import logger
from app.core.prompts import load_memory_capture_prompt
from app.utils import latest_user_text

"""
mem0的长期记忆管理方式类似于RAG，RAG的数据来源是文档，而mem0的记忆来源是用户对话和交互信息，并且由大模型自己判断哪些是有价值的长期记忆
提取出长期记忆后依旧对数据进行切分，向量化和入库，用户提问时进行语义检索，存储时按照用户id进行隔离
mem0支持自动管理记忆，LLM 负责决策，Mem0 框架负责执行具体的数据库操作。
"""

class MemoryService:
    """Service for managing long-term memory using mem0 and pgvector."""

    def __init__(self):
        """Initialize the memory service."""
        self._memory: AsyncMemory | None = None

    async def _get_memory(self) -> AsyncMemory:
        if self._memory is None:
            self._memory = await AsyncMemory.from_config(       #AsyncMemory是长期记忆管理对象，根据配置创建长期记忆服务对象，连接已有的 PostgreSQL 数据库，并自动创建或复用向量数据表。
                config_dict={
                    "vector_store": {
                        "provider": "pgvector",     #Mem0 支持多种向量数据库，这里选择PostgreSQL + pgvector
                        "config": {
                            "collection_name": settings.LONG_TERM_MEMORY_COLLECTION_NAME,
                            "dbname": settings.POSTGRES_DB,
                            "user": settings.POSTGRES_USER,
                            "password": settings.POSTGRES_PASSWORD,
                            "host": settings.POSTGRES_HOST,
                            "port": settings.POSTGRES_PORT,
                            "embedding_model_dims":1024     #存储维度，必须与模型维度一致，默认1536
                        },
                    },
                    "llm": {
                        "provider": "openai",
                        "config": {
                            "model": settings.LONG_TERM_MEMORY_MODEL,
                            "api_key": settings.DASHSCOPE_API_KEY,
                            "openai_base_url": settings.DASHSCOPE_API_BASE
                        },
                    },
                    "embedder": {
                        "provider": "openai",
                        "config": {
                            "model": settings.LONG_TERM_MEMORY_EMBEDDER_MODEL,
                            "api_key": settings.DASHSCOPE_API_KEY,
                            "openai_base_url": settings.DASHSCOPE_API_BASE,
                            "embedding_dims": 1024,
                        },
                    },
                    "custom_fact_extraction_prompt": load_memory_capture_prompt(),
                }
            )
        return self._memory

    async def initialize(self) -> None:
        """Pre-warm the mem0 AsyncMemory instance and its pgvector connection pool.

        Call once at startup so the first search() or add() doesn't pay the
        ~130ms from_config + pgvector.list_cols() cold-init cost.
        """
        await self._get_memory()
        logger.info("memory_service_initialized")

    async def search(self, user_id: str | None, query: str) -> str:
        """Search relevant memories for a user.

        Checks cache first; on miss, queries mem0 and caches the result.

        Returns formatted memory string, or empty string on failure or when
        no user_id is supplied (anonymous sessions skip long-term memory
        rather than pooling under a shared partition).
        """
        if user_id is None:
            return ""
        try:
            # Check cache first
            key = cache_key("memory", str(user_id), query)
            cached = await cache_service.get(key)
            if cached is not None:
                logger.debug("memory_search_cache_hit", user_id=user_id)
                return cached

            memory = await self._get_memory()
            results = await memory.search(user_id=str(user_id), query=query)
            result = "\n".join([f"* {r['memory']}" for r in results["results"]])

            #当前项目采用的是查询时构建缓存，而非新增长期记忆时同步构建缓存。
            # Cache successful results
            if result:
                await cache_service.set(key, result)

            return result
        except Exception as e:
            logger.error("failed_to_get_relevant_memory", error=str(e), user_id=user_id, query=query)
            return ""

    async def add(self, user_id: str | None, messages: list[BaseMessage]) -> None:
        """Add the latest user turn to long-term memory.

        Only the latest user message is forwarded to mem0. The assistant reply
        is deliberately excluded: mem0's extractor concatenates both roles and
        paraphrases the assistant's suggestions as if the user had volunteered
        them, producing noisy facts. No-op when ``user_id`` is ``None`` (see
        ``search`` for rationale).
        """
        if user_id is None:
            return
        user_text = latest_user_text(messages).strip()
        if not user_text:
            logger.debug("long_term_memory_skipped_empty_turn", user_id=user_id)
            return

        try:
            memory = await self._get_memory()
            await memory.add(
                [{"role": "user", "content": user_text}],
                user_id=str(user_id),
            )
            logger.info("long_term_memory_updated_successfully", user_id=user_id)
        except Exception as e:
            logger.exception("failed_to_update_long_term_memory", user_id=user_id, error=str(e))


memory_service = MemoryService()
