"""Cache service with optional Redis/Valkey backend.

If VALKEY_HOST is configured, uses Redis client to connect to Valkey for distributed caching.
Otherwise, falls back to a simple in-memory TTL cache.
"""

import hashlib
import time
from typing import (
    TYPE_CHECKING,
    Awaitable,
    Optional,
    cast,
)

from app.core.config import settings
from app.core.logging import logger

# Try to import redis — it's an optional dependency
if TYPE_CHECKING:
    from redis.asyncio import Redis  # pyright: ignore[reportMissingImports]

    REDIS_AVAILABLE = True
else:
    try:
        from redis.asyncio import Redis

        REDIS_AVAILABLE = True
    except ImportError:
        logger.debug("redis_not_available")
        Redis = None
        REDIS_AVAILABLE = False


class InMemoryCacheService:
    #采用内存缓存的方式进程结束缓存就会释放，并且多个进程数据不共享
    """Simple in-memory TTL cache fallback when Valkey is not available."""

    def __init__(self, default_ttl: int = 60):
        """Initialize in-memory cache.

        Args:
            default_ttl: Default time-to-live in seconds for cache entries.
        """
        #采用键值对缓存，值为包含两个元素的元组，分别是缓存过期时间和缓存内容
        self._cache: dict[str, tuple[float, str]] = {}
        self._default_ttl = default_ttl

    async def initialize(self) -> None:
        """No-op for in-memory cache."""
        logger.info("cache_initialized", backend="in_memory", ttl=self._default_ttl)

    #惰性删除它在读取缓存时才检查缓存是否过期，如果已经过期，就删除对应的数据。
    async def get(self, key: str) -> Optional[str]:
        """Get a value from cache.

        Args:
            key: The cache key.

        Returns:
            The cached value, or None if not found or expired.
        """
        entry = self._cache.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.monotonic() > expires_at:
            del self._cache[key]
            return None
        return value

    async def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """Set a value in cache with TTL.

        Args:
            key: The cache key.
            value: The value to cache.
            ttl: Time-to-live in seconds. Uses default if not specified.
        """
        #没有引入时间偏移量，会造成缓存雪崩
        expires_at = time.monotonic() + (ttl or self._default_ttl)
        self._cache[key] = (expires_at, value)

    async def delete(self, key: str) -> None:
        """Delete a value from cache.

        Args:
            key: The cache key.
        """
        self._cache.pop(key, None)

    async def close(self) -> None:
        """Clear the in-memory cache."""
        self._cache.clear()

#Valkey 是从 Redis 分支发展而来的开源内存数据库，兼容 Redis 协议
class ValkeyCacheService:
    """Redis/Valkey cache backend for distributed caching."""

    def __init__(self, default_ttl: int = 60):
        """Initialize cache service with Redis client.

        Args:
            default_ttl: Default time-to-live in seconds for cache entries.
        """
        self._client: Optional[Redis] = None
        self._default_ttl = default_ttl

    async def initialize(self) -> None:
        """Connect to Redis/Valkey server."""
        client = Redis(
            host=settings.VALKEY_HOST,
            port=settings.VALKEY_PORT,
            db=settings.VALKEY_DB,
            password=settings.VALKEY_PASSWORD or None,
            max_connections=settings.VALKEY_MAX_CONNECTIONS,
            decode_responses=True,
        )
        #cast() 是 Python 标准库 typing 提供的函数
        #cast(目标类型, 对象)，意思是告诉 PyCharm 等静态类型检查工具，你希望将这个对象视为某种类型。
        #cast() 不会改变对象，也不会影响异步操作的执行。
        #aitable 表示一个可以被 await 的对象。Awaitable[bool]表示等待完成后，得到bool 类型结果的对象。
        await cast(Awaitable[bool], client.ping())
        #这里先完成对象的初始化和验证，再将其保存到供其他方法使用的实例属性中。如果不验证直接赋值的话，
        # 要是数据库连接失败了，实例属性依然会保存一个无效的客户端对象
        self._client = client
        logger.info(
            "cache_initialized",
            backend="redis",
            host=settings.VALKEY_HOST,
            port=settings.VALKEY_PORT,
            ttl=self._default_ttl,
        )
    #注意Redis的连接池耗尽后，默认抛出异常返回None，接着查询数据库，这也是缓存降级的一种场景
    #而postgresql默认等待
    async def get(self, key: str) -> Optional[str]:
        """Get a value from Valkey.

        Args:
            key: The cache key.

        Returns:
            The cached value, or None if not found.
        """
        if not self._client:
            return None
        try:
            return await self._client.get(key)
        except Exception as e:
            #这里查询缓存失败了记录日志
            #缓存的主要作用是提高性能。对于这类业务，允许缓存失效可以提高系统的可用性。
            logger.warning("cache_get_failed", key=key, error=str(e))
            return None

    async def set(self, key: str, value: str, ttl: Optional[int] = None) -> None:
        """Set a value in Valkey with TTL.

        Args:
            key: The cache key.
            value: The value to cache.
            ttl: Time-to-live in seconds. Uses default if not specified.
        """
        if not self._client:
            return
        try:
            await self._client.set(key, value, ex=(ttl or self._default_ttl))
        except Exception as e:
            logger.warning("cache_set_failed", key=key, error=str(e))

    async def delete(self, key: str) -> None:
        """Delete a value from Valkey.

        Args:
            key: The cache key.
        """
        #假设用户更新了数据库，缓存应该怎么做？答案是删除缓存，下次查询再添加缓存
        #1、如果每次更新数据库都同步更新缓存，缓存是不一定被查询的，可能前几次的更新都没有被使用过可能造成资源浪费
        #2、存在并发问题，假设A、B用户提示更新数据库，A晚于B，但是缓存更新时是B晚于A，就导致缓存与数据库的数据没有对齐
        #还有一个经典问题，修改数据时要更新数据库，再删除缓存，如果先删除缓存可能出现这种情况：
        #用户A请求更新，会先删除缓存，此时数据未更新，用户B请求查询缓存，此时缓存未命中，请求数据库，数据还未更新完成，依旧是原数据，接着
        #缓存会拿B查到的数据写入缓存，最后A才更新完数据库，这就导致了缓存与数据库的内容不一致
        if not self._client:
            return
        try:
            await self._client.delete(key)
        except Exception as e:
            logger.warning("cache_delete_failed", key=key, error=str(e))

    async def close(self) -> None:
        """Close the Valkey connection."""
        if self._client:
            await self._client.aclose()
            logger.info("cache_connection_closed")


def _create_cache_service() -> InMemoryCacheService | ValkeyCacheService:
    """Create the appropriate cache service based on configuration.

    Returns:
        A cache service instance (Redis if configured, otherwise in-memory).
    """
    ttl = settings.CACHE_TTL_SECONDS

    if settings.VALKEY_HOST and REDIS_AVAILABLE:
        return ValkeyCacheService(default_ttl=ttl)

    if settings.VALKEY_HOST and not REDIS_AVAILABLE:
        logger.warning(
            "redis_client_not_installed",
            hint="install with: uv add redis --optional cache",
        )

    return InMemoryCacheService(default_ttl=ttl)


def cache_key(prefix: str, *parts: str) -> str:
    """Build a cache key with a prefix and hashed parts.

    Args:
        prefix: The cache key prefix (e.g., "memory").
        *parts: Additional parts to include in the key.

    Returns:
        A deterministic cache key string.
    """
    #假设用户向 Agent 提问了一段长达 2000 字的问题，如果直接使用原始问题作为 Redis 的 key，就会导致键名很长。
    #经过这个函数处理，无论输入内容有多长，哈希部分始终只有 16 个字符。
    #特点：key长度固定，相同输入结果相同，前缀分类，用于区分不同业务的缓存，减少明文暴露
    #传入*parts需要传入用户id，不然不同用户提相同问题会造成缓存覆盖和信息泄露
    raw = ":".join(parts)
    hashed = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{prefix}:{hashed}"


# Global cache service singleton — initialized lazily in lifespan
cache_service = _create_cache_service()
