import asyncio

from app.core.cache import cache_service


async def main():
    # 查看实际使用的缓存服务
    print(type(cache_service))

    # 初始化缓存服务
    await cache_service.initialize()

    try:
        # 写入缓存
        await cache_service.set("study:test:001", "你好Redis", ttl=60)

        # 读取缓存
        result = await cache_service.get("study:test:001")
        print("读取结果：", result)

        # 删除缓存
        await cache_service.delete("study:test:001")

        # 再次读取
        result = await cache_service.get("study:test:001")
        print("删除后读取结果：", result)

    finally:
        # 释放连接资源
        await cache_service.close()


if __name__ == "__main__":
    asyncio.run(main())