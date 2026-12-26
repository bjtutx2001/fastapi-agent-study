import asyncio
#time和datatime.time的区别：time主要用于时间戳、程序计时、线程休眠等操作。datatime用于获取时间日期
import time

from langchain_core.messages import HumanMessage

from app.services.memory import memory_service
from app.core.cache import cache_service

async def main():
    await memory_service.initialize()
    await cache_service.initialize()

    memory = memory_service._memory

    try:
        user_id = "test_user_002"

        #添加记忆
        # messages = [
        #     HumanMessage(
        #         content="我叫小明，是一名计算机专业的研究生，我喜欢使用Python编程。"
        #     )
        # ]
        # await memory_service.add(user_id, messages)

        # #查询相关记忆
        # results = await memory.search(
        #     user_id=user_id,
        #     query="我喜欢使用什么编程语言？"
        # )
        # print("检索结果：")
        # for item in results["results"]:
        #     print(item)

        # # 获取当前用户的全部长期记忆
        # results = await memory.get_all(user_id=user_id)
        #
        # print("当前用户的长期记忆：")
        ##大模型在提取记忆时，将 User 作为统一的用户指代，同时将姓名作为一条独立的事实保存。
        # for item in results["results"]:
        #     print(item["memory"])

        #测试实际的缓存命中
        #潜在问题：假设同一个用户提出三个不同的问题，语义类似，但是原文不一样这三个问题会生成三个不同的缓存键（缓存键采用的是原文+id哈希）
        #
        query = "我喜欢使用什么编程语言？"
        for i in range(2):
            start = time.perf_counter()

            result = await memory_service.search(
                user_id=user_id,
                query=query
            )

            end = time.perf_counter()

            print(f"第{i+1}次查询结果：")
            print(result)
            print(f"查询耗时：{end-start:.4f}秒")


    finally:
        await cache_service.close()
        memory.vector_store.connection_pool.close()
        memory._telemetry_vector_store.connection_pool.close()

        print("数据库连接池已关闭")


if __name__ == "__main__":
    asyncio.run(main())