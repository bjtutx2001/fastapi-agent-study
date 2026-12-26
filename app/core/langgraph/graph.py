"""This file contains the LangGraph Agent/workflow and interactions with the LLM."""

import asyncio
from typing import (
    AsyncGenerator,
    Optional,
)
from urllib.parse import quote_plus

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import (
    END,
    StateGraph,
)
from langchain_core.runnables.config import RunnableConfig
from langgraph.graph.state import (
    Command,
    CompiledStateGraph,
)
from langgraph.types import (
    RetryPolicy,
    StateSnapshot,
)
from psycopg import (
    AsyncConnection,
    sql,
)
from psycopg.rows import (
    DictRow,
    dict_row,
)
from psycopg_pool import AsyncConnectionPool

from app.core.config import settings
from app.core.langgraph.tools import tools
from app.core.logging import logger
from app.core.metrics import llm_inference_duration_seconds
from app.core.observability import langfuse_callback_handler
from app.core.prompts import load_system_prompt
from app.schemas import (
    GraphState,
    Message,
)
from app.services.llm import llm_service
from app.services.memory import memory_service
from app.utils import (
    dump_messages,
    extract_text_content,
    prepare_messages,
    process_llm_response,
)
from app.utils.tasks import create_background_task

PostgresConnPool = AsyncConnectionPool[AsyncConnection[DictRow]]


class LangGraphAgent:
    """Manages the LangGraph Agent/workflow and interactions with the LLM.

    This class handles the creation and management of the LangGraph workflow,
    including LLM interactions, database connections, and response processing.
    """

    def __init__(self):
        """Initialize the LangGraph Agent with necessary components."""
        # Use the LLM service with tools bound
        self.llm_service = llm_service
        self.llm_service.bind_tools(tools)
        self.tools_by_name = {tool.name: tool for tool in tools}
        self._connection_pool: Optional[PostgresConnPool] = None
        self._graph: Optional[CompiledStateGraph] = None
        logger.info(
            "langgraph_agent_initialized",
            model=settings.DEFAULT_LLM_MODEL,
            environment=settings.ENVIRONMENT.value,
        )

    #之间redis已经建立的连接，为什么这里还要建？保存图的state，并且图的连接池采用的是异步连接池，普通业务采用的是同步连接池
    #即使都采用同步方式，实际开发也建议可以拆分连接池，因为：资源隔离，假设某一个时间agent把所有的连接池都占用了，那么普通业务的连接就会暂时失效
    async def _get_connection_pool(self) -> PostgresConnPool:
        """Get a PostgreSQL connection pool using environment-specific settings.

        Returns:
            AsyncConnectionPool: The open connection pool.

        Raises:
            Exception: If the pool cannot be created, in every environment.
        """
        if self._connection_pool is None:
            try:
                # Configure pool size based on environment
                max_size = settings.POSTGRES_POOL_SIZE

                connection_url = (
                    "postgresql://"
                    f"{quote_plus(settings.POSTGRES_USER)}:{quote_plus(settings.POSTGRES_PASSWORD)}"
                    f"@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}"
                )

                self._connection_pool = AsyncConnectionPool(
                    connection_url,
                    open=False,         #此时主要完成连接池对象的创建和参数配置，尚未启动连接池的后台工作任务
                    max_size=max_size,
                    kwargs={
                        "autocommit": True,
                        "connect_timeout": 5,
                        "prepare_threshold": None,
                        "row_factory": dict_row,
                    },
                )
                #这里如果连接池打开失败会一直存在连接错误的连接池并且无法重新初始化连接池
                await self._connection_pool.open()      #这是才是真的启动连接池，_connection_pool。close()代表关闭资源，不是销毁资源
                #为什么要创建时关闭，创建完再立即打开？
                #因为 Python 的 __init__()（AsyncConnectionPool的初始化方法） 是普通的同步初始化方法，不能直接在其中使用 await。
                # 因此，异步资源经常采用这种设计，将对象创建与异步资源初始化分开。
                logger.info("connection_pool_created", max_size=max_size, environment=settings.ENVIRONMENT.value)
            except Exception as e:
                logger.exception(
                    "connection_pool_creation_failed", error=str(e), environment=settings.ENVIRONMENT.value
                )
                # Never degrade silently: the checkpointer is the only store for
                # conversation history and HITL resume state. Serving without it
                # loses data rather than surfacing an outage.
                raise e
        return self._connection_pool

    async def _chat(self, state: GraphState, config: RunnableConfig) -> Command:
        """Process the chat state and generate a response.

        Args:
            state (GraphState): The current state of the conversation.
            config (RunnableConfig): The runnable configuration for this invocation.

        Returns:
            Command: Command object with updated state and next node to execute.
        """
        # Get the current LLM instance for metrics
        current_llm = self.llm_service.get_llm()
        model_name = (
            current_llm.model_name
            if current_llm and hasattr(current_llm, "model_name")
            else settings.DEFAULT_LLM_MODEL
        )

        username = config.get("metadata", {}).get("username")
        thread_id = config.get("configurable", {}).get("thread_id")
        SYSTEM_PROMPT = load_system_prompt(username=username, long_term_memory=state.long_term_memory)

        # Prepare messages with system prompt
        messages = prepare_messages(state.messages, SYSTEM_PROMPT)

        try:
            # Use LLM service with automatic retries and circular fallback
            with llm_inference_duration_seconds.labels(model=model_name).time():
                response_message = await self.llm_service.call(dump_messages(messages))

            # Process response to handle structured content blocks
            response_message = process_llm_response(response_message)

            logger.info(
                "llm_response_generated",
                session_id=thread_id,
                model=model_name,
                environment=settings.ENVIRONMENT.value,
            )

            # Determine next node based on whether there are tool calls
            if isinstance(response_message, AIMessage) and response_message.tool_calls:
                goto = "tool_call"
            else:
                goto = END

            return Command(update={"messages": [response_message]}, goto=goto)
        except Exception as e:
            logger.error(
                "llm_call_failed_all_models",
                session_id=thread_id,
                error=str(e),
                environment=settings.ENVIRONMENT.value,
            )
            raise Exception(f"failed to get llm response after trying all models: {str(e)}")

    # Define our tool node
    async def _tool_call(self, state: GraphState) -> Command:
        """Process tool calls from the last message.

        Args:
            state: The current agent state containing messages and tool calls.

        Returns:
            Command: Command object with updated messages and routing back to chat.
        """
        tool_calls = state.messages[-1].tool_calls

        async def _execute_tool(tool_call: dict) -> ToolMessage:
            tool_result = await self.tools_by_name[tool_call["name"]].ainvoke(tool_call["args"])
            return ToolMessage(
                content=tool_result,
                name=tool_call["name"],
                tool_call_id=tool_call["id"],
            )

        # Execute tool calls concurrently when multiple are requested
        if len(tool_calls) == 1:
            outputs = [await _execute_tool(tool_calls[0])]
        else:
            outputs = list(await asyncio.gather(*[_execute_tool(tc) for tc in tool_calls]))
        #这里调用工具没有进行工具的异常隔离，和设置超时时间以及超时重试
        #异常隔离
        #asyncio.gather有一个默认参数return_exceptions=False，假设并发的调用三个工具请求，只要有其中一个任务的执行，并抛出了异常
        #gather() 会将首先遇到的异常向外抛出。其他任务会继续执行，但是不会返回结果
        #只有设置了return_exceptions=True，才会将所有结果返回，
        #实际开发中，可以对工具的执行封装一个函数，进行统一的异常捕获与处理
        #超时时间
        #可以通过asyncio.wait_for(tool(),timeout=5)为每个工具单独设置超时时间（可以统一设置所有工具的超时时间，但是统一设置更符号异常隔离的要求）
        #超时重试
        #通过在同一封装的工具执行函数内部增加循环，控制超时重试次数，但是并不是所有业务都可以进行超时重试，需要幂等的业务
        #如果是非幂等业务，比如转账，可以引入幂等键，为非幂等业务生成独立的业务标识

        return Command(update={"messages": outputs}, goto="chat")
    #工具执行完之后，还要继续跳转啊到chat节点，1、大模型判断用户任务是否完成，2、将工具执行结果变得可读

    async def create_graph(self) -> CompiledStateGraph:
        """Create and configure the LangGraph workflow.

        Returns:
            CompiledStateGraph: The configured LangGraph instance, always with a checkpointer.

        Raises:
            Exception: If the graph cannot be built, in every environment.
        """
        if self._graph is None:
            try:
                graph_builder = StateGraph(GraphState)
                graph_builder.add_node("chat", self._chat, destinations=("tool_call", END))
                graph_builder.add_node(
                    "tool_call",
                    self._tool_call,
                    destinations=("chat",),     #用于声明当前节点可能跳转到哪些目标节点，主要供工作流可视化使用，本身不控制工作流的实际执行路径
                    #设置重试策略，假设 Agent 调用联网搜索工具，但是由于网络波动，第一次调用失败了。如果没有重试机制，这次异常就可能导致整个工作流执行失败。
                    #max_attempts=3表示最多执行三次，重试两次
                    retry_policy=RetryPolicy(max_attempts=3),
                    #这里将重试策略绑定到整个工具节点，如果工具节点有多个工具调用，假设某一次调用期间之后最后一个工具调用失败，重试会导致所有工具都重试
                    #因此实际开发对具有副作用的操作配置重试策略是，要考虑幂等问题
                    #常见处理方式：
                    #- 使用唯一业务请求 ID 防止重复执行。
                    # - 将不同工具拆分为独立节点。
                    # - 在单个工具内部实现重试机制。
                    # - 对不适合重试的操作关闭自动重试。
                    #LangGraph 的 RetryPolicy 提供了一个参数：retry_on用于决定哪些异常可以触发重试，这里没传采用默认策略
                    #默认采用黑名单机制，排除指定异常，其他异常允许重试，并对部分异常进行特殊处理。
                )
                graph_builder.set_entry_point("chat")
                graph_builder.set_finish_point("chat")
                #- END 决定当前路径是否继续。
                # - 同一个工作流可以同时存在多条活跃路径。
                # - 所有路径都不再产生后续任务时，整个工作流才正常结束。

                # Raises if the pool cannot be created — no checkpointer, no service.
                connection_pool = await self._get_connection_pool()
                checkpointer = AsyncPostgresSaver(connection_pool)
                #这里没有使用异步锁，如果在初始化的同时其他用户也进行了初始化请求，可能会创建两次工作流，后创建的覆盖前一个
                #通常在判断是否为空之前加入获取锁的操作
                #可以采用双重检查锁：
                # async def _get_graph(self):
                #     if self._graph is None:  # 第一次检查
                #         async with self._lock:
                #             if self._graph is None:  # 第二次检查
                #                 self._graph = await self.create_graph()
                #
                #     return self._graph
                #锁外第一次判断，避免工作流已经创建后，每次请求都需要获取锁
                #锁内第二此判断，防止等待锁期间其他协程已完成初始化
                #重试等待时间之指数退避（Exponential Backoff）：
                #假设 Agent 调用第三方 API，由于服务器负载过高，返回了 503 错误。此时立即重试，依旧会失败，常用的做法就是增加每次等待的时间
                #重试时间同样需要加入时间偏移，不然会发生重试风暴，这种大量请求同时失败、同时重试，导致服务器负载再次升高的现象，通常称为重试风暴（Retry Storm），严重时可能引发服务雪崩。
                await checkpointer.setup()  #使用的仍然是之前的 PostgreSQL 数据库，只是创建了不同的表，并且这些表由 LangGraph 自己管理。
                #创建的表类似
                #"checkpoint_blobs",
                # "checkpoint_writes",
                # "checkpoint_migrations",
                # "checkpoints",
                # "longterm_memory",
                #也就是之前在alembic忽略的表

                self._graph = graph_builder.compile(
                    checkpointer=checkpointer, name=f"{settings.PROJECT_NAME} Agent ({settings.ENVIRONMENT.value})"
                )

                logger.info(
                    "graph_created",
                    graph_name=f"{settings.PROJECT_NAME} Agent",
                    environment=settings.ENVIRONMENT.value,
                    has_checkpointer=checkpointer is not None,
                )
            except Exception as e:
                logger.exception("graph_creation_failed", error=str(e), environment=settings.ENVIRONMENT.value)
                raise e

        return self._graph

    async def _get_graph(self) -> CompiledStateGraph:
        """Return the compiled graph, creating it on first access.

        Raises:
            Exception: Propagated from ``create_graph()`` when initialisation
                fails. Callers can rely on the return being non-``None``.
        """
        if self._graph is None:
            self._graph = await self.create_graph()
        return self._graph

    async def get_response(
        self,
        messages: list[Message],
        session_id: str,        #会话id，当前会话唯一标识，保存的是短期记忆
        user_id: Optional[str] = None,
        username: Optional[str] = None,
    ) -> list[Message]:
        """Get a response from the LLM.

        Args:
            messages (list[Message]): The messages to send to the LLM.
            session_id (str): The session ID for the conversation.
            user_id (Optional[str]): The user ID for the conversation.
            username (Optional[str]): The display name of the user.

        Returns:
            list[Message]: The response from the LLM.
        """
        graph = await self._get_graph()
        callbacks: list[BaseCallbackHandler] = [langfuse_callback_handler] if settings.LANGFUSE_TRACING_ENABLED else []
        config: RunnableConfig = {
            "configurable": {"thread_id": session_id},
            "callbacks": callbacks,
            "metadata": {
                "user_id": user_id,
                "username": username,
                "session_id": session_id,
                "environment": settings.ENVIRONMENT.value,
                "debug": settings.DEBUG,
            },
        }#这里没有限制图的执行步数，默认是langgraph的25步，步数是要执行一个节点才算一步
        #为什么要限制步数：假设调用工具发生了数据库连接错误，工具返回错误的消息给模型，模型就会一直重复调用，造成大量的token浪费

        try:
            # Run state check and memory search concurrently to save 200-500ms
            state, relevant_memory = await asyncio.gather(
                graph.aget_state(config),   #aget_state() 是 LangGraph 提供的一个异步方法，用于获取指定会话当前保存的工作流状态快照StateSnapshot
                memory_service.search(user_id, messages[-1].content),
            )       #异步并发执行。是一个常用的后端性性能优化手段，同时完成查询短期记忆和检索长期记忆互不依赖，因此可以并发执行

            if state.next:
                logger.info("resuming_interrupted_graph", session_id=session_id, next_nodes=state.next)
                response = await graph.ainvoke(
                    Command(resume=messages[-1].content),
                    config=config,
                )       #invoke调用的本质走以下三步：1、根据当前会话id读取agentstate2、执行消息归并，3、执行工作流节点
                #AgentState 负责记录业务数据，LangGraph 运行时负责管理执行进度，Checkpointer 负责将这些信息持久化。
                #aget_state() 则将这些信息整理成一个 StateSnapshot 对象返回给你。在StateSnapshot中，通过value获取历史消息和业务字典，通过next、tasks等方法可以获得当前工作流下一步的节点和中断的任务信息
            else:
                relevant_memory = relevant_memory or "No relevant memory found."
                response = await graph.ainvoke(
                    input={"messages": dump_messages(messages), "long_term_memory": relevant_memory},
                    config=config,
                )

            # Check if the graph was interrupted during this invocation
            #invoke之后再次查询在StateSnapshot中，判断本次工作流是否产生了新的中断
            state = await graph.aget_state(config)
            if state.next:
                interrupt_value = state.tasks[0].interrupts[0].value if state.tasks else "Waiting for input."
                logger.info("graph_interrupted", session_id=session_id, interrupt_value=str(interrupt_value))
                return [Message(role="assistant", content=str(interrupt_value))]

            create_background_task(memory_service.add(user_id, response["messages"]))
            return self.__process_messages(response["messages"])
        except GraphInterrupt:
            state = await graph.aget_state(config)
            interrupt_value = state.tasks[0].interrupts[0].value if state.tasks else "Waiting for input."
            logger.info("graph_interrupted", session_id=session_id, interrupt_value=str(interrupt_value))
            return [Message(role="assistant", content=str(interrupt_value))]
        except Exception as e:
            logger.exception("get_response_failed", error=str(e), session_id=session_id)
            raise

    async def get_stream_response(
        self,
        messages: list[Message],
        session_id: str,
        user_id: Optional[str] = None,
        username: Optional[str] = None,
    ) -> AsyncGenerator[str, None]:
        """Get a stream response from the LLM.

        Args:
            messages (list[Message]): The messages to send to the LLM.
            session_id (str): The session ID for the conversation.
            user_id (Optional[str]): The user ID for the conversation.
            username (Optional[str]): The display name of the user.

        Yields:
            str: Tokens of the LLM response.
        """
        callbacks: list[BaseCallbackHandler] = [langfuse_callback_handler] if settings.LANGFUSE_TRACING_ENABLED else []
        config: RunnableConfig = {
            "configurable": {"thread_id": session_id},
            "callbacks": callbacks,
            "metadata": {
                "user_id": user_id,
                "username": username,
                "session_id": session_id,
                "environment": settings.ENVIRONMENT.value,
                "debug": settings.DEBUG,
            },
        }
        graph = await self._get_graph()

        try:
            # Run state check and memory search concurrently to save 200-500ms
            state, relevant_memory = await asyncio.gather(
                graph.aget_state(config),
                memory_service.search(user_id, messages[-1].content),
            )

            if state.next:
                logger.info("resuming_interrupted_graph_stream", session_id=session_id, next_nodes=state.next)
                graph_input = Command(resume=messages[-1].content)
            else:
                relevant_memory = relevant_memory or "No relevant memory found."
                graph_input = {"messages": dump_messages(messages), "long_term_memory": relevant_memory}

            async for token, _ in graph.astream(
                graph_input,
                config,
                stream_mode="messages",     #messages模式下，返回的内容可能是AIMessageChunk、AIMessage 和 ToolMessage和元数据(节点名称、执行步数)，stream_mode="messages" 并不是从 values 中提取 messages 字段进行输出。
            ):
                #过滤toolmessage
                if not isinstance(token, (AIMessage, AIMessageChunk)):
                    continue
                #模型可能返回空内容，但是有工具调用请求，因此需要过滤
                text = extract_text_content(token.content)
                if text:
                    yield text

            # After streaming completes, check for interrupt or update memory
            state = await graph.aget_state(config)
            if state.next:
                interrupt_value = state.tasks[0].interrupts[0].value if state.tasks else "Waiting for input."
                logger.info("graph_interrupted_stream", session_id=session_id, interrupt_value=str(interrupt_value))
                yield str(interrupt_value)
            elif state.values and "messages" in state.values:
                create_background_task(memory_service.add(user_id, state.values["messages"]))
        except GraphInterrupt:
            state = await graph.aget_state(config)
            interrupt_value = state.tasks[0].interrupts[0].value if state.tasks else "Waiting for input."
            logger.info("graph_interrupted_stream", session_id=session_id, interrupt_value=str(interrupt_value))
            yield str(interrupt_value)
        except Exception as stream_error:
            logger.exception("stream_processing_failed", error=str(stream_error), session_id=session_id)
            raise stream_error

    async def get_chat_history(self, session_id: str) -> list[Message]:
        """Get the chat history for a given thread ID.

        Args:
            session_id (str): The session ID for the conversation.

        Returns:
            list[Message]: The chat history.
        """
        graph = await self._get_graph()

        config: RunnableConfig = {"configurable": {"thread_id": session_id}}
        state: StateSnapshot = await graph.aget_state(config=config)
        return self.__process_messages(state.values["messages"]) if state.values else []

    #清洗工作流中的消息，将其转换成前端需要的数据格式，比如前端不需要系统提示词、aimessage
    def __process_messages(self, messages: list[BaseMessage]) -> list[Message]:
        openai_style_messages = convert_to_openai_messages(messages)
        # keep just assistant and user messages
        return [
            Message(role=message["role"], content=str(message["content"]))
            for message in openai_style_messages
            if message["role"] in ["assistant", "user"] and message["content"]
        ]

    async def clear_chat_history(self, session_id: str) -> None:
        """Clear all chat history for a given thread ID.

        Args:
            session_id: The ID of the session to clear history for.

        Raises:
            Exception: If there's an error clearing the chat history.
        """
        try:
            # Make sure the pool is initialized in the current event loop
            conn_pool = await self._get_connection_pool()
            if conn_pool is None:
                raise RuntimeError("connection pool unavailable; cannot clear chat history")

            # Batch all DELETEs in a single pipeline round-trip
            async with conn_pool.connection() as conn:
                async with conn.pipeline():
                    for table in settings.CHECKPOINT_TABLES:
                        await conn.execute(
                            sql.SQL("DELETE FROM {} WHERE thread_id = %s").format(sql.Identifier(table)),
                            (session_id,),
                        )
                logger.info(
                    "checkpoint_tables_cleared_for_session",
                    tables=settings.CHECKPOINT_TABLES,
                    session_id=session_id,
                )

        except Exception as e:
            logger.error(
                "clear_chat_history_operation_failed",
                session_id=session_id,
                error=str(e),
            )
            raise
