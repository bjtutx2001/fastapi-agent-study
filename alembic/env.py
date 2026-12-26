"""Alembic environment configuration.

Loads the database URL from the application's settings so migrations
stay in sync with the running app configuration.
"""

from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool
from sqlmodel import SQLModel

from alembic import context
from app.core.config import settings
from app.models.session import Session  # noqa: F401
from app.models.thread import Thread  # noqa: F401
#导入 User 的目的，就是利用模块导入时执行类定义的副作用，确保对应的表结构已经注册到共享的 metadata 中，供 Alembic 使用。
from app.models.user import User  # noqa: F401

# Alembic Config object
config = context.config

# Set up Python logging from the ini file
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Build the database URL from app settings
DATABASE_URL = (
    f"postgresql://{settings.POSTGRES_USER}:{settings.POSTGRES_PASSWORD}"
    f"@{settings.POSTGRES_HOST}:{settings.POSTGRES_PORT}/{settings.POSTGRES_DB}"
)
#config.set_main_option() 仅修改当前内存中的 Alembic 配置对象，不会修改磁盘上的 alembic.ini 文件
config.set_main_option("sqlalchemy.url", DATABASE_URL)

# Point Alembic at our SQLModel metadata for autogenerate support
#SQLModel 直接将创建数据库模型（ORM映射）和pydantic数据校验整合到了一个框架中
# 获取目标数据库结构的元数据,就是保存模型对象的表结构信息
target_metadata = SQLModel.metadata

# Tables managed by external systems (LangGraph checkpointer, mem0, pgvector)
# that Alembic should never touch.
EXCLUDE_TABLES = {
    "checkpoint_blobs",         #存储不同版本的状态通道数据
    "checkpoint_writes",        #存储图执行过程中各任务的中间写入结果
    "checkpoint_migrations",    #记录 Checkpointer 自身的数据库迁移版本
    "checkpoints",              #存储图的状态快照及相关元数据
    "longterm_memory",          #存储长期记忆及其向量数据
    "mem0migrations",           #Mem0 内部使用的辅助集合，与遥测配置有关
}


def include_object(object, name, type_, reflected, compare_to):
    """Filter out tables managed by external systems."""
    if type_ == "table" and name in EXCLUDE_TABLES:
        return False
    return True


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode.

    Emits SQL to stdout instead of executing against the database.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        include_object=include_object,
    )

    with context.begin_transaction():
        #run_migrations是alembic提供的迁移接口函数
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode.

    Creates an engine and runs migrations against the live database.
    """
    #engine_from_config()	从配置字典中提取参数创建引擎
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        #NullPool 是 SQLAlchemy 提供的一种不保留空闲连接的连接池实现,这里的场景是数据库迁移,不需要保留数据库连接
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            include_object=include_object,
        )

        #begin_transaction()用于创建一个事务上下文管理器。可以理解为:
        """
            transaction = connection.begin()
            try:
                context.run_migrations()
                transaction.commit()
            except Exception:
                transaction.rollback()
                raise
        """
        with context.begin_transaction():
            context.run_migrations()


#离线模式和在线模式:
#在线模式直接对数据库进行更改
#离线模式生成SQL语句,实际开发中,自己不一定有数据库操作权限,需要离线模式生成SQL脚本,由数据库管理人员进行数据库操作
#离线模式由于无法直接读取数据库,获取不到数据库的版本信息,默认会执行所有的迁移文件,需要在命令行手动指定当前版本
#例如alembic upgrade 001:head --sql       从001执行到最新版本,--sql表示输出sql,离线模式
#is_offline_mode是alembic提供的状态读取接口
if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
