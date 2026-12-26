"""Initial schema.

Revision ID: b25d38b0cd7c
Revises:
Create Date: 2026-04-12 17:35:38.132952

"""
# Alembic是一个与 SQLAlchemy 配合使用的数据库结构版本管理工具，可以简单理解为数据库的git工具
# ORM模型使用create_all()创建表示只会创建不存在的表，如果往模型添加字段，再次创建也不会新增字段
# 本文件是数据库迁移脚本

from typing import Sequence, Union

import sqlalchemy as sa
import sqlmodel  # noqa: F401

from alembic import op

#版本变量不能随意更改，alembic会自动读取，函数名同样是约定好的
# revision identifiers, used by Alembic.
revision: str = "b25d38b0cd7c"  # pragma: allowlist secret      #当前版本
down_revision: Union[str, Sequence[str], None] = None           #上一个版本
branch_labels: Union[str, Sequence[str], None] = None           #迁移分支标签
depends_on: Union[str, Sequence[str], None] = None              #额外依赖的迁移版本


def upgrade() -> None:
    """Upgrade schema.升级数据库"""
    #op是Alembic 提供的数据库迁移操作接口。
    op.create_table(
        "user",
        #sa.Column("字段名", 数据类型, 字段配置)
        #这段建表代码没有直接使用 ORM 模型，而是使用了 Alembic 的操作接口和 SQLAlchemy Core 的表结构定义。
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("email", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("hashed_password", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("username", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_user_email"), "user", ["email"], unique=True)
    op.create_table(
        "session",
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("name", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("username", sqlmodel.sql.sqltypes.AutoString(), nullable=True),
        #外键约束，在PostgreSQL 默认情况下，如果直接删除被其他表外键引用的表，数据库会拒绝执行该操作。
        sa.ForeignKeyConstraint(["user_id"], ["user.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "thread",
        sa.Column("id", sqlmodel.sql.sqltypes.AutoString(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    """Downgrade schema.回退数据库"""
    op.drop_table("thread")
    op.drop_table("session")
    op.drop_index(op.f("ix_user_email"), table_name="user")
    op.drop_table("user")
