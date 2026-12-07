"""A customer's world erased, and where replay starts her (v91).

When a customer's world was erased (customers.erased_at); a conversation
closed for erasure whose text is yet to go (conversations.erasing: a
customer's erasure closes all hers in one transaction and erases their text
after, a batch at a time); the customer an outbox ticket is about
(outbox.user_id), by which her world's erasure finds the tickets that quote
her; and the world of a customer as it stood when something of hers was
erased (world_snapshots), from which replay starts her (erasure.py,
replay.py).

Three columns: two nullable, one NOT NULL with a constant default -- on
PostgreSQL 11 and later each a change to the catalog alone, no table
rewritten -- and a table.

The tickets kept before it are tagged with their customer as v91 tags them,
from their payload's user_id: on PostgreSQL in a statement of its own, after
the columns are committed, as 0005 tagged its answers -- it locks the rows it
tags, not the table. So are the result digests of the tool calls of the
conversations erased before it emptied, as v91 empties an erased call's (a
digest of what she was told confirms a guess at it: a card's last four
digits came back from one in 0.02 s, v91's second review).

Two indexes, built CONCURRENTLY on PostgreSQL, outside the migration's
transaction: the conversations whose text is yet to be erased (partial: rows
only between an erasure's closing and its batches), and the tickets by
customer. A build that fails leaves the columns made and an index marked
invalid; the migration run again drops that and builds it anew.

A process of v90's on a database migrated to 0006 does not write the new
columns -- a ticket it writes names no customer, which her world's erasure
finds by its payload -- nor knows them: it opens a conversation for a
customer erased, erases a customer without her world, and shows the text of
a conversation closed for erasure that a batch has not reached. Erase
customers once every process is v91's. One of v91's on a database not yet
migrated fails its requests: migrate first.

Down: the indexes, the table and the columns go -- and with them which
customers' worlds were erased (their rows stay as erased) and where replay
would have started them.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-07
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = '0006'
down_revision: str | Sequence[str] | None = '0005'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = (('customers', sa.Column('erased_at', sa.DateTime(timezone=True), nullable=True)),
           ('conversations', sa.Column('erasing', sa.Boolean(), nullable=False,
                                       server_default=sa.false())),
           ('outbox', sa.Column('user_id', sa.String(length=64), nullable=True)))
INDEXES = (('ix_conversations_erasing', 'conversations', ['tenant_id', 'user_id'], 'erasing'),
           ('ix_outbox_tenant_user', 'outbox', ['tenant_id', 'user_id'], None))


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    for table, column in COLUMNS:
        if column.name not in {c['name'] for c in inspector.get_columns(table)}:
            op.add_column(table, column)
    if 'world_snapshots' not in inspector.get_table_names():
        op.create_table(
            'world_snapshots',
            sa.Column('tenant_id', sa.String(length=64), nullable=False),
            sa.Column('user_id', sa.String(length=64), nullable=False),
            sa.Column('write_seq', sa.BigInteger(), nullable=False),
            sa.Column('why', sa.String(length=16), nullable=False),
            sa.Column('rows', sa.JSON().with_variant(JSONB(), 'postgresql'), nullable=False),
            sa.Column('taken_at', sa.DateTime(timezone=True), nullable=False),
            sa.ForeignKeyConstraint(['tenant_id', 'user_id'],
                                    ['customers.tenant_id', 'customers.user_id'],
                                    name='fk_world_snapshots_user_id_customers'),
            sa.ForeignKeyConstraint(['tenant_id'], ['tenants.tenant_id'], ondelete='CASCADE',
                                    name='fk_world_snapshots_tenant_id_tenants'),
            sa.PrimaryKeyConstraint('tenant_id', 'user_id', name='pk_world_snapshots'))
    postgres = op.get_bind().dialect.name == "postgresql"
    # The tickets kept before 0006, tagged; run again, the tagged are left.
    tag = sa.text("UPDATE outbox SET user_id = payload ->> 'user_id' "
                  "WHERE user_id IS NULL AND payload ->> 'user_id' IS NOT NULL"
                  if postgres else
                  "UPDATE outbox SET user_id = json_extract(payload, '$.user_id') "
                  "WHERE user_id IS NULL AND json_extract(payload, '$.user_id') IS NOT NULL")
    # The digests of the calls of conversations erased before 0006, emptied;
    # run again, none is left to.
    digests = sa.text("UPDATE tool_calls SET result_sha = '' WHERE result_sha <> '' "
                      "AND conversation_id IN (SELECT conversation_id FROM conversations "
                      "WHERE erased_at IS NOT NULL)")
    if postgres:
        with op.get_context().autocommit_block():
            op.execute(tag)
        with op.get_context().autocommit_block():
            op.execute(digests)
    else:
        op.execute(tag)
        op.execute(digests)
    for name, table, columns, where in INDEXES:
        kw = {} if where is None else {"postgresql_where": sa.text(where),
                                       "sqlite_where": sa.text(where)}
        if postgres:
            with op.get_context().autocommit_block():
                op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
                op.create_index(name, table, columns, postgresql_concurrently=True, **kw)
        else:
            op.execute(f"DROP INDEX IF EXISTS {name}")
            op.create_index(name, table, columns, **kw)


def downgrade() -> None:
    for name, table, _columns, _where in INDEXES:
        op.drop_index(name, table_name=table)
    op.drop_table('world_snapshots')
    for table, column in COLUMNS:
        with op.batch_alter_table(table) as batch:
            batch.drop_column(column.name)
