"""What is erased, and when (v89).

A tenant's retention period (tenants.retention_days; null: the deployment's
PASAR_RETENTION_DAYS), the time a conversation's text was erased
(conversations.erased_at), and the conversation a message's Idempotency-Key
is for (idempotency_keys.conversation_id), whose kept answer holds what was
said and goes when the conversation is erased (erasure.py). Three nullable
columns: on PostgreSQL each is a change to the catalog alone, no table
rewritten.

Two indexes, built CONCURRENTLY on PostgreSQL, outside the migration's
transaction, so that writes go on while they build: the conversations not yet
erased, by tenant and age -- what a retention sweep looks through; an erased
one leaves it -- and the keys by conversation. A build that fails leaves the
columns made and an index marked invalid; the migration run again drops that
and builds it anew.

The answers kept before it are tagged as v89 tags them: a turn's answer, as
the API sends it (the JSON of TurnResult: {"conversation_id":"cv_...",
"turn":...), names its conversation in its first 47 characters; an answer to
an opening, or an error, holds nothing a customer said, and is left as it is.
On PostgreSQL the tagging is a statement of its own, after the columns are
committed: it locks the rows it tags, not their tables.

A process of v88's on a database migrated to 0005 does not read the columns:
the answers it keeps name no conversation, and an erasure does not reach them
-- a retry under such a key is answered with the erased reply until the key
expires, and the answer stays until `gc` forgets it (a rolling upgrade's
window). One of v89's on a database not yet migrated fails its requests:
migrate first.

Down: the indexes and the columns go -- and with erased_at, which
conversations were erased (their text stays erased).

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-05
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0005'
down_revision: str | Sequence[str] | None = '0004'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = (('tenants', sa.Column('retention_days', sa.Integer(), nullable=True)),
           ('conversations', sa.Column('erased_at', sa.DateTime(timezone=True), nullable=True)),
           ('idempotency_keys', sa.Column('conversation_id', sa.String(length=32),
                                          nullable=True)))
INDEXES = (('ix_conversations_unerased', 'conversations', ['tenant_id', 'created_at'],
            'erased_at IS NULL'),
           ('ix_idempotency_keys_conversation', 'idempotency_keys', ['conversation_id'],
            'conversation_id IS NOT NULL'))


def upgrade() -> None:
    # The columns are committed before the indexes are built (CONCURRENTLY,
    # below): a run that failed building one has made them, and the run
    # again goes on from there.
    inspector = sa.inspect(op.get_bind())
    for table, column in COLUMNS:
        if column.name not in {c['name'] for c in inspector.get_columns(table)}:
            op.add_column(table, column)
    # The answers kept before 0005, tagged; run again, the tagged are left.
    # On PostgreSQL a statement of its own, once the columns are committed:
    # in their transaction it would hold their tables' locks -- every turn
    # waiting -- while it reads a day's answers.
    tag = sa.text(
        "UPDATE idempotency_keys SET conversation_id = substr(response, 21, 27) "
        "WHERE conversation_id IS NULL AND response LIKE :turn"
    ).bindparams(turn='{"conversation_id":"cv_' + "_" * 24 + '","turn":%')
    postgres = op.get_bind().dialect.name == "postgresql"
    if postgres:
        with op.get_context().autocommit_block():
            op.execute(tag)
    else:
        op.execute(tag)
    for name, table, columns, where in INDEXES:
        if postgres:
            with op.get_context().autocommit_block():
                op.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}")
                op.create_index(name, table, columns, postgresql_concurrently=True,
                                postgresql_where=sa.text(where))
        else:
            op.execute(f"DROP INDEX IF EXISTS {name}")
            op.create_index(name, table, columns, sqlite_where=sa.text(where))


def downgrade() -> None:
    for name, table, _columns, _where in INDEXES:
        op.drop_index(name, table_name=table)
    for table, column in COLUMNS:
        with op.batch_alter_table(table) as batch:
            batch.drop_column(column.name)
