"""The keys customers' tokens are signed with (v88).

A storefront signs a token for one of its customers, and her own client talks
to the service with it (tokens.py). token_keys holds what each key is derived
from -- its id, its tenant, a salt -- not the key: the key also needs the
deployment's PASAR_TOKEN_SECRET, which is not in the database. A process of
v87's on a database migrated to 0004 does not read the table; one of v88's on
a database not yet migrated refuses every customer token, and serves API keys
as before -- migrate before, or as, v88 rolls out.

It also indexes a customer's conversations by when they were opened, which
her token lists (and the storefront's ?user_id=): without it, her page is a
scan of every conversation of her tenant. On PostgreSQL it is built
CONCURRENTLY, outside the migration's transaction: writes to conversations go
on while it builds. A build that fails leaves the table made and an index
marked invalid; the migration run again drops that and builds it anew.

Down: the index and the table go, and every customer token with them.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-04
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0004'
down_revision: str | Sequence[str] | None = '0003'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # The table is committed before the index is built (CONCURRENTLY, below):
    # a run that failed building it has made the table, and the run again
    # goes on from there.
    if sa.inspect(op.get_bind()).has_table('token_keys'):
        _index()
        return
    op.create_table('token_keys',
    sa.Column('key_id', sa.String(length=32), nullable=False),
    sa.Column('tenant_id', sa.String(length=64), nullable=False),
    sa.Column('salt', sa.String(length=32), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
    sa.ForeignKeyConstraint(['tenant_id'], ['tenants.tenant_id'], name='fk_token_keys_tenant_id_tenants', ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('key_id', name=op.f('pk_token_keys'))
    )
    _index()


def _index() -> None:
    columns = ['tenant_id', 'user_id', 'created_at']
    if op.get_bind().dialect.name == "postgresql":
        with op.get_context().autocommit_block():
            op.execute("DROP INDEX CONCURRENTLY IF EXISTS ix_conversations_tenant_user")
            op.create_index('ix_conversations_tenant_user', 'conversations', columns,
                            postgresql_concurrently=True)
    else:
        op.create_index('ix_conversations_tenant_user', 'conversations', columns)


def downgrade() -> None:
    op.drop_index('ix_conversations_tenant_user', table_name='conversations')
    op.drop_table('token_keys')
