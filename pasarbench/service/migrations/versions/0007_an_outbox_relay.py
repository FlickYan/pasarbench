"""Tickets delivered to a helpdesk (v93).

Where a tenant's tickets are delivered (helpdesks: its URL, the id and salt
its signing key is derived from with PASAR_RELAY_SECRET -- the key is not
kept --, and its failures in a row and until when it is not sent to); and
each ticket's delivery (outbox.due_at: when it may be sent
next, NEVER_SENT until it is first tried; failed_at: when it was given up
on; last_error: why its last attempt failed) -- relay.py.

Three columns: two nullable, one NOT NULL with a constant default -- on
PostgreSQL 11 and later each a change to the catalog alone, no table
rewritten; on SQLite too. Every ticket kept before it is due at once, to a
helpdesk once one is set for its tenant (one already delivered is not sent:
its delivered_at says so).

Two indexes, built CONCURRENTLY on PostgreSQL, outside the migration's
transaction, as 0005 and 0006 built theirs: a tenant's tickets waiting, by
when they are due (partial: rows only while they wait), and those given up
on (partial). A build that fails leaves an index marked invalid; the
migration run again drops it and builds it anew.

A process of v92's on a database migrated to 0007 writes tickets as it did
(each due at once) and relays none: one of v93's delivers them, from any
process. Its erasure of a customer rewrites her tickets as v91's did, and
writes no `customer.erased` ticket for her helpdesk: in a rolling upgrade,
erase customers once every process is v93's. One of v93's on a database not yet migrated fails the requests
that write a ticket: migrate first.

Down: the indexes, the table and the columns go -- and with them where each
tenant's tickets went, and which were given up on (they are left
undelivered, for a poller).

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-09
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0007'
down_revision: str | Sequence[str] | None = '0006'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

NEVER_SENT = "1970-01-01 00:00:00"          # schema.NEVER_SENT


def new_columns(postgres: bool) -> tuple:
    # On PostgreSQL in UTC by its own words: the migration's session is in
    # the server's zone, where make_engine's is UTC.
    never = f"'{NEVER_SENT}+00'" if postgres else f"'{NEVER_SENT}'"
    return (('outbox', sa.Column('due_at', sa.DateTime(timezone=True), nullable=False,
                                 server_default=sa.text(never))),
            ('outbox', sa.Column('failed_at', sa.DateTime(timezone=True), nullable=True)),
            ('outbox', sa.Column('last_error', sa.String(length=200), nullable=True)))


INDEXES = (('ix_outbox_due', 'outbox', ['tenant_id', 'due_at', 'event_id'],
            'delivered_at IS NULL AND failed_at IS NULL'),
           ('ix_outbox_failed', 'outbox', ['tenant_id', 'event_id'],
            'delivered_at IS NULL AND failed_at IS NOT NULL'))


def upgrade() -> None:
    inspector = sa.inspect(op.get_bind())
    for table, column in new_columns(op.get_bind().dialect.name == "postgresql"):
        if column.name not in {c['name'] for c in inspector.get_columns(table)}:
            op.add_column(table, column)
    if 'helpdesks' not in inspector.get_table_names():
        op.create_table(
            'helpdesks',
            sa.Column('tenant_id', sa.String(length=64), nullable=False),
            sa.Column('url', sa.String(length=2000), nullable=False),
            sa.Column('key_id', sa.String(length=32), nullable=False),
            sa.Column('salt', sa.String(length=64), nullable=False),
            sa.Column('created_at', sa.DateTime(timezone=True), nullable=False,
                      server_default=sa.func.now()),
            sa.Column('failures', sa.Integer(), nullable=False, server_default='0'),
            sa.Column('paused_until', sa.DateTime(timezone=True), nullable=True),
            sa.ForeignKeyConstraint(['tenant_id'], ['tenants.tenant_id'], ondelete='CASCADE',
                                    name='fk_helpdesks_tenant_id_tenants'),
            sa.PrimaryKeyConstraint('tenant_id', name='pk_helpdesks'))
    postgres = op.get_bind().dialect.name == "postgresql"
    for name, table, columns, where in INDEXES:
        kw = {"postgresql_where": sa.text(where), "sqlite_where": sa.text(where)}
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
    op.drop_table('helpdesks')
    with op.batch_alter_table('outbox') as batch:
        for _table, column in reversed(new_columns(False)):
            batch.drop_column(column.name)
