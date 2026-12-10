"""A policy mode per tenant, and a provider's cache writes priced (v95).

tenants.policy_mode: how the tenant's agent is given the policy --
preload, preload-named or jit (harness/prompts.py), checked --; null: the
deployment's PASAR_POLICY_MODE, as every tenant had it before. A
conversation opening reads it; one already open keeps the prompt it was
opened with.

price_book.cache_write_microusd_per_mtok: what a token written to the
provider's cache costs, where it is charged apart (Anthropic's messages
API: 1.25 times its input); null, every row's here: as input, as before.
usage_ledger.cache_write_tokens: of a call's prompt tokens, those written,
0 where none were or the provider does not say -- every row before this.

Each a column added: nullable, or with a constant default, so that on
PostgreSQL the catalog alone changes, the ledger not rewritten; the
check on policy_mode reads the tenants, which are few.

A process of v94's on a database migrated to 0009 does not read the
columns: it opens every conversation in the deployment's mode, a tenant's
own set or not, and writes its ledger rows with no cache writes (the
default). One of v95's on a database not yet migrated fails its openings
and its model calls, and /readyz says so: migrate first.

Down: the columns go; every tenant's conversations open in the
deployment's mode again, and the ledger forgets which tokens were written
-- its costs, as charged, stay.

Revision ID: 0009
Revises: 0008
Create Date: 2026-12-10
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0009'
down_revision: str | Sequence[str] | None = '0008'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

MODES = ('preload', 'preload-named', 'jit')        # config.POLICY_MODES, as of 0009
CHECK = f"policy_mode IN ({', '.join(repr(m) for m in MODES)})"
ADDED = (('tenants', 'policy_mode'), ('price_book', 'cache_write_microusd_per_mtok'),
         ('usage_ledger', 'cache_write_tokens'))


def _has(table: str, column: str) -> bool:
    return column in {c['name'] for c in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    if not _has('tenants', 'policy_mode'):
        # The check with the column, in one statement both databases take:
        # SQLite adds a column's own constraint without making its table again.
        op.execute(f"ALTER TABLE tenants ADD COLUMN policy_mode VARCHAR(16) "
                   f"CONSTRAINT ck_tenants_policy_mode CHECK ({CHECK})")
    if not _has('price_book', 'cache_write_microusd_per_mtok'):
        op.add_column('price_book', sa.Column('cache_write_microusd_per_mtok', sa.BigInteger(),
                                              nullable=True))
    if not _has('usage_ledger', 'cache_write_tokens'):
        op.add_column('usage_ledger', sa.Column('cache_write_tokens', sa.BigInteger(),
                                                nullable=False, server_default=sa.text('0')))


def downgrade() -> None:
    # Dropped where they are (SQLite 3.35 and later): making usage_ledger
    # again, as a batch would on SQLite, would drop its trigger (0008).
    for table, column in ADDED:
        if _has(table, column):
            op.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
