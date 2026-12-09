"""The ledger summed by tenant, UTC day and model (v94).

spend_days holds, for each tenant, day and model, the ledger's calls,
tokens and cost, in SPEND_SHARDS rows; a trigger on usage_ledger adds each
row to them as it is written (schema.SPEND_TRIGGER), whichever process
wrote it. A daily budget's check -- before every turn and every step -- and
the usage report by model or by day read these rows where they summed the
ledger's.

In one transaction: the table, then the trigger, then the ledger already
written summed into it (schema.SPEND_BACKFILL) -- on SQLite the sum before
the trigger, inside SQLite's write lock, since Alembic's connection there
commits DDL that no DML has begun a transaction for. On PostgreSQL the trigger's
making takes the ledger's SHARE ROW EXCLUSIVE lock -- it waits for the
writers of the ledger then running, and holds the next off until the
migration commits --, so no row is summed twice or missed; the turns of
every tenant wait while the ledger is summed (measured in SERVICE.md: v94).
A process of v93's goes on writing the ledger as it did, and the trigger
sums what it writes: v94's and v93's may run side by side.

Down: the trigger, its function and the table go; the ledger is as it was.

Revision ID: 0008
Revises: 0007
Create Date: 2026-12-09
"""

from __future__ import annotations

from typing import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = '0008'
down_revision: str | Sequence[str] | None = '0007'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# As schema.py has them at this revision: a migration does not import what
# a later version may change.
SHARDS = 16
COLUMNS = ("tenant_id, day, model, shard, calls, prompt_tokens, cached_tokens, "
           "completion_tokens, cost_picousd")
SET = {
    # The row there as itself: PostgreSQL's by the insert's alias, SQLite's by
    # the bare names (a trigger's insert there takes no alias).
    prefix: f"calls = {prefix}calls + 1, " + ", ".join(
        f"{c} = {prefix}{c} + EXCLUDED.{c}"
        for c in ("prompt_tokens", "cached_tokens", "completion_tokens", "cost_picousd"))
    for prefix in ("s.", "")}
DAY = {"postgresql": "(created_at AT TIME ZONE 'UTC')::date", "sqlite": "date(created_at)"}
TRIGGER = {
    "postgresql": (
        "CREATE OR REPLACE FUNCTION pasar_spend() RETURNS trigger LANGUAGE plpgsql AS $$ "
        "BEGIN "
        f"INSERT INTO spend_days AS s ({COLUMNS}) VALUES (NEW.tenant_id, "
        "(NEW.created_at AT TIME ZONE 'UTC')::date, NEW.model, "
        f"mod(pg_backend_pid(), {SHARDS})::smallint, 1, NEW.prompt_tokens, "
        "NEW.cached_tokens, NEW.completion_tokens, NEW.cost_picousd) "
        f"ON CONFLICT (tenant_id, day, model, shard) DO UPDATE SET {SET['s.']}; "
        "RETURN NULL; END $$",
        "DROP TRIGGER IF EXISTS pasar_spend ON usage_ledger",
        "CREATE TRIGGER pasar_spend AFTER INSERT ON usage_ledger FOR EACH ROW "
        "EXECUTE FUNCTION pasar_spend()"),
    "sqlite": (
        "DROP TRIGGER IF EXISTS pasar_spend",
        "CREATE TRIGGER pasar_spend AFTER INSERT ON usage_ledger BEGIN "
        f"INSERT INTO spend_days ({COLUMNS}) VALUES (NEW.tenant_id, "
        f"date(NEW.created_at), NEW.model, NEW.entry_id % {SHARDS}, 1, "
        "NEW.prompt_tokens, NEW.cached_tokens, NEW.completion_tokens, NEW.cost_picousd) "
        f"ON CONFLICT (tenant_id, day, model, shard) DO UPDATE SET {SET['']}; END"),
}
DROP = {
    "postgresql": ("DROP TRIGGER IF EXISTS pasar_spend ON usage_ledger",
                   "DROP FUNCTION IF EXISTS pasar_spend()"),
    "sqlite": ("DROP TRIGGER IF EXISTS pasar_spend",),
}


def upgrade() -> None:
    bind = op.get_bind()
    dialect = bind.dialect.name
    if dialect == "postgresql":
        # The lock the trigger's making takes, taken first: from here no
        # row is written to the ledger until the migration commits.
        op.execute("LOCK TABLE usage_ledger IN SHARE ROW EXCLUSIVE MODE")
    if 'spend_days' in sa.inspect(bind).get_table_names():
        # Left by a migration cut off, or by schema.py: summed again from
        # the ledger, whole, in this one transaction.
        op.execute("DELETE FROM spend_days")
    else:
        op.create_table(
            'spend_days',
            sa.Column('tenant_id', sa.String(length=64), nullable=False),
            sa.Column('day', sa.Date(), nullable=False),
            sa.Column('model', sa.String(length=200), nullable=False),
            sa.Column('shard', sa.SmallInteger(), nullable=False),
            sa.Column('calls', sa.BigInteger(), nullable=False),
            sa.Column('prompt_tokens', sa.BigInteger(), nullable=False),
            sa.Column('cached_tokens', sa.BigInteger(), nullable=False),
            sa.Column('completion_tokens', sa.BigInteger(), nullable=False),
            sa.Column('cost_picousd', sa.BigInteger(), nullable=False),
            sa.ForeignKeyConstraint(['tenant_id'], ['tenants.tenant_id'], ondelete='CASCADE',
                                    name='fk_spend_days_tenant_id_tenants'),
            sa.PrimaryKeyConstraint('tenant_id', 'day', 'model', 'shard',
                                    name='pk_spend_days'))
    day = DAY[dialect]
    backfill = (f"INSERT INTO spend_days ({COLUMNS}) SELECT tenant_id, {day}, model, 0, "
                f"count(*), sum(prompt_tokens), sum(cached_tokens), sum(completion_tokens), "
                f"sum(cost_picousd) FROM usage_ledger GROUP BY tenant_id, {day}, model")
    if dialect == "sqlite":
        # Alembic's SQLite connection runs DDL in autocommit until a DML
        # statement has begun a transaction: the trigger made first and the
        # sum after were two transactions, and a row written between them
        # summed twice (v94's review: 6 runs of 68). The sum first, which
        # begins the transaction and holds SQLite's write lock to its
        # commit; the trigger made inside it.
        op.execute(backfill)
    for statement in TRIGGER[dialect]:
        op.execute(statement)
    if dialect != "sqlite":
        op.execute(backfill)
    if dialect == "postgresql":
        op.execute("ANALYZE spend_days")


def downgrade() -> None:
    for statement in DROP[op.get_bind().dialect.name]:
        op.execute(statement)
    op.drop_table('spend_days')
