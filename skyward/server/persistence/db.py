import asyncio
import sqlite3
from decimal import Decimal
from pathlib import Path
from typing import Any

import aiosqlite
from piccolo.engine.sqlite import SQLiteEngine, SQLiteTransaction, TransactionType, dict_factory
from piccolo.table import Table

from skyward.server.persistence.tables import TABLES
from skyward.shared.schemas import TaskOrder


def _integer(value: bytes) -> int:
    """Read an INTEGER cell as an ``int``, without a ``Decimal`` on the way.

    Piccolo registers ``int(Decimal(value))`` for every INTEGER column, so that a
    cell SQLite stored as ``1.0`` still reads as ``1`` — and pays for a ``Decimal``
    on every integer of every row. Registered under the same name after piccolo's
    import, this one parses the common case directly and falls back to the
    ``Decimal`` only for a cell that is not a plain integer.
    """
    try:
        return int(value)
    except ValueError:
        return int(Decimal(value.decode()))


sqlite3.register_converter("INTEGER", _integer)

DEFAULT_PATH = Path.home() / ".skyward" / "skyward.sqlite"

JOURNAL = "PRAGMA journal_mode=WAL"
"""The one pragma that sticks to the file. Everything per-connection is applied
where the connections are actually made — on each pooled connection as it opens."""

BUSY_SECONDS = 30
"""How long any statement waits for a write lock before giving up.

The number is the longest write transaction the store ever holds — an offers
refresh rewriting a provider's catalog — with room to spare; past it, the caller
gets ``database is locked``, and a task submit that waited half a minute already
has a bigger problem than the wait.
"""

POOL_SIZE = 8
"""Connections kept, total. WAL admits one writer at a time, so more connections
buy read concurrency only, and eight of those outrun the loop that feeds them."""

WRITERS = 4
"""Transactions holding a connection at once. They all write, and WAL lets one of
them do it at a time; past a few, a transaction with a connection of its own is a
thread and up to three descriptors spent waiting for that lock. The rest wait for
a slot here instead, holding nothing."""

MENDS = (
    "UPDATE computes SET spec = json_remove(json_set(spec, '$.nodes.initial', "
    "json_extract(spec, '$.nodes.desired')), '$.nodes.desired') "
    "WHERE json_extract(spec, '$.nodes.desired') IS NOT NULL",
    "UPDATE generations SET spec = json_remove(json_set(spec, '$.nodes.initial', "
    "json_extract(spec, '$.nodes.desired')), '$.nodes.desired') "
    "WHERE json_extract(spec, '$.nodes.desired') IS NOT NULL",
    "UPDATE computes SET spec = json_remove(spec, '$.retry') WHERE json_type(spec, '$.retry') = 'object'",
    "UPDATE generations SET spec = json_remove(spec, '$.retry') WHERE json_type(spec, '$.retry') = 'object'",
    "UPDATE computes SET deleted_at = (SELECT MAX(created_at) FROM events "
    "WHERE events.compute_id = computes.id AND events.type = 'compute.deleted') "
    "WHERE status_state = 'deleted' AND deleted_at IS NULL",
    "UPDATE computes SET deletion_cause = CASE WHEN EXISTS (SELECT 1 FROM events "
    "WHERE events.compute_id = computes.id AND events.type = 'compute.abandoned') "
    "THEN 'abandoned' ELSE 'requested' END "
    "WHERE status_state IN ('deleting', 'deleted') AND deletion_cause IS NULL",
    "UPDATE events SET node_id = json_extract(payload, '$.node') "
    "WHERE node_id IS NULL AND json_extract(payload, '$.node') IS NOT NULL",
    "UPDATE events SET task_id = executions.task_id, "
    "payload = json_set(events.payload, '$.task', executions.task_id, '$.execution', events.task_id) "
    "FROM executions WHERE events.type = 'node.console' AND events.task_id = executions.id",
)
"""Rewrites for rows written under an older vocabulary.

``_widen`` adds the columns a release added; this rewrites the JSON already inside
them. A spec written before ``NodeBounds.desired`` became ``initial`` fails to
decode, and the reconciler decodes every compute on every tick — one old row and
the whole plane stalls on it. A task's ``retry`` used to be a JSON object of
counters nothing read; it is a blob digest now, and the old objects are cleared.
A compute that was deleted before its row kept when and why is given both from
the event log, which has said them all along: the moment ``compute.deleted`` was
recorded, and ``abandoned`` where ``compute.abandoned`` was said first. An event
recorded before the log kept the node it came off is given it from its own
payload, which has named it all along. A line recorded while its ``task`` named the
execution is given the task that execution is an attempt at, and keeps the
execution under its own name.

Each is run once per file. Nothing writes an old shape any more, and finding that
out again reads every event ever recorded: seconds to minutes of a daemon that does
not answer yet, growing with the log. ``PRAGMA user_version`` counts the ones a file
has been through, so a statement's place in the list is its name: a new one goes at
the end, and none is taken out, moved or rewritten.
"""

def _microseconds(column: str) -> str:
    """A timestamp column as microseconds since the epoch, exactly.

    SQLite's date functions stop at the millisecond, and a burst of submissions lands
    several tasks in one. Piccolo writes ``str(datetime)`` in UTC, so the fraction is
    the six digits after the seconds — and absent on a whole second.
    """
    return f"(CAST(strftime('%s', {column}) AS INTEGER) * 1000000 + CASE instr({column}, '.') WHEN 0 THEN 0 ELSE CAST(substr({column}, 21, 6) AS INTEGER) END)"


BAND = 10**18

POSITIONS: dict[TaskOrder, str] = {
    "submitted": f"{BAND} - {_microseconds('submitted_at')}",
    "state": (
        f"CASE state WHEN 'running' THEN {BAND} - {_microseconds('submitted_at')} "
        f"WHEN 'queued' THEN {BAND} + {_microseconds('submitted_at')} "
        f"ELSE {3 * BAND} - {_microseconds('finished_at')} END"
    ),
    "finished": f"CASE WHEN finished_at IS NULL THEN {2 * BAND} - {_microseconds('submitted_at')} ELSE {BAND} - {_microseconds('finished_at')} END",
}
"""Where a task sits in each order a listing can ask for, as one integer read ascending.

One number, and not a group followed by a moment, because a page picks up past a
position and a task id, and SQLite seeks an index only on the first expression of
such a range: with the group first, a page deep into the finished tasks would read
every finished task before it. So each group is a band :data:`BAND` microseconds
wide, and a task sits at its band's floor plus its moment when the group reads oldest
first, or at the band's ceiling minus it when the group reads newest first — no
moment before the year 30000 reaches the next band. By state, running (newest
submitted first) is the first band, queued (oldest submitted first, the order it is
served in) the second, and finished (latest to finish first) the third; by finish,
the finished and then the unfinished, newest submitted first.

Each is indexed, and the index must spell the expression the query does.
"""

INDEXES = (
    "CREATE UNIQUE INDEX IF NOT EXISTS computes_name_live ON computes (name) WHERE status_state != 'deleted'",
    "CREATE INDEX IF NOT EXISTS tasks_compute_submitted ON tasks (compute_id, submitted_at)",
    *(f"CREATE INDEX IF NOT EXISTS tasks_compute_by_{order} ON tasks (compute_id, ({position}), id)" for order, position in POSITIONS.items()),
    "CREATE INDEX IF NOT EXISTS tasks_compute_state ON tasks (compute_id, state)",
    "CREATE UNIQUE INDEX IF NOT EXISTS metric_samples_reading ON metric_samples (compute_id, node_id, name, at)",
    "CREATE INDEX IF NOT EXISTS metric_samples_at ON metric_samples (at)",
    "CREATE UNIQUE INDEX IF NOT EXISTS metric_chunks_window ON metric_chunks (compute_id, node_id, since)",
    "CREATE INDEX IF NOT EXISTS metric_chunks_last_id ON metric_chunks (last_id)",
    "CREATE UNIQUE INDEX IF NOT EXISTS events_emitted ON events (json_extract(payload, '$.id')) WHERE type = 'node.emitted'",
)
"""What the models cannot say.

A compute's name is unique among the computes that are not deleted, so a name
outlives no compute: the next one may take it. Piccolo has no partial index, and
``unique=True`` on the column would hold the name for every row the table ever
held, so the index is written here in SQL.

A compute's queue is read oldest first, and piccolo indexes one column at a time.
On ``compute_id`` alone that reads every task the compute ever ran and sorts them;
on the pair it is read off the index. A listing of a compute's tasks is read off
the index of its order's :data:`POSITIONS` the same way.

The queue queries filter a compute's tasks by state — the pending, the waiting —
and on ``compute_id`` alone each of them reads the compute's whole history to
find the handful still in flight; on ``(compute_id, state)`` it reads only those.

A metric sample is unique by the node that took it, its name and its moment, which
is what lets a node's log be read again without recording anything twice; every
read is one compute's, and the same index serves it. Compaction asks for the rows
older than a boundary, a range on ``at`` rather than a walk through the table. A
chunk is unique by its window, so a window sealed again folds into the same row,
and a cursor is checked against the chunks compacted after it through
``last_id`` — a range of a few rows, not every chunk the compute ever had.

An emitted event is unique by the id the node gave it, for the same reason a
sample is: it is the one event a node's log read again must not repeat. Only those
rows carry one, so the index covers only them.
"""


def _statement(connection: sqlite3.Connection, query: str, args: list[Any]) -> list[Any]:
    cursor = connection.execute(query, args)
    try:
        rows = cursor.fetchall()
    finally:
        cursor.close()
    connection.commit()
    return rows


class PooledSQLiteEngine(SQLiteEngine):
    """Piccolo's SQLite engine, reusing a fixed pool instead of a connection per query.

    The stock engine opens and closes an aiosqlite connection — a thread and up
    to three file descriptors — for every statement. Under a joblib-shaped load
    that walks straight through macOS's default limit of 256 descriptors, and
    SQLite reports the wall as ``unable to open database file``.

    A pooled statement is one hop onto its connection's thread: execute, fetch,
    close and commit run there together, where piccolo's engine awaits each.

    Transactions still check a dedicated connection out of :meth:`get_connection`
    and close it, because a transaction's connection carries state the pool must
    never see; it is opened with the pool's pragmas, and the statements inside
    run without piccolo's ``PRAGMA foreign_keys`` in front of each. They are
    bounded all the same, by ``WRITERS``: a burst of uploads is a burst of
    transactions, and unbounded it was the same walk through the limit.

    A connection that opened and then failed its pragmas is stopped on the spot.
    Out of descriptors, that is the usual way to fail — the database file opens
    and its WAL does not — and a connection left behind keeps its thread and its
    descriptor for good, so a burst that ran out once never got them back.
    """

    def __init__(self, path: str, **connection_kwargs: Any) -> None:
        super().__init__(path=path, **connection_kwargs)
        self._pool: asyncio.Queue[aiosqlite.Connection | None] = asyncio.Queue()
        for _ in range(POOL_SIZE):
            self._pool.put_nowait(None)
        self.writers = asyncio.Semaphore(WRITERS)

    def transaction(
        self,
        transaction_type: TransactionType = TransactionType.deferred,
        allow_nested: bool = True,
    ) -> SQLiteTransaction:
        return _Transaction(self, transaction_type, allow_nested)

    def dispose(self) -> None:
        """Stop every idle connection, without a loop.

        Called when a new engine takes over the tables — synchronous because the
        loop the pool lived on may already be gone.
        """
        while True:
            try:
                connection = self._pool.get_nowait()
            except asyncio.QueueEmpty:
                return
            if connection is not None:
                connection.stop()

    async def _acquire(self) -> aiosqlite.Connection:
        if (connection := await self._pool.get()) is not None:
            return connection

        try:
            return await self._open()
        except BaseException:
            self._pool.put_nowait(None)  # the slot is the pool's; an open that failed does not keep it
            raise

    async def _open(self) -> aiosqlite.Connection:
        fresh = aiosqlite.connect(**self.connection_kwargs)
        fresh._thread.daemon = True  # a pooled connection lives until exit, and must not hold it up
        await fresh
        try:
            fresh.row_factory = dict_factory  # pyright: ignore[reportAttributeAccessIssue]
            await fresh.execute("PRAGMA foreign_keys = 1")
            await fresh.execute("PRAGMA synchronous = NORMAL")
        except BaseException:
            fresh.stop()
            raise
        return fresh

    async def _run_in_new_connection(
        self,
        query: str,
        args: list[Any] | None = None,
        query_type: str = "generic",
        table: type[Table] | None = None,
    ) -> Any:
        connection = await self._acquire()
        try:
            result = await connection._execute(_statement, connection._conn, query, args or [])
        except sqlite3.Error:
            self._pool.put_nowait(connection)  # the statement failed; the connection did not
            raise
        except BaseException:
            connection.stop()  # cancelled or broken mid-flight — not a connection to hand out again
            self._pool.put_nowait(None)
            raise
        self._pool.put_nowait(connection)
        return result

    async def get_connection(self) -> aiosqlite.Connection:
        """A transaction's connection, set up like a pooled one."""
        return await self._open()

    async def _run_in_existing_connection(
        self,
        connection: aiosqlite.Connection,
        query: str,
        args: list[Any] | None = None,
        query_type: str = "generic",
        table: type[Table] | None = None,
    ) -> Any:
        """Run one statement inside the open transaction.

        The ``PRAGMA foreign_keys`` and the row factory were set when the connection
        opened, so nothing is sent ahead of the statement.
        """
        async with connection.execute(query, args or []) as cursor:
            return await cursor.fetchall()


class _Transaction(SQLiteTransaction):
    """Piccolo's transaction, holding one of the engine's writer slots for as long as its connection.

    Piccolo's own gives nothing back when it fails at either end: a ``BEGIN`` that
    raises leaves the connection open, and a ``COMMIT`` that raises leaves it open
    and the transaction still current for its caller. Here both ends release the
    connection and the slot whatever happened.
    """

    def __init__(self, engine: PooledSQLiteEngine, transaction_type: TransactionType, allow_nested: bool) -> None:
        super().__init__(engine, transaction_type, allow_nested)
        self._writers = engine.writers

    async def __aenter__(self) -> SQLiteTransaction:
        if self._parent is not None:
            return self._parent

        await self._writers.acquire()
        try:
            self.connection = await self.get_connection()
        except BaseException:
            self._writers.release()
            raise
        try:
            await self.begin()
        except BaseException:
            await self._close()
            raise
        self.context = self.engine.current_transaction.set(self)
        return self

    async def __aexit__(self, exception_type: type[BaseException] | None, exception: BaseException | None, traceback: object) -> bool:
        if self._parent is not None:
            return exception is None

        try:
            if exception is not None:
                if not self._rolled_back:
                    await self.rollback()
            elif not self._committed and not self._rolled_back:
                await self.commit()
        finally:
            self.engine.current_transaction.reset(self.context)
            await self._close()
        return exception is None

    async def _close(self) -> None:
        try:
            await self.connection.close()
        finally:
            self._writers.release()


_current: PooledSQLiteEngine | None = None
"""The engine the tables are bound to, so the next ``connect`` can retire its pool."""


def transaction() -> SQLiteTransaction:
    """One write, whole: every statement inside commits together or not at all.

    ``IMMEDIATE`` takes the write lock on entry rather than on the first write, so
    a transaction that reads before it writes cannot find the world moved under it
    between the two. Nested inside another, it joins it, which is what lets a store
    method that is transactional on its own be called from one that already is.
    """
    if _current is None:
        raise RuntimeError("the store is not open; call connect() first")
    return _current.transaction(transaction_type=TransactionType.immediate)


async def connect(path: Path | None = None) -> None:
    """Open the store and make it usable by more than one process.

    WAL is what lets a `sky.Compute` in one script and the daemon in another
    write to the same database without an exclusive lock file. It is a journal
    mode, not a change feed — nothing reads the WAL itself.
    """
    target = path or DEFAULT_PATH
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    global _current
    if _current is not None:
        _current.dispose()

    engine = _current = PooledSQLiteEngine(path=str(target), timeout=BUSY_SECONDS)
    for table in TABLES:
        table._meta.db = engine

    await TABLES[0].raw(JOURNAL).run()

    await _retire_blobs()

    for table in TABLES:
        await table.create_table(if_not_exists=True).run()
        await _widen(table)
        await _relax(table)

    for statement in INDEXES:
        await TABLES[0].raw(statement).run()

    await _mend()


async def _widen(table: type[Table]) -> None:
    """Add the columns the model has and the file does not.

    ``if_not_exists`` is the right thing on every start after the first and no help
    at all when a release adds a column: the file keeps the shape it was created
    with, and the first read of the new model fails on a column that is not there.
    Adding the missing ones is the whole of what a migration would do here, because
    a column added to a table that already has rows can only ever be nullable — a
    row written before the column exists has nothing to say about it.

    The table's indexes are rebuilt whenever a column was added. SQLite indexes a
    column added to a table that already has rows *without* those rows: the entries
    are missing, ``PRAGMA integrity_check`` says so row by row, and because every
    query on that column goes through the index — the backfill that gives the column
    its values included — they all answer as though the table were empty.
    """
    present = {column["name"] for column in await table.raw(f"PRAGMA table_info({table._meta.tablename})").run()}
    added = [column for column in table._meta.columns if column._meta.db_column_name not in present]

    for column in added:
        await table.raw(f"ALTER TABLE {table._meta.tablename} ADD COLUMN {column.ddl}").run()

    if added:
        await table.raw(f"REINDEX {table._meta.tablename}").run()


async def _relax(table: type[Table]) -> None:
    """Rebuild a table whose file still says ``UNIQUE`` where the model no longer does.

    A uniqueness declared on the column is part of the table's definition, and
    SQLite has no ``ALTER`` that takes it back: the table is renamed aside,
    created again from the model, its rows copied over and the old one dropped —
    in one transaction, so a daemon killed halfway leaves the file as it found it.
    Only a table the model has no unique column in is rebuilt; the rest keep theirs.
    """
    name = table._meta.tablename
    indexes = await table.raw(f"PRAGMA index_list({name})").run()
    if any(column._meta.unique for column in table._meta.columns) or not any(index["origin"] == "u" for index in indexes):
        return

    columns = ", ".join(column._meta.db_column_name for column in table._meta.columns)
    async with table._meta.db.transaction():
        await table.raw(f"ALTER TABLE {name} RENAME TO {name}_old").run()
        for index in indexes:
            if index["origin"] == "c":
                await table.raw(f"DROP INDEX {index['name']}").run()
        await table.create_table().run()
        await table.raw(f"INSERT INTO {name} ({columns}) SELECT {columns} FROM {name}_old").run()
        await table.raw(f"DROP TABLE {name}_old").run()


async def _mend() -> None:
    """Rewrite the rows of a file from before the last of :data:`MENDS`, each statement once.

    Every one is counted as it lands rather than all of them at the end, so a daemon
    stopped halfway through a long file goes on from there. A file a newer skyward
    has been through counts more than there are here, and is left at that.
    """
    (counted,) = await TABLES[0].raw("PRAGMA user_version").run()
    for number, statement in enumerate(MENDS[counted["user_version"] :], counted["user_version"] + 1):
        await TABLES[0].raw(statement).run()
        await TABLES[0].raw(f"PRAGMA user_version = {number}").run()


async def _retire_blobs() -> None:
    """Set aside the whole blobs of a file from before chunking.

    Such a file keeps them in ``blobs_legacy``, which the store drains in the
    background (``BlobStore.rechunk``), so opening the database stays instant.
    """
    columns = await TABLES[0].raw("PRAGMA table_info(blobs)").run()
    if any(column["name"] == "data" for column in columns):
        await TABLES[0].raw("ALTER TABLE blobs RENAME TO blobs_legacy").run()
