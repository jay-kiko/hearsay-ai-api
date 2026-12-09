"""Multi-use access codes gate the demo without needing accounts.

There's still no login and no user table — a code is just a redemption
ticket, now good for `uses_total` redemptions instead of exactly one. Codes
are minted ahead of time (via /admin/codes or the mint_codes script), handed
out, and redeemed each time someone actually launches a job (POST
/api/analysis). Backed by SQLite: one table doesn't need a real RDBMS
service, but it does need real transactions — redeem() is a single
conditional UPDATE decrementing uses_remaining, atomic without any locking of
our own, and correct even across multiple worker processes on the same file
(unlike a hand-rolled read-modify-write over a JSON file, which only
serializes within one process). revoke() is a soft delete: a revoked code's
row and redemption history stay put for the audit trail, it's just never
valid again.
"""
from __future__ import annotations

import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import aiosqlite

from app.models import CamelModel, ReportSummary

_ALPHABET = "23456789ABCDEFGHJKMNPQRSTUVWXYZ"  # no 0/O/1/I/L — easy to read out loud
CodeStatus = Literal["unknown", "revoked", "exhausted", "valid"]
CallStatus = Literal["unknown", "revoked", "exhausted", "rate_limited", "ok"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS access_codes (
    code TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    uses_total INTEGER NOT NULL,
    uses_remaining INTEGER NOT NULL,
    prompt_calls INTEGER NOT NULL DEFAULT 0,
    revoked INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS code_redemptions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    code TEXT NOT NULL REFERENCES access_codes(code),
    job_id TEXT NOT NULL,
    redeemed_at TEXT NOT NULL,
    -- NULL while the job runs, then 'complete' or 'refunded' ('legacy' for
    -- rows from before this column existed).
    outcome TEXT
);

-- Finished runs, saved under the code that paid for them (app.reports).
-- body is the compressed StoredReport; the other columns list it cheaply.
CREATE TABLE IF NOT EXISTS reports (
    job_id TEXT PRIMARY KEY,
    code TEXT NOT NULL REFERENCES access_codes(code),
    created_at TEXT NOT NULL,
    brand TEXT NOT NULL,
    industry TEXT NOT NULL,
    market TEXT,
    personas INTEGER NOT NULL,
    visibility_score INTEGER NOT NULL,
    body BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS reports_by_code ON reports(code, created_at);
"""


# PRAGMA user_version once code_redemptions.outcome exists and older rows
# have been marked legacy.
_OUTCOMES_SCHEMA_VERSION = 1


def _generate_code() -> str:
    chars = "".join(secrets.choice(_ALPHABET) for _ in range(8))
    return f"{chars[:4]}-{chars[4:]}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _before(timestamp: str, cutoff: float) -> bool:
    try:
        return datetime.fromisoformat(timestamp).timestamp() < cutoff
    except ValueError:
        return False  # unreadable: never refund on a guess


class CodeRecord(CamelModel):
    code: str
    created_at: str
    uses_total: int
    uses_remaining: int
    prompt_calls: int
    revoked: bool


class CodeStore:
    def __init__(self, path: str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self._conn = await aiosqlite.connect(self._path)
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.executescript(_SCHEMA)
        try:
            # Migration for databases created before revocation existed —
            # CREATE TABLE IF NOT EXISTS above is a no-op on an existing table.
            await self._conn.execute("ALTER TABLE access_codes ADD COLUMN revoked INTEGER NOT NULL DEFAULT 0")
        except aiosqlite.OperationalError:
            pass  # column already present
        await self._conn.commit()
        await self._migrate_outcomes()

    async def _migrate_outcomes(self) -> None:
        """Adds code_redemptions.outcome and marks every older row 'legacy',
        so refund_stale() never reads past redemptions as lost jobs and hands
        every use back.

        One transaction, recorded in PRAGMA user_version: done as two
        autocommitted steps, a crash between them left old rows NULL, and the
        next boot skipped the marking because the column already existed."""
        async with self._db.execute("PRAGMA user_version") as cursor:
            (version,) = await cursor.fetchone()
        if version >= _OUTCOMES_SCHEMA_VERSION:
            return
        async with self._db.execute("PRAGMA table_info(code_redemptions)") as cursor:
            columns = {row[1] for row in await cursor.fetchall()}
        await self._db.execute("BEGIN")
        try:
            if "outcome" not in columns:
                await self._db.execute("ALTER TABLE code_redemptions ADD COLUMN outcome TEXT")
            await self._db.execute("UPDATE code_redemptions SET outcome = 'legacy' WHERE outcome IS NULL")
            await self._db.execute(f"PRAGMA user_version = {_OUTCOMES_SCHEMA_VERSION}")
            await self._db.commit()
        except BaseException:
            await self._db.rollback()
            raise

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def _db(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("CodeStore.connect() must be called before use")
        return self._conn

    async def mint(self, count: int, uses: int = 1) -> list[str]:
        new_codes: list[str] = []
        for _ in range(count):
            while True:
                code = _generate_code()
                try:
                    await self._db.execute(
                        "INSERT INTO access_codes (code, created_at, uses_total, uses_remaining) "
                        "VALUES (?, ?, ?, ?)",
                        (code, _now(), uses, uses),
                    )
                except aiosqlite.IntegrityError:
                    continue  # collision on the code itself — draw another
                new_codes.append(code)
                break
        await self._db.commit()
        return new_codes

    async def status(self, code: str) -> CodeStatus:
        async with self._db.execute(
            "SELECT uses_remaining, revoked FROM access_codes WHERE code = ?", (code,)
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return "unknown"
        uses_remaining, revoked = row
        if revoked:
            return "revoked"
        return "valid" if uses_remaining > 0 else "exhausted"

    async def redeem(self, code: str, job_id: str) -> bool:
        """Atomically spends one use. Returns False if unknown, revoked, or exhausted.

        Also resets prompt_calls, the shared pre-spend throttle (see
        register_prompt_call), so each use of a multi-use code gets its own
        allowance instead of the first use's iteration starving the rest.
        Lifetime exposure still scales with uses_total, set at mint time.
        """
        # aiosqlite serializes every call through one connection/one implicit
        # transaction shared across all concurrent coroutines. A 0-row UPDATE
        # hasn't changed anything, so there's nothing of *this* call's to
        # undo — rollback() would be wrong here: it discards the whole shared
        # transaction, including a concurrent sibling's not-yet-committed
        # decrement. commit() is the safe no-op: it only ever persists.
        cursor = await self._db.execute(
            "UPDATE access_codes SET uses_remaining = uses_remaining - 1, prompt_calls = 0 "
            "WHERE code = ? AND uses_remaining > 0 AND revoked = 0",
            (code,),
        )
        if cursor.rowcount == 0:
            await self._db.commit()
            return False
        await self._db.execute(
            "INSERT INTO code_redemptions (code, job_id, redeemed_at) VALUES (?, ?, ?)",
            (code, job_id, _now()),
        )
        await self._db.commit()
        return True

    async def finish(self, job_id: str) -> None:
        """Marks a redeemed job as delivered, so it is never refunded."""
        await self._db.execute(
            "UPDATE code_redemptions SET outcome = 'complete' WHERE job_id = ? AND outcome IS NULL", (job_id,)
        )
        await self._db.commit()

    async def refund(self, job_id: str) -> bool:
        """Gives back the use a job spent when it delivered no result. Once per
        job: a redemption already finished or refunded is left alone."""
        cursor = await self._db.execute(
            "UPDATE code_redemptions SET outcome = 'refunded' WHERE job_id = ? AND outcome IS NULL", (job_id,)
        )
        if cursor.rowcount:
            await self._db.execute(
                "UPDATE access_codes SET uses_remaining = uses_remaining + 1 "
                "WHERE code = (SELECT code FROM code_redemptions WHERE job_id = ?)",
                (job_id,),
            )
        await self._db.commit()
        return bool(cursor.rowcount)

    async def refund_stale(self, older_than_seconds: float, running: set[str] = frozenset()) -> int:
        """Refunds redemptions still unfinished well past the longest a job can
        run: their job was lost (restart, crash) and will never finish.

        Age, not "everything unfinished at startup": during a rolling deploy
        the new process starts while the old one is still running jobs, and
        refunding those handed the use back to clients who then got their
        result too. `running` excludes this process's own live jobs."""
        cutoff = datetime.now(timezone.utc).timestamp() - older_than_seconds
        async with self._db.execute(
            "SELECT job_id, redeemed_at FROM code_redemptions WHERE outcome IS NULL"
        ) as cursor:
            rows = await cursor.fetchall()
        stale = [job_id for job_id, redeemed_at in rows if job_id not in running and _before(redeemed_at, cutoff)]
        return sum([await self.refund(job_id) for job_id in stale])

    async def save_report(self, summary: ReportSummary, body: bytes) -> bool:
        """Saves a finished run under the code its redemption spent. False when
        the job has no redemption (nothing to file it under)."""
        cursor = await self._db.execute(
            "INSERT OR REPLACE INTO reports (job_id, code, created_at, brand, industry, market, personas, "
            "visibility_score, body) SELECT ?, code, ?, ?, ?, ?, ?, ?, ? FROM code_redemptions WHERE job_id = ? "
            "ORDER BY id DESC LIMIT 1",
            (summary.job_id, summary.created_at, summary.brand, summary.industry, summary.market, summary.personas,
             summary.visibility_score, body, summary.job_id),
        )
        await self._db.commit()
        return bool(cursor.rowcount)

    async def list_reports(self, code: str) -> list[ReportSummary]:
        async with self._db.execute(
            "SELECT job_id, created_at, brand, industry, market, personas, visibility_score FROM reports "
            "WHERE code = ? ORDER BY created_at DESC",
            (code,),
        ) as cursor:
            rows = await cursor.fetchall()
        return [ReportSummary(job_id=r[0], created_at=r[1], brand=r[2], industry=r[3], market=r[4], personas=r[5],
                              visibility_score=r[6]) for r in rows]

    async def report_body(self, job_id: str, code: str) -> bytes | None:
        """A report's body, only for the code that paid for it."""
        async with self._db.execute(
            "SELECT body FROM reports WHERE job_id = ? AND code = ?", (job_id, code)
        ) as cursor:
            row = await cursor.fetchone()
        return row[0] if row else None

    async def delete_reports_before(self, cutoff: str) -> int:
        """Deletes reports created before an ISO-8601 UTC time (same format as
        created_at, so they compare as strings)."""
        cursor = await self._db.execute("DELETE FROM reports WHERE created_at < ?", (cutoff,))
        await self._db.commit()
        return cursor.rowcount

    async def register_prompt_call(self, code: str, max_calls: int) -> CallStatus:
        """Soft throttle on the unconsumed /api/prompts and /api/detect paths: capped, not spent."""
        async with self._db.execute(
            "SELECT uses_remaining, prompt_calls, revoked FROM access_codes WHERE code = ?", (code,)
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return "unknown"
        uses_remaining, prompt_calls, revoked = row
        if revoked:
            return "revoked"
        if uses_remaining <= 0:
            return "exhausted"
        if prompt_calls >= max_calls:
            return "rate_limited"

        cursor = await self._db.execute(
            "UPDATE access_codes SET prompt_calls = prompt_calls + 1 WHERE code = ? AND prompt_calls < ?",
            (code, max_calls),
        )
        await self._db.commit()
        return "ok" if cursor.rowcount > 0 else "rate_limited"

    async def revoke(self, code: str) -> bool:
        """Idempotent: makes a code immediately unusable without erasing its
        row or redemption history. Returns False only if the code is unknown."""
        async with self._db.execute("SELECT 1 FROM access_codes WHERE code = ?", (code,)) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return False
        await self._db.execute("UPDATE access_codes SET revoked = 1 WHERE code = ?", (code,))
        await self._db.commit()
        return True

    async def list_all(self) -> list[CodeRecord]:
        async with self._db.execute(
            "SELECT code, created_at, uses_total, uses_remaining, prompt_calls, revoked "
            "FROM access_codes ORDER BY created_at"
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            CodeRecord(
                code=r[0], created_at=r[1], uses_total=r[2], uses_remaining=r[3],
                prompt_calls=r[4], revoked=bool(r[5]),
            )
            for r in rows
        ]


_store: CodeStore | None = None


def get_code_store() -> CodeStore:
    global _store
    if _store is None:
        from app.config import get_settings

        _store = CodeStore(get_settings().codes_db_path)
    return _store
