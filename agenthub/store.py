"""SQLite review-queue persistence and HMAC-SHA256 webhook signing."""

from contextlib import contextmanager
import hashlib
import hmac
import json
import sqlite3
from typing import Any, Dict, Iterator, List, Optional

from agenthub.schemas import AgentResponse

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agent_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    query           TEXT    NOT NULL,
    answer          TEXT    NOT NULL,
    proposed_action TEXT    NOT NULL,
    confidence      REAL    NOT NULL,
    needs_review    INTEGER NOT NULL,
    review_status   TEXT    NOT NULL CHECK (review_status IN ('AUTO_APPROVED', 'PENDING', 'APPROVED', 'REJECTED')),
    reviewer_note   TEXT    NOT NULL DEFAULT '',
    payload_json    TEXT    NOT NULL,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    reviewed_at     TEXT
);

CREATE TABLE IF NOT EXISTS webhook_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     INTEGER NOT NULL,
    event_type TEXT    NOT NULL,
    signature  TEXT    NOT NULL,
    body_json  TEXT    NOT NULL,
    created_at TEXT    NOT NULL DEFAULT (datetime('now')),
    FOREIGN KEY (run_id) REFERENCES agent_runs(id) ON DELETE CASCADE
);
"""


def sign_webhook_payload(secret: str, raw_body: bytes) -> str:
    """Compute HMAC-SHA256 signature for outbound webhook verification."""
    return hmac.new(secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()


class ReviewStore:
    def __init__(self, db_path: str = "agenthub.db", webhook_secret: str = "dev-webhook-secret") -> None:
        self.db_path = db_path
        self.webhook_secret = webhook_secret
        self._mem_conn: sqlite3.Connection | None = None
        if db_path == ":memory:":
            self._mem_conn = self._open()
        self.initialize()

    def _open(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        if self._mem_conn is not None:
            try:
                yield self._mem_conn
                self._mem_conn.commit()
            except Exception:
                self._mem_conn.rollback()
                raise
            return
        conn = self._open()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def record_run(self, response: AgentResponse) -> Dict[str, Any]:
        status = "PENDING" if response.needs_review else "AUTO_APPROVED"
        payload_json = json.dumps(response.to_dict())
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO agent_runs
                    (query, answer, proposed_action, confidence, needs_review, review_status, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    response.query,
                    response.answer,
                    response.proposed_action,
                    response.confidence,
                    1 if response.needs_review else 0,
                    status,
                    payload_json,
                ),
            )
            run_id = int(cur.lastrowid)
        record = self.get_run(run_id)
        assert record is not None
        return record

    def get_run(self, run_id: int) -> Optional[Dict[str, Any]]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM agent_runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def list_runs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM agent_runs WHERE review_status = ? ORDER BY id DESC",
                    (status.upper(),),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM agent_runs ORDER BY id DESC").fetchall()
        return [self._row_to_dict(r) for r in rows]

    def decide(self, run_id: int, decision: str, note: str = "") -> Dict[str, Any]:
        decision_upper = decision.upper()
        if decision_upper not in {"APPROVED", "REJECTED"}:
            raise ValueError("Decision must be 'APPROVED' or 'REJECTED'.")
        with self.connect() as conn:
            cur = conn.execute(
                """
                UPDATE agent_runs
                SET review_status = ?, reviewer_note = ?, reviewed_at = datetime('now')
                WHERE id = ? AND review_status = 'PENDING'
                """,
                (decision_upper, note.strip(), run_id),
            )
            if cur.rowcount == 0:
                raise LookupError(f"Pending run #{run_id} not found.")

            event_type = f"agent.action.{decision_upper.lower()}"
            body = json.dumps(
                {"run_id": run_id, "event": event_type, "decision": decision_upper, "note": note.strip()},
                sort_keys=True,
            )
            sig = sign_webhook_payload(self.webhook_secret, body.encode("utf-8"))
            conn.execute(
                "INSERT INTO webhook_events (run_id, event_type, signature, body_json) VALUES (?, ?, ?, ?)",
                (run_id, event_type, sig, body),
            )

        updated = self.get_run(run_id)
        assert updated is not None
        updated["webhook_signature"] = sig
        return updated

    def list_webhooks(self) -> List[Dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM webhook_events ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        item["needs_review"] = bool(item["needs_review"])
        item["payload"] = json.loads(item.pop("payload_json"))
        return item

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None
