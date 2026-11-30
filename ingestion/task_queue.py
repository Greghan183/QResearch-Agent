"""SQLite queue with durable leases and idempotent task identity."""
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import time
from uuid import uuid4

from .models import json_text
from .parsers.schema import fingerprint

FINAL = {"SUCCEEDED","PERMANENT_FAILED","SKIPPED","NEEDS_REVIEW","CANCELLED"}
SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks(
 task_id TEXT PRIMARY KEY, task_type TEXT NOT NULL, paper_id TEXT, version_id TEXT, page_range TEXT,
 priority INTEGER NOT NULL, status TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
 max_attempts INTEGER NOT NULL, next_retry_at REAL NOT NULL, worker_id TEXT,
 heartbeat_at REAL, lease_expires_at REAL, input_hash TEXT NOT NULL, config_hash TEXT NOT NULL,
 created_at REAL NOT NULL, updated_at REAL NOT NULL, error_type TEXT, error_message TEXT,
 result_json TEXT
);
CREATE TABLE IF NOT EXISTS dependencies(
 task_id TEXT REFERENCES tasks(task_id), after_id TEXT REFERENCES tasks(task_id),
 PRIMARY KEY(task_id,after_id)
);
CREATE INDEX IF NOT EXISTS runnable ON tasks(status,next_retry_at,priority);
CREATE TABLE IF NOT EXISTS budget(name TEXT PRIMARY KEY, used INTEGER NOT NULL DEFAULT 0);
"""


class TaskQueue:
    def __init__(self, path, now=time.time):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=20, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.now = now

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def add(self, task_type, input_hash, config_hash, *, paper_id=None, version_id=None,
            page_range=None, priority=0, max_attempts=2, dependencies=()):
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        task = fingerprint([task_type, paper_id, version_id, page_range, input_hash, config_hash,
                            sorted(set(dependencies))])
        with self.transaction():
            self.db.execute(
                """INSERT OR IGNORE INTO tasks(task_id,task_type,paper_id,version_id,page_range,priority,
                status,max_attempts,next_retry_at,input_hash,config_hash,created_at,updated_at)
                VALUES(?,?,?,?,?,?,'PENDING',?,?,?,?,?,?)""",
                (task,task_type,paper_id,version_id,page_range,priority,max_attempts,self.now(),
                 input_hash,config_hash,self.now(),self.now()),
            )
            for parent in set(dependencies):
                self.db.execute("INSERT OR IGNORE INTO dependencies VALUES(?,?)",(task,parent))
        return task

    def recover(self):
        now = self.now()
        return self.db.execute(
            """UPDATE tasks SET status=CASE WHEN attempts<max_attempts THEN 'RETRYABLE_FAILED'
            ELSE 'PERMANENT_FAILED' END, worker_id=NULL, next_retry_at=?, updated_at=?,
            error_type='LeaseExpired', error_message='Previous worker did not renew its lease',
            heartbeat_at=NULL, lease_expires_at=NULL
            WHERE status='RUNNING' AND lease_expires_at<=?""", (now,now,now)
        ).rowcount

    def claim(self, worker, lease_seconds=1800, *, types=(), task_id=None):
        now = self.now()
        with self.transaction():
            self.recover()
            self.db.execute(
                """UPDATE tasks SET status='PENDING', error_type=NULL, updated_at=?
                WHERE status='SKIPPED' AND error_type='DependencyFailed' AND NOT EXISTS
                (SELECT 1 FROM dependencies d JOIN tasks p ON p.task_id=d.after_id
                 WHERE d.task_id=tasks.task_id AND p.status!='SUCCEEDED')""", (now,)
            )
            self.db.execute(
                """UPDATE tasks SET status='SKIPPED',error_type='DependencyFailed',updated_at=?
                WHERE status IN ('PENDING','RETRYABLE_FAILED') AND EXISTS
                (SELECT 1 FROM dependencies d JOIN tasks p ON p.task_id=d.after_id WHERE
                d.task_id=tasks.task_id AND p.status IN ('PERMANENT_FAILED','NEEDS_REVIEW','CANCELLED','SKIPPED'))""",(now,)
            )
            clause = "" if not types else " AND task_type IN (" + ",".join("?" for _ in types) + ")"
            parameters = (now, *types)
            if task_id is not None:
                clause += " AND task_id=?"
                parameters += (task_id,)
            item = self.db.execute(
                """SELECT * FROM tasks t WHERE status IN ('PENDING','RETRYABLE_FAILED') AND next_retry_at<=?
                AND NOT EXISTS (SELECT 1 FROM dependencies d JOIN tasks p ON p.task_id=d.after_id
                                WHERE d.task_id=t.task_id AND p.status!='SUCCEEDED') """ + clause +
                " ORDER BY priority DESC, created_at, task_id LIMIT 1", parameters
            ).fetchone()
            if item:
                self.db.execute(
                    """UPDATE tasks SET status='RUNNING', attempts=attempts+1,worker_id=?,heartbeat_at=?,
                    lease_expires_at=?,updated_at=? WHERE task_id=?""",
                    (f"{worker}:{uuid4().hex}",now,now+lease_seconds,now,item["task_id"])
                )
                return dict(self.db.execute("SELECT * FROM tasks WHERE task_id=?",(item["task_id"],)).fetchone())
        return None

    def get(self, task_id):
        row = self.db.execute("SELECT * FROM tasks WHERE task_id=?", (task_id,)).fetchone()
        return dict(row) if row else None

    def reopen(self, item):
        """Invalidate the specific success that was inspected and found unusable."""
        return self.db.execute(
            """UPDATE tasks SET status='PENDING', attempts=0, next_retry_at=?, updated_at=?,
            result_json=NULL, error_type='ArtifactInvalid', error_message=NULL
            WHERE task_id=? AND status='SUCCEEDED' AND result_json=? AND updated_at=?""",
            (self.now(), self.now(), item["task_id"], item["result_json"], item["updated_at"]),
        ).rowcount == 1

    def defer(self, item, reason):
        """Release a lease blocked by policy without consuming an execution attempt."""
        now = self.now()
        return self.db.execute(
            """UPDATE tasks SET status='PENDING', attempts=attempts-1, updated_at=?, next_retry_at=?,
            worker_id=NULL, heartbeat_at=NULL, lease_expires_at=NULL, error_type=?, error_message=NULL
            WHERE task_id=? AND worker_id=? AND attempts=? AND status='RUNNING' AND lease_expires_at>?""",
            (now, now, reason, item["task_id"], item["worker_id"], item["attempts"], now),
        ).rowcount == 1

    def heartbeat(self, item, lease_seconds=1800):
        now = self.now()
        return self.db.execute(
            """UPDATE tasks SET heartbeat_at=?,lease_expires_at=?,updated_at=?
            WHERE task_id=? AND worker_id=? AND attempts=? AND status='RUNNING' AND lease_expires_at>?""",
            (now,now+lease_seconds,now,item["task_id"],item["worker_id"],item["attempts"],now)
        ).rowcount == 1

    def adopt_verified_download(self, item, result):
        """Reconcile an already verified PDF after a failed or expired download lease."""
        if not result.get("verified_artifact"):
            raise ValueError("Cache reconciliation needs a verified artifact")
        now = self.now()
        return self.db.execute(
            """UPDATE tasks SET status='SUCCEEDED',result_json=?,updated_at=?,next_retry_at=?,
            error_type=NULL,error_message=NULL,worker_id=NULL,heartbeat_at=NULL,lease_expires_at=NULL
            WHERE task_id=? AND task_type='DOWNLOAD_PDF' AND status=? AND updated_at=? AND attempts=?
            AND (status IN ('RETRYABLE_FAILED','PERMANENT_FAILED')
                 OR (status='RUNNING' AND lease_expires_at<=?))""",
            (json_text(result),now,now,item["task_id"],item["status"],item["updated_at"],item["attempts"],now),
        ).rowcount == 1

    def finish(self, item, status, *, result=None, error_type=None, error_message=None):
        if status not in FINAL | {"RETRYABLE_FAILED"}:
            raise ValueError("Invalid task outcome")
        if status == "SUCCEEDED" and not (isinstance(result,dict) and result.get("verified_artifact")):
            raise ValueError("Successful tasks need verified artifacts")
        if status == "RETRYABLE_FAILED" and item["attempts"] >= item["max_attempts"]:
            status = "PERMANENT_FAILED"
        now = self.now()
        changed = self.db.execute(
            """UPDATE tasks SET status=?,updated_at=?,next_retry_at=?,error_type=?,error_message=?,result_json=?,
            worker_id=NULL,heartbeat_at=NULL,lease_expires_at=NULL
            WHERE task_id=? AND status='RUNNING' AND worker_id=? AND attempts=? AND lease_expires_at>?""",
            (status,now,now+min(300,2**min(item["attempts"],8)),error_type,error_message,
             json_text(result) if result is not None else None,item["task_id"],item["worker_id"],item["attempts"],now)
        )
        if changed.rowcount != 1:
            raise RuntimeError("Task lease was revoked or expired")
        return status

    def cancel(self, task):
        return self.db.execute(
            """UPDATE tasks SET status='CANCELLED',updated_at=?,worker_id=NULL,heartbeat_at=NULL,
            lease_expires_at=NULL WHERE task_id=? AND status IN ('PENDING','RETRYABLE_FAILED')""",(self.now(),task)
        ).rowcount == 1

    def counts(self):
        return {row[0]:row[1] for row in self.db.execute("SELECT status,count(*) FROM tasks GROUP BY status")}

    def failures(self):
        return [dict(row) for row in self.db.execute(
            """SELECT task_id,task_type,version_id,page_range,status,error_type,error_message,attempts
            FROM tasks WHERE error_type IS NOT NULL ORDER BY task_type,version_id,page_range""")]

    def debit(self, name, amount, limit):
        if type(amount) is not int or amount < 0:
            raise ValueError("Budget debit must be a nonnegative integer")
        with self.transaction():
            self.db.execute("INSERT OR IGNORE INTO budget(name) VALUES(?)",(name,))
            return self.db.execute(
                "UPDATE budget SET used=used+? WHERE name=? AND used+?<=?",(amount,name,amount,limit)
            ).rowcount == 1

    def used(self, name):
        row = self.db.execute("SELECT used FROM budget WHERE name=?",(name,)).fetchone()
        return row[0] if row else 0
