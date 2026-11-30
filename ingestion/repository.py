"""SQLite storage for versioned metadata, artifact state and run history."""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sqlite3

from .models import PaperMetadata, json_text, split_version, utc_now

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id TEXT PRIMARY KEY,
    latest_version_no INTEGER NOT NULL CHECK (latest_version_no > 0),
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    FOREIGN KEY (arxiv_id, latest_version_no)
        REFERENCES paper_versions(arxiv_id, version_no) DEFERRABLE INITIALLY DEFERRED
);
CREATE TABLE IF NOT EXISTS paper_versions (
    version_id TEXT PRIMARY KEY,
    arxiv_id TEXT NOT NULL REFERENCES papers(arxiv_id),
    version_no INTEGER NOT NULL CHECK (version_no > 0),
    document_id TEXT NOT NULL UNIQUE,
    first_seen_at TEXT NOT NULL,
    last_seen_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    relevance_json TEXT,
    UNIQUE(arxiv_id, version_no)
);
CREATE TABLE IF NOT EXISTS artifacts (
    version_id TEXT NOT NULL REFERENCES paper_versions(version_id),
    kind TEXT NOT NULL CHECK (kind IN ('pdf', 'pages')),
    status TEXT NOT NULL CHECK (status IN ('success', 'partial', 'failed')),
    path TEXT,
    sha256 TEXT,
    size INTEGER,
    parent_sha256 TEXT,
    parser_version TEXT,
    config_hash TEXT,
    page_count INTEGER,
    error_type TEXT,
    error_message TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (version_id, kind)
);
CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id INTEGER PRIMARY KEY,
    command TEXT NOT NULL,
    args_json TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL,
    stats_json TEXT
);
CREATE TABLE IF NOT EXISTS run_events (
    event_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES ingestion_runs(run_id),
    stage TEXT NOT NULL,
    outcome TEXT NOT NULL,
    version_id TEXT REFERENCES paper_versions(version_id),
    detail_json TEXT NOT NULL,
    occurred_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS artifacts_kind_status ON artifacts(kind, status);
CREATE INDEX IF NOT EXISTS events_run_stage ON run_events(run_id, stage);
"""


@dataclass(frozen=True)
class Artifact:
    version_id: str
    kind: str
    status: str
    path: str | None = None
    sha256: str | None = None
    size: int | None = None
    parent_sha256: str | None = None
    parser_version: str | None = None
    config_hash: str | None = None
    page_count: int | None = None
    error_type: str | None = None
    error_message: str | None = None


class Repository:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)

    def __enter__(self):
        return self

    def __exit__(self, *errors):
        self.db.close()

    def start_run(self, command, args):
        with self.db:
            self.db.execute(
                """UPDATE ingestion_runs SET status='interrupted', finished_at=?
                WHERE status='running'""", (utc_now(),),
            )
            cursor = self.db.execute(
                "INSERT INTO ingestion_runs(command,args_json,started_at,status) VALUES(?,?,?,'running')",
                (command, json_text(args), utc_now()),
            )
            return cursor.lastrowid

    def finish_run(self, run_id, status, stats):
        with self.db:
            self.db.execute(
                "UPDATE ingestion_runs SET status=?, finished_at=?, stats_json=? WHERE run_id=?",
                (status, utc_now(), json_text(stats), run_id),
            )

    def _event(self, run_id, stage, outcome, version_id, detail):
        self.db.execute(
            """INSERT INTO run_events(run_id,stage,outcome,version_id,detail_json,occurred_at)
            VALUES(?,?,?,?,?,?)""",
            (run_id, stage, outcome, version_id, json_text(detail), utc_now()),
        )

    def event(self, run_id, stage, outcome, version_id=None, **detail):
        with self.db:
            self._event(run_id, stage, outcome, version_id, detail)

    def events(self, run_id=None, outcomes=None):
        filters = []
        params = []
        if run_id is not None:
            filters.append("run_id=?")
            params.append(run_id)
        if outcomes:
            filters.append("outcome IN (" + ",".join("?" for _ in outcomes) + ")")
            params.extend(outcomes)
        where = " WHERE " + " AND ".join(filters) if filters else ""
        for row in self.db.execute("SELECT * FROM run_events" + where + " ORDER BY event_id", params):
            data = dict(row)
            data["detail"] = json.loads(data.pop("detail_json"))
            yield data

    def _upsert(self, paper, seen_at):
        _, number = split_version(paper.version_id)
        old = self.db.execute(
            "SELECT metadata_json FROM paper_versions WHERE version_id=?", (paper.version_id,),
        ).fetchone()
        data = paper.as_dict()
        if old:
            previous = json.loads(old["metadata_json"])
            for key in data:
                if not data[key] or (
                    key in ("license", "publication_status") and data[key] == "unknown"
                ):
                    data[key] = previous.get(key)
            for key in ("topics", "categories"):
                data[key] = sorted(set(previous[key]) | set(data[key]))
        self.db.execute(
            """INSERT INTO papers VALUES(?,?,?,?)
            ON CONFLICT(arxiv_id) DO UPDATE SET
              latest_version_no=max(papers.latest_version_no, excluded.latest_version_no),
              last_seen_at=excluded.last_seen_at""",
            (paper.arxiv_id, number, seen_at, seen_at),
        )
        self.db.execute(
            """INSERT INTO paper_versions
            (version_id,arxiv_id,version_no,document_id,first_seen_at,last_seen_at,metadata_json)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(version_id) DO UPDATE SET
              last_seen_at=excluded.last_seen_at,
              metadata_json=excluded.metadata_json""",
            (paper.version_id, paper.arxiv_id, number, paper.document_id, seen_at, seen_at,
             json_text(data)),
        )
        return old is None

    def ingest(self, path, run_id):
        counts = {"candidates": 0, "accepted": 0, "new_versions": 0, "rejected": 0}
        with Path(path).open("rb") as source, self.db:
            for line_no, raw in enumerate(source, 1):
                if not raw.strip():
                    continue
                counts["candidates"] += 1
                try:
                    row = json.loads(raw.decode("utf-8-sig" if line_no == 1 else "utf-8"))
                    paper = PaperMetadata.from_record(row)
                except (ValueError, UnicodeError) as exc:
                    counts["rejected"] += 1
                    self._event(run_id, "ingest", "rejected", None, {
                        "line": line_no, "error_type": type(exc).__name__, "error_message": str(exc),
                    })
                    continue
                counts["accepted"] += 1
                counts["new_versions"] += int(self._upsert(paper, utc_now()))
            self._event(run_id, "ingest", "summary", None, counts)
        return counts

    def versions(self, latest_only=True):
        sql = """
        SELECT p.version_id,p.metadata_json,p.relevance_json,p.first_seen_at,p.last_seen_at
        FROM paper_versions p JOIN papers a USING (arxiv_id)
        """
        if latest_only:
            sql += " WHERE p.version_no=a.latest_version_no"
        sql += " ORDER BY p.arxiv_id,p.version_no"
        for row in self.db.execute(sql):
            paper = json.loads(row["metadata_json"])
            paper["first_seen_at"] = row["first_seen_at"]
            paper["last_seen_at"] = row["last_seen_at"]
            paper["relevance"] = json.loads(row["relevance_json"]) if row["relevance_json"] else None
            yield paper

    def set_relevance(self, values):
        with self.db:
            self.db.executemany(
                "UPDATE paper_versions SET relevance_json=? WHERE version_id=?",
                ((json_text(value), version_id) for version_id, value in values),
            )

    def get_artifact(self, version_id, kind):
        row = self.db.execute(
            "SELECT * FROM artifacts WHERE version_id=? AND kind=?", (version_id, kind),
        ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data.pop("updated_at")
        return Artifact(**data)

    def save_artifact(self, artifact, run_id, **detail):
        values = asdict(artifact)
        params = {**values, "updated_at": utc_now()}
        with self.db:
            self.db.execute(
                """INSERT INTO artifacts VALUES
                (:version_id,:kind,:status,:path,:sha256,:size,:parent_sha256,:parser_version,
                 :config_hash,:page_count,:error_type,:error_message,:updated_at)
                ON CONFLICT(version_id, kind) DO UPDATE SET status=excluded.status,
                 path=excluded.path,sha256=excluded.sha256,size=excluded.size,
                 parent_sha256=excluded.parent_sha256,parser_version=excluded.parser_version,
                 config_hash=excluded.config_hash,page_count=excluded.page_count,
                 error_type=excluded.error_type,error_message=excluded.error_message,
                 updated_at=excluded.updated_at""", params,
            )
            stage = "download" if artifact.kind == "pdf" else "parse"
            self._event(run_id, stage, artifact.status, artifact.version_id, {
                **detail, "error_type": artifact.error_type, "error_message": artifact.error_message,
            })

    def counts(self):
        return {
            table: self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
            for table in ("papers", "paper_versions", "artifacts", "ingestion_runs", "run_events")
        }


@contextmanager
def corpus_lock(root):
    """Serialize CLI writers and release the lock even when a process exits."""
    root.mkdir(parents=True, exist_ok=True)
    lock_path = root / ".pipeline.lock"
    with closing(lock_path.open("a+b")) as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Another pipeline process holds the corpus lock") from exc
        yield
