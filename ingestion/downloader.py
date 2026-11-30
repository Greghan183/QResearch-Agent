"""Bounded, serial downloads of exact arXiv PDF versions."""
from dataclasses import dataclass
from datetime import timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from pathlib import Path
import time
from urllib.parse import urljoin, urlsplit

import httpx
import pymupdf

from .models import file_id
from .repository import Artifact
from .storage import atomic_output, local_path, verified_path

HOSTS = {"arxiv.org", "export.arxiv.org"}
RECOVERABLE_STATUS = {408, 429, 500, 502, 503, 504}
REDIRECT_STATUS = {301, 302, 303, 307, 308}
PREFERRED = ("2410.12551", "2408.13687", "2112.03708", "2109.10805", "2410.15870")


class DownloadError(RuntimeError):
    def __init__(self, kind, message, *, stop=False):
        super().__init__(message)
        self.kind = kind
        self.stop = stop


def validate_url(url, version_id):
    paths = {f"/pdf/{version_id}", f"/pdf/{version_id}.pdf"}
    try:
        parts = urlsplit(url)
        valid = (
            parts.scheme == "https"
            and parts.hostname in HOSTS
            and parts.port in (None, 443)
            and parts.username is None
            and parts.password is None
            and parts.path in paths
            and not parts.query and not parts.fragment
            and not any(ord(char) < 33 or char == "\\" for char in url)
        )
    except ValueError:
        valid = False
    if not valid:
        raise DownloadError("UnsafeURL", "Expected an allowlisted HTTPS URL for this exact arXiv version")
    return url


def inspect_pdf(path):
    try:
        with path.open("rb") as stream:
            if not stream.read(8).startswith(b"%PDF-"):
                raise ValueError("Missing PDF header")
            stream.seek(max(0, path.stat().st_size - 4096))
            if b"%%EOF" not in stream.read():
                raise ValueError("Missing PDF end marker")
        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass or pdf.page_count < 1 or pdf.is_repaired:
                raise ValueError("PDF is encrypted, empty or structurally damaged")
            return pdf.page_count
    except (ValueError, RuntimeError) as exc:
        raise DownloadError("InvalidPDF", str(exc)) from exc


def usable_pdf(root, artifact):
    path = verified_path(root, artifact)
    if path:
        try:
            inspect_pdf(path)
            return path
        except (DownloadError, OSError):
            pass
    return None


def retry_after_seconds(value, now):
    if not value:
        return 0
    if value.isascii() and value.isdigit():
        try:
            return int(value)
        except ValueError:
            return float("inf")
    try:
        deadline = parsedate_to_datetime(value)
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return max(0, deadline.timestamp() - now)
    except (TypeError, ValueError, OverflowError):
        return 0


@dataclass(frozen=True)
class DownloadConfig:
    interval: float = 15
    attempts: int = 3
    max_bytes: int = 64 * 1024 * 1024
    max_wait: float = 60
    max_redirects: int = 3


class AccessClock:
    """Store the next permissible request time across successive CLI runs."""
    def __init__(self, path, config, clock=time.time, sleep=time.sleep):
        self.path = path
        self.config = config
        self.clock = clock
        self.sleep = sleep
        self.next_at = float(path.read_text(encoding="utf-8")) if path.exists() else 0

    def reserve_until(self, deadline):
        self.next_at = max(self.next_at, deadline)
        with atomic_output(self.path) as stream:
            stream.write(str(self.next_at))

    def wait_for_slot(self):
        wait = self.next_at - self.clock()
        if wait > self.config.max_wait:
            raise DownloadError("AccessDeferred", "Server cooldown exceeds the per-run wait budget", stop=True)
        if wait > 0:
            self.sleep(wait)
        self.reserve_until(self.clock() + self.config.interval)


class Downloader:
    def __init__(self, root, client, config=None, clock=time.time, sleep=time.sleep):
        self.root = root
        self.client = client
        self.config = config or DownloadConfig()
        self.access = AccessClock(local_path(root, ".pdf-next-request"), self.config, clock, sleep)

    def _write(self, response, destination):
        media = response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if media in {"text/html", "application/xhtml+xml"}:
            raise DownloadError("InvalidPDF", "Server returned an HTML document")
        length = response.headers.get("Content-Length", "")
        declared = int(length) if length.isascii() and length.isdigit() and len(length) <= 18 else None
        if length and (declared is None or declared > self.config.max_bytes):
            raise DownloadError("SizeLimit", "Advertised content length is invalid or too large")
        checksum = sha256()
        size = 0
        with atomic_output(destination, binary=True) as stream:
            for chunk in response.iter_bytes(chunk_size=64 * 1024):
                size += len(chunk)
                if size > self.config.max_bytes:
                    raise DownloadError("SizeLimit", "Stream exceeded the PDF byte limit")
                stream.write(chunk)
                checksum.update(chunk)
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if declared is not None and encoding == "identity" and declared != size:
                raise DownloadError("IncompletePDF", "Received byte count differs from Content-Length")
            stream.flush()
            inspect_pdf(Path(stream.name))
        return checksum.hexdigest(), size

    def _attempt(self, url, version_id, destination, attempt, record):
        for hop in range(self.config.max_redirects + 1):
            validate_url(url, version_id)
            self.access.wait_for_slot()
            record("request", attempt=attempt, hop=hop, url=url)
            with self.client.stream("GET", url, follow_redirects=False) as response:
                status = response.status_code
                retry_after = response.headers.get("Retry-After")
                record("response", attempt=attempt, hop=hop, http_status=status, retry_after=retry_after)
                if status in REDIRECT_STATUS:
                    target = response.headers.get("Location")
                    if hop == self.config.max_redirects or not target:
                        raise DownloadError("InvalidRedirect", "Redirect limit reached or no Location header")
                    if any(ord(char) < 33 or char == "\\" for char in target):
                        raise DownloadError("UnsafeURL", "Invalid redirect URL")
                    url = urljoin(url, target)
                    continue
                if status == 200:
                    return self._write(response, destination)
                if status == 403:
                    self.access.reserve_until(self.access.clock() + 300)
                    raise DownloadError("HTTP403", "Access denied by server; download batch stopped", stop=True)
                if status not in RECOVERABLE_STATUS:
                    raise DownloadError(f"HTTP{status}", f"HTTP {status}")
                wait = max(2 ** attempt, retry_after_seconds(retry_after, self.access.clock()))
                self.access.reserve_until(self.access.clock() + wait)
                if wait > self.config.max_wait:
                    raise DownloadError(f"HTTP{status}", "Retry-After exceeds the per-run wait budget", stop=True)
                raise RetryableStatus(status)
        raise DownloadError("InvalidRedirect", "Redirect limit reached")

    def fetch(self, paper, record):
        version_id = paper["version_id"]
        url = paper["pdf_url"] or f"https://arxiv.org/pdf/{version_id}"
        relative = f"raw/pdf/{file_id(version_id)}.pdf"
        destination = local_path(self.root, relative)
        for attempt in range(1, self.config.attempts + 1):
            try:
                checksum, size = self._attempt(url, version_id, destination, attempt, record)
                return Artifact(version_id, "pdf", "success", relative, checksum, size)
            except RetryableStatus as exc:
                if attempt == self.config.attempts or (exc.status == 429 and attempt >= 2):
                    stop = exc.status == 429
                    if stop:
                        self.access.reserve_until(self.access.clock() + 300)
                    raise DownloadError(f"HTTP{exc.status}", f"HTTP {exc.status} after {attempt} attempt(s)",
                                        stop=stop) from exc
            except (httpx.TransportError, httpx.DecodingError) as exc:
                record("network_error", attempt=attempt, error_type=type(exc).__name__,
                       error_message=str(exc))
                if attempt == self.config.attempts:
                    raise DownloadError(type(exc).__name__, str(exc)) from exc
                self.access.reserve_until(self.access.clock() + 2 ** attempt)
        raise RuntimeError("Invalid attempt budget")


class RetryableStatus(Exception):
    def __init__(self, status):
        self.status = status


def select_papers(repo, limit, paper_ids=(), *, prioritize=True):
    papers = list(repo.versions())
    if paper_ids:
        lookup = {paper["arxiv_id"]: paper for paper in papers}
        missing = [paper_id for paper_id in paper_ids if paper_id not in lookup]
        if missing:
            raise ValueError("Unknown paper IDs: " + ", ".join(missing))
        return [lookup[paper_id] for paper_id in dict.fromkeys(paper_ids)][:limit]
    if prioritize:
        order = {paper_id: index for index, paper_id in enumerate(PREFERRED)}
        papers.sort(key=lambda paper: (
            order.get(paper["arxiv_id"], len(order)),
            -(paper["relevance"] or {}).get("relevance_score", 0),
            paper["arxiv_id"],
        ))
    return papers[:limit]


def download_papers(repo, root, run_id, papers, *, client=None, config=None, cache_only=False):
    counts = {"selected": len(papers), "success": 0, "failed": 0, "skipped": 0, "not_attempted": 0}
    batch_stopped = False
    downloader = None if cache_only else Downloader(root, client, config)
    for paper in papers:
        version_id = paper["version_id"]
        def record(outcome, **detail):
            repo.event(run_id, "download", outcome, version_id, **detail)

        old = repo.get_artifact(version_id, "pdf")
        if usable_pdf(root, old):
            counts["skipped"] += 1
            record("skipped", reason="verified_cache", sha256=old.sha256)
            continue
        if batch_stopped or cache_only:
            counts["not_attempted"] += 1
            record("not_attempted", reason="access_paused" if batch_stopped else "cache_only")
            continue
        if old and old.status == "success":
            record("invalid_cache", error_type="IntegrityMismatch", error_message="PDF missing or invalid")
        try:
            artifact = downloader.fetch(paper, record)
            repo.save_artifact(artifact, run_id, recovery="fresh_transfer")
            counts["success"] += 1
        except (DownloadError, OSError, ValueError) as exc:
            artifact = Artifact(version_id, "pdf", "failed",
                                error_type=getattr(exc, "kind", type(exc).__name__),
                                error_message=str(exc))
            repo.save_artifact(artifact, run_id)
            counts["failed"] += 1
            batch_stopped = getattr(exc, "stop", False)
    return counts
