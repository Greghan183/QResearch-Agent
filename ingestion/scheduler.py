"""Run bounded download and parsing jobs against an isolated campaign."""
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
import sqlite3
import time
from uuid import uuid4

from .downloader import DownloadConfig, DownloadError, Downloader, usable_pdf
from .models import split_version
from .parser_runner import PAPERS, parse_paper, read_json, read_paper, verified_run
from .parsers.schema import fingerprint
from .repository import Repository
from .resource_manager import BudgetHTTP
from .storage import atomic_output, local_path


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        yield from (json.loads(line) for line in stream if line.strip())


def initialize_campaign(root, baseline, *, allow_partial=False):
    if (root/"literature.db").is_file():
        return False
    verified = []
    for version in PAPERS:
        try:
            verified.append(read_paper(baseline, version))
        except ValueError:
            if not allow_partial:
                raise
    root.mkdir(parents=True, exist_ok=True)
    stage = root/"literature.db.bootstrap"
    # Copy and verify only the five frozen PDFs. Published SQLite appears after all copies succeed.
    with closing(sqlite3.connect((baseline/"literature.db").as_uri()+"?mode=ro",uri=True)) as source:
        with closing(sqlite3.connect(stage)) as target:
            source.backup(target)
    for paper, original, expected in verified:
        target = local_path(root, original.relative_to(baseline))
        target.parent.mkdir(parents=True,exist_ok=True)
        copy2(original,target)
        if sha256(target.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Baseline PDF copy failed checksum: {paper['version_id']}")
    inherited_clock = baseline/".pdf-next-request"
    campaign_clock = root/".pdf-next-request"
    if inherited_clock.is_file():
        deadline = float(inherited_clock.read_text(encoding="utf-8"))
        current = float(campaign_clock.read_text(encoding="utf-8")) if campaign_clock.is_file() else 0
        with atomic_output(campaign_clock) as stream:
            stream.write(str(max(current, deadline)))
    stage.replace(root/"literature.db")
    return True


class Scheduler:
    def __init__(self,root,repo,queue,registry,options,config,*,max_downloads,traffic,
                 max_enhanced_pages,max_retries,offline,client,harvesting=False):
        self.root,self.repo,self.queue = root,repo,queue
        self.registry,self.options = registry,options
        self.max_downloads,self.traffic,self.max_enhanced_pages = max_downloads,traffic,max_enhanced_pages
        self.max_retries,self.offline = max_retries,offline
        self.pdf_host = "export.arxiv.org" if harvesting else "arxiv.org"
        self.client = None if offline else BudgetHTTP(client,queue,traffic)
        self.config_hash = fingerprint([config,options.formula,options.threads])
        self.worker = "qresearch-"+uuid4().hex
        self.run_id = repo.start_run("scale-v027",{"offline":offline})
        self.stats = Counter()
        self.download_ids = {}
        self.fast_ids = {}
        self.unavailable = []

    def queue_base(self, plan):
        versions = {v["version_id"]:v for v in self.repo.versions(False)}
        for priority, selected in enumerate(reversed(plan),1):
            ver = selected["version_id"]
            if ver not in versions:
                self.unavailable.append({"version_id": ver, "reason": "metadata_missing"})
                continue
            paper = versions[ver]
            dl = self.queue.add("DOWNLOAD_PDF",fingerprint([ver,paper.get("pdf_url")]),"v027-exact-pdf",
                                paper_id=paper["arxiv_id"],version_id=ver,priority=priority,
                                max_attempts=self.max_retries+1)
            pa = self.queue.add("PARSE_PYMUPDF",fingerprint([ver,dl]),self.config_hash,
                                paper_id=paper["arxiv_id"],version_id=ver,priority=priority,
                                max_attempts=self.max_retries+1,dependencies=[dl])
            self.download_ids[ver],self.fast_ids[ver] = dl,pa
        return versions

    def download(self,versions):
        if self.offline:
            downloader = None
        else:
            downloader = Downloader(self.root,self.client,DownloadConfig(attempts=2))
        for version, task in reversed(self.download_ids.items()):
            previous = self.queue.get(task)
            artifact = self.repo.get_artifact(version,"pdf")
            valid = usable_pdf(self.root,artifact)
            if previous["status"] == "SUCCEEDED":
                recorded = json.loads(previous["result_json"])
                if valid and recorded["verified_artifact"] == artifact.sha256:
                    self.stats["pdf_cache_hits"] += 1
                    continue
                self.queue.reopen(previous)
            elif valid and self.queue.adopt_verified_download(previous, {
                "verified_artifact":artifact.sha256, "size":artifact.size, "path":artifact.path
            }):
                self.stats["pdf_cache_hits"] += 1
                self.stats["pdf_cache_lease_reconciled"] += 1
                continue
            item = self.queue.claim(self.worker, 600, task_id=task)
            if not item:
                continue
            try:
                if valid:
                    self.stats["pdf_cache_hits"] += 1
                else:
                    if self.offline or not self.queue.debit("new_pdf_attempts",1,self.max_downloads):
                        reason = "offline_missing_pdf" if self.offline else "pdf_budget_exhausted"
                        self.queue.defer(item, reason)
                        self.unavailable.append({"version_id": version, "reason": reason})
                        continue
                    paper = {**versions[version],"pdf_url":f"https://{self.pdf_host}/pdf/{version}"}
                    def record(action,**detail):
                        self.repo.event(self.run_id,"download",action,version,**detail)
                    heartbeat_at = time.monotonic()
                    def keep_lease():
                        nonlocal heartbeat_at
                        now = time.monotonic()
                        if now - heartbeat_at >= 30:
                            if not self.queue.heartbeat(item, 600):
                                raise RuntimeError("Download lease was revoked or expired")
                            heartbeat_at = now
                    self.client.progress = keep_lease
                    try:
                        artifact = downloader.fetch(paper,record)
                    finally:
                        self.client.progress = None
                    if not usable_pdf(self.root,artifact):
                        raise DownloadError("InvalidPDF","Artifact verification failed after transfer")
                    self.repo.save_artifact(artifact,self.run_id)
                    self.stats["pdf_downloaded"] += 1
                self.queue.finish(item,"SUCCEEDED",result={"verified_artifact":artifact.sha256,
                                                          "size":artifact.size,"path":artifact.path})
            except (DownloadError,OSError) as exc:
                kind = getattr(exc,"kind",type(exc).__name__)
                stop = getattr(exc,"stop",False) or kind in {
                    "HTTP503","ConnectError","ReadError","ConnectTimeout","ReadTimeout"}
                if stop and downloader:
                    downloader.access.reserve_until(time.time()+300)
                outcome = "RETRYABLE_FAILED" if stop else "PERMANENT_FAILED"
                self.queue.finish(item,outcome,error_type=kind,error_message=str(exc))
                self.stats["pdf_failed"] += 1
                if stop:
                    break

    def parse_fast(self):
        for version, task in reversed(self.fast_ids.items()):
            artifact = self.repo.get_artifact(version, "pdf")
            previous = self.queue.get(task)
            if previous["status"] == "SUCCEEDED":
                if usable_pdf(self.root, artifact) and self.cached_task(previous, "pymupdf", artifact.sha256):
                    self.stats["parser_cache_hits"] += 1
                    continue
                self.queue.reopen(previous)
            item = self.queue.claim(self.worker, 2000, task_id=task)
            if item:
                self.parse_job(item, "pymupdf")

    def cached_task(self, item, backend, pdf_hash):
        try:
            result = json.loads(item["result_json"])
            path = local_path(self.root, result["cache_path"])
            hit = verified_run(path.parent, path.name)
            if hit:
                folder, manifest = hit
                if (manifest["pdf_sha256"] == pdf_hash and manifest["backend"] == backend
                    and manifest["version_id"] == item["version_id"]
                    and manifest["files"]["paper.json"][0] == result["verified_artifact"]
                    and (item["page_range"] is None or manifest["processed_pages"] == [int(item["page_range"])])):
                    return manifest, read_json(folder/"paper.json")
        except (KeyError, TypeError, OSError, ValueError):
            pass
        return None

    def parse_job(self,item,backend,*,cached=None):
        version = item["version_id"]
        try:
            result = cached or parse_paper(self.registry,self.root,self.root,backend,version,self.options,
                                           page_range=item["page_range"])
            if result["status"] not in {"success","page_subset"}:
                self.stats["parser_failures"] += 1
                if result["status"] == "unavailable":
                    self.queue.defer(item, "backend_unavailable")
                else:
                    self.queue.finish(item, "NEEDS_REVIEW", error_type="ParseFailed",
                                      error_message=result.get("error") or result["status"])
                return None
            path = local_path(self.root,result["cache_path"])
            checked = verified_run(path.parent,path.name)
            if not checked or checked[1]["pdf_sha256"]!=result["pdf_sha256"]:
                raise ValueError("No hash-verified parser artifact")
            self.stats["parser_cache_hits" if result["cache_hit"] else "parser_runs"] += 1
            self.queue.finish(item,"SUCCEEDED",result={
                "verified_artifact":checked[1]["files"]["paper.json"][0],
                "cache_path":result["cache_path"],"cache_hit":result["cache_hit"],
            })
            return result,read_json(path/"paper.json")
        except (OSError,RuntimeError,ValueError) as exc:
            self.stats["parser_failures"] += 1
            self.queue.finish(item,"NEEDS_REVIEW",error_type=type(exc).__name__,error_message=str(exc))
            return None

    def enhance(self,backend,version,number,pdf_hash):
        mode = "PARSE_"+backend.upper()
        config_hash = self.config_hash
        if self.registry is not None:
            info = self.registry.get(backend).info(self.options.device)
            if not info.available:
                return None, "backend_unavailable"
            config_hash = fingerprint([config_hash, self.options.device, self.options.table_structure, asdict(info)])
        task = self.queue.add(mode,pdf_hash,config_hash,paper_id=split_version(version)[0],
                              version_id=version,page_range=str(number),priority=1,
                              max_attempts=2,dependencies=[self.fast_ids[version]])
        row = self.queue.get(task)
        if row["status"]=="SUCCEEDED":
            hit = self.cached_task(row, backend, pdf_hash)
            if hit:
                self.stats["specialized_task_reuse"] += 1
                return hit, "reused_task"
            self.queue.reopen(row)
        if row["status"]=="NEEDS_REVIEW":
            return None,"prior_specialized_failure"
        job = self.queue.claim(self.worker,2000,task_id=task)
        if not job:
            return None,"specialized_task_waiting"
        cached = parse_paper(self.registry, self.root, self.root, backend, version, self.options,
                             page_range=str(number), cache_only=True)
        if cached["status"] == "unavailable":
            self.queue.defer(job, "backend_unavailable")
            return None, "backend_unavailable"
        if cached["status"] != "cache_miss":
            hit = self.parse_job(job,backend,cached=cached)
            return hit, "reused_parser_cache" if hit else "invalid_parser_cache"
        if not self.queue.debit("enhanced_pages",1,self.max_enhanced_pages):
            self.queue.defer(job, "page_budget_exhausted")
            return None,"specialized_page_budget_exhausted"
        result = self.parse_job(job,backend)
        return result,("specialized_ok" if result else "specialized_failed")
