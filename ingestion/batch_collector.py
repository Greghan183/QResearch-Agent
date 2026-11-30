"""Rate-limited, restartable Atom metadata collection and topic allocation."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import time
import unicodedata
import xml.etree.ElementTree as ET

import httpx

from .arxiv_client import API, parse_feed
from .downloader import AccessClock, DownloadConfig, DownloadError, retry_after_seconds
from .models import DOI, DOI_PREFIX, split_version
from .parser_runner import read_json, write_json
from .parsers.schema import fingerprint
from .repository import corpus_lock
from .storage import local_path, write_jsonl

TOPICS = Path(__file__).resolve().parents[1] / "configs/corpus_topics.json"
SEEDS = {
    "quant-ph/9604034": "Knill–Laflamme conditions",
    "quant-ph/9705052": "Stabilizer codes",
    "quant-ph/0110143": "Topological quantum memory",
    "2111.03654": "Quantum LDPC",
    "2408.13687": "Logical error suppression experiment",
    "2410.12551": "Quantum subspace verification",
    "1709.03353": "Optimal quantum state verification",
    "2109.10805": "Verification statistics and sample complexity",
    "2002.08953": "Classical shadows",
}
LEVELS = ("CORE", "ADJACENT", "BACKGROUND", "LOW_RELEVANCE", "UNKNOWN")
CONTRIBUTION = re.compile(r"\b(?:we (?:present|propose|introduce|develop|demonstrate|show|study|provide|prove|investigate|design|construct|report|analyse|analyze)|this (?:work|paper|study))\b", re.I)


def normalize(text):
    return " " + re.sub(r"[^\w]+", " ", unicodedata.normalize("NFKC", text or "").casefold()).strip() + " "


def document_doi(value):
    doi = DOI_PREFIX.sub("", (value or "").strip()).lower()
    return doi if DOI.fullmatch(doi) else None


def query(topic, settings):
    clauses = [f'{field}:"{term}"' for term in topic["terms"] for field in ("ti", "abs")]
    if any(not re.fullmatch(r"[\w -]+", term) for term in topic["terms"]):
        raise ValueError(f"Unsafe query term in topic {topic['id']}")
    category = settings["field_category"]
    if not re.fullmatch(r"[\w.-]+", category):
        raise ValueError("Invalid arXiv category")
    expression = f"cat:{category} AND ({' OR '.join(clauses)})"
    if settings.get("start_date") or settings.get("end_date"):
        start = settings.get("start_date") or "199101010000"
        end = settings.get("end_date") or "209912312359"
        if not (re.fullmatch(r"\d{12}", start) and re.fullmatch(r"\d{12}", end) and start <= end):
            raise ValueError("Expected ordered YYYYMMDDHHMM bounds")
        expression += f" AND submittedDate:[{start} TO {end}]"
    return expression


class SourcePaused(RuntimeError):
    pass


class ArxivSource:
    def __init__(self, root, client, attempts=2, clock=None, offline=False):
        self.root, self.client, self.attempts, self.offline = root, client, attempts, offline
        self.cached = self.requests = 0
        self.events = []
        self.clock = clock or AccessClock(root / ".atom-next-request", DownloadConfig(interval=3.2))

    def fetch(self, params, topic):
        token = fingerprint({"url": API, "params": params, "topic": topic})
        path = local_path(self.root, f"query_cache/{token}.json")
        if path.is_file():
            data = read_json(path)
            if data["params"] != params or data["rows_sha256"] != fingerprint(data["rows"]):
                raise ValueError(f"Damaged Atom cache: {token}")
            self.cached += 1
            return data["rows"]
        if self.offline:
            raise SourcePaused(f"Offline cache miss: {topic} {params.get('start', 0)}")
        for attempt in range(self.attempts):
            try:
                self.clock.wait_for_slot()
                self.requests += 1
                res = self.client.get(API, params=params, follow_redirects=False)
                self.events.append({"topic": topic, "params": params, "http_status": res.status_code})
                if res.status_code == 200:
                    if len(res.content) > 8 * 1024 * 1024:
                        raise ValueError("Unexpectedly large Atom response")
                    rows = parse_feed(res.content, topic)
                    write_json(path, {"params": params, "topic": topic, "rows": rows,
                                      "rows_sha256": fingerprint(rows)})
                    return rows
                if res.status_code not in {429, 503, 500, 502, 504}:
                    self.clock.reserve_until(time.time() + 300)
                    raise SourcePaused(f"arXiv metadata HTTP {res.status_code}")
                retry = retry_after_seconds(res.headers.get("Retry-After"), time.time())
                self.clock.reserve_until(time.time() + max(4 * 2 ** attempt, retry))
                reason = f"HTTP {res.status_code}"
            except httpx.TransportError as exc:
                reason = type(exc).__name__
                self.events.append({"topic": topic, "params": params, "error": reason})
                self.clock.reserve_until(time.time() + 4 * 2 ** attempt)
            except (ValueError, OSError, DownloadError, ET.ParseError) as exc:
                raise SourcePaused(f"arXiv returned unusable metadata: {exc}") from exc
        self.clock.reserve_until(time.time() + 300)
        raise SourcePaused(f"arXiv source paused after {reason}")


def score_record(row, topics):
    title, abstract = normalize(row.get("title")), normalize(row.get("abstract"))
    contributions = [normalize(sentence) for sentence in re.split(r"(?<=[.!?])\s+", row.get("abstract") or "")
                     if CONTRIBUTION.search(sentence)]
    scores, rationale = {}, {}
    for item in topics:
        terms = [normalize(term) for term in item["terms"]]
        strong = [term.strip() for term in terms if term in title]
        research = [term.strip() for term in terms if any(term in sentence for sentence in contributions)]
        text = [term.strip() for term in terms if term in abstract]
        if not (strong or research or text):
            continue
        points = 5 * bool(strong) + 3 * bool(research) + bool(text)
        # Generic measurement is not a sufficient standalone research topic.
        if item["id"] == "measurement" and set(strong + research + text) == {"quantum measurement"}:
            points = 1
        scores[item["id"]] = points
        rationale[item["id"]] = {"title": strong, "contribution": research, "abstract": text}
    score = max(scores.values(), default=0)
    level = "CORE" if score >= 5 else "ADJACENT" if score >= 3 else "BACKGROUND" if score else (
        "LOW_RELEVANCE" if row.get("abstract") else "UNKNOWN")
    return {"score": score, "relevance": level, "topic_scores": scores, "matches": rationale}


def deduplicate(rows):
    versions, arxiv = {}, {}
    for row in rows:
        base, number = split_version(row["version_id"])
        if base != row.get("arxiv_id"):
            raise ValueError("Inconsistent arXiv source identifier")
        topics = set(versions.get(row["version_id"], {}).get("topics", ())) | set(row.get("topics", ()))
        versions[row["version_id"]] = {**row, "topics": sorted(topics)}
        if base not in arxiv or number >= arxiv[base][0]:
            arxiv[base] = number, row["version_id"]
    independent, relations, doi_seen, names = [], [], {}, {}
    for _, version in sorted(arxiv.values(), key=lambda pair: pair[1]):
        paper = versions[version]
        doi = document_doi(paper.get("doi"))
        if doi:
            paper["doi"] = doi
        if doi and doi in doi_seen:
            relations.append({"left": doi_seen[doi], "right": version, "method": "doi", "disposition": "same_work"})
            continue
        if doi:
            doi_seen[doi] = version
        title = normalize(paper.get("title"))
        authors = tuple(normalize(n) for n in paper.get("authors", [])[:2])
        year = (paper.get("published") or "")[:4]
        if title.strip() and authors and year:
            key = title, authors, year
            if key in names:
                relations.append({"left": names[key], "right": version, "method": "title_authors_year",
                                  "disposition": "possible_duplicate_retained"})
            else:
                names[key] = version
        independent.append(paper)
    return list(versions.values()), independent, relations


def choose_papers(scored, topics, fixed, total, seed):
    if total < len(fixed):
        raise ValueError("Target cannot omit the frozen baseline")
    bins = Counter()
    order = {topic["id"]: i for i, topic in enumerate(topics)}
    quotas = {t["id"]: t["quota"] * total / 100 for t in topics}
    rows = {row["arxiv_id"]: row for row in scored}
    result = []
    for version in fixed:
        paper = rows.get(split_version(version)[0])
        ranking = {} if paper is None else paper["topic_scores"]
        topic = max(ranking, key=lambda name: (ranking[name], -order[name])) if ranking else "baseline"
        bins[topic] += 1
        result.append({"version_id":version,"primary_topic":topic,"reason":"frozen_baseline"})
    selected = {split_version(version)[0] for version in fixed}
    rng = random.Random(seed)
    ordered = sorted(scored, key=lambda row: row["arxiv_id"])
    tie = {row["arxiv_id"]: rng.random() for row in ordered}
    ordered.sort(key=lambda r: (-int(r["arxiv_id"] in SEEDS), -r["score"], tie[r["arxiv_id"]]))
    for row in ordered:
        if len(result) >= total:
            break
        if row["arxiv_id"] in selected or row["relevance"] not in {"CORE", "ADJACENT"}:
            continue
        options = [t for t,s in row["topic_scores"].items() if s >= 3]
        if not options:
            continue
        picked = max(options, key=lambda t: (bins[t] < quotas[t], row["topic_scores"][t],
                                              quotas[t] - bins[t], -order[t]))
        reason = "topic_quota" if bins[picked] < quotas[picked] else "adjacent_quota_fill"
        result.append({"version_id":row["version_id"],"primary_topic":picked,"reason":reason})
        bins[picked] += 1
        selected.add(row["arxiv_id"])
    return result


def relevance_sample(scored, seed, n=50):
    population = sorted(scored, key=lambda r: r["arxiv_id"])
    rng = random.Random(seed)
    rng.shuffle(population)
    bins = [
        [r for r in population if r["score"] >= 5],
        [r for r in population if 3 <= r["score"] < 5],
        [r for r in population if r["score"] < 3],
    ]
    sample = []
    while len(sample) < n and any(bins):
        for bucket, cases in zip(("high", "medium", "low"), bins):
            if cases and len(sample) < n:
                sample.append({**cases.pop(), "sample_stratum": bucket, "review_status": "pending"})
    return sample


def collect(root, config, target, seed, *, imported=(), offline=False, client=None):
    root.mkdir(parents=True, exist_ok=True)
    all_rows = list(imported)
    queries = {t["id"]: query(t, config) for t in config["topics"]}
    failures = []
    seed_rows = []
    with corpus_lock(root):
        source = ArxivSource(root, client, offline=offline)
        try:
            seed_rows = source.fetch({"id_list": ",".join(SEEDS), "max_results": len(SEEDS)}, "core_seed")
            seed_rows = [{**row, "seed_reason": SEEDS[row["arxiv_id"]],
                          "metadata_evidence_url": row["source_url"]}
                         for row in seed_rows if row["arxiv_id"] in SEEDS and row["authors"]]
        except SourcePaused as exc:
            failures.append({"stage":"metadata","error":str(exc)})
        all_rows += seed_rows
        if not failures:
            for sort in ("relevance", "submittedDate"):
                for offset in (0, 50):
                    for label, expression in queries.items():
                        try:
                            all_rows += source.fetch({"search_query":expression,"start":offset,"max_results":50,
                                                      "sortBy":sort,"sortOrder":"descending"}, label)
                        except SourcePaused as exc:
                            failures.append({"stage":"metadata","topic":label,"error":str(exc)})
                            break
                    versions, unique, relations = deduplicate(all_rows)
                    eligible = sum(score_record(r,config["topics"])["relevance"] in {"CORE","ADJACENT"} for r in unique)
                    if failures or eligible >= target:
                        break
                if failures or eligible >= target:
                    break
        versions, unique, relations = deduplicate(all_rows)
        scored = [{**row, **score_record(row,config["topics"])} for row in unique]
        write_jsonl(root/"metadata_versions.jsonl", sorted(versions,key=lambda row:row["version_id"]))
        write_jsonl(root/"candidates.jsonl",scored)
        write_jsonl(root/"core_papers.jsonl",seed_rows)
        write_jsonl(root/"duplicate_candidates.jsonl",relations)
        write_jsonl(root/"relevance_samples.jsonl",relevance_sample(scored,seed))
        write_jsonl(root/"collection_failures.jsonl",failures)
        write_jsonl(root/"metadata_requests.jsonl",source.events)
        report = {"raw_records":len(all_rows), "independent_candidates":len(scored),
                  "eligible_candidates":sum(row["relevance"] in {"CORE","ADJACENT"} for row in scored),
                  "metadata_records":len(scored), "abstract_records":sum(bool(r.get("abstract")) for r in scored),
                  "version_records":len(versions), "target_candidates":target, "verified_seeds":len(seed_rows),
                  "http_requests_this_run":source.requests, "cache_hits_this_run":source.cached,
                  "same_work_doi":sum(r["disposition"]=="same_work" for r in relations),
                  "duplicate_record_fraction":(len(all_rows)-len(scored))/len(all_rows) if all_rows else 0,
                  "relevance":dict(Counter(row["relevance"] for row in scored)), "query_expressions":queries,
                  "failures":failures,"seed":seed}
        write_json(root/"topic_distribution.json",dict(Counter(t for r in scored for t in r["topic_scores"])))
        write_json(root/"collection_report.json",report)
        return report
