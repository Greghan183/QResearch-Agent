"""Cold, matched-page benchmark using real isolated parser children."""
from collections import Counter
import random
import time

from .adaptive_router import compare_page, inspect_page, route
from .corpus_quality import classify_page
from .parser_benchmark import find_results
from .parser_runner import PAPERS, parse_paper, read_json, write_json
from .parsers.registry import ParserRegistry
from .adaptive_router import visible_text


def summarize(pages, eqs, config):
    measured = [inspect_page(page,config) for page in pages]
    text_pass = sum(classify_page(visible_text(p),p["quality_flags"],
                                  m["features"]["block_box_coverage"]<config["minimum_box_coverage"],
                                  "standard")[0] in {"accepted","accepted_with_warning"}
                    for p,m in zip(pages,measured))
    return {"pages":len(pages),"standard_pass":text_pass,"equation_candidates":eqs,
            "severe_glyph_pages":sum(x["features"]["severe_glyph_loss"] for x in measured),
            "layout_conflict_pages":sum(x["features"]["layout_conflict"] for x in measured),
            "page_numbers":[p["page_number"] for p in pages],
            "coordinate_coverage_mean":sum(x["features"]["block_box_coverage"] for x in measured)/len(pages)
            if pages else None}


def benchmark(corpus, known, output, config, options, *, seed=27, registry=None):
    registry = registry or ParserRegistry()
    version = PAPERS[0]
    _, cached = find_results(corpus,known,[version])
    p0 = cached["pymupdf",version]["pages"]
    low_pages = [p["page_number"] for p in p0 if inspect_page(p,config)["level"]=="low"]
    if not low_pages:
        raise ValueError("No low-risk baseline control page")
    low = random.Random(seed).choice(low_pages)
    high = 4
    selected = sorted({low,high})
    scope = ",".join(map(str,selected))
    runs, papers, reports = {}, {}, {}
    path = output/"reports/v027/adaptive_benchmark.json"
    for strategy,backend in (("S0","pymupdf"),("S1","docling"),("S2","mineru")):
        root = output/"benchmark_runs"/strategy
        run = parse_paper(registry,corpus,root,backend,version,options,page_range=scope,force=True)
        runs[strategy] = run
        if run.get("processed_pages")==selected:
            doc = read_json(root/run["cache_path"]/"paper.json")
            papers[strategy] = doc
            reports[strategy] = summarize(doc["pages"],len(doc["equations"]),config)
        else:
            reports[strategy] = {"status":run["status"],"error":run.get("error")}
        reports[strategy].update({"seconds":run.get("elapsed_seconds"),"calls":int(backend!="pymupdf"),
                                  "cache_hit":run.get("cache_hit"),"resources":run.get("resources")})
        write_json(path,{"status":"running","scope":selected,"strategies":reports})
    root = output/"benchmark_runs/S3"
    started = time.perf_counter()
    fast = parse_paper(registry,corpus,root,"pymupdf",version,options,page_range=scope,force=True)
    if fast.get("processed_pages")!=selected:
        raise ValueError("Adaptive fresh PyMuPDF run did not finish exact sample")
    doc = read_json(root/fast["cache_path"]/"paper.json")
    decisions, pages, equations, call_runs = [], [], 0, []
    for page in doc["pages"]:
        assessment = inspect_page(page,config)
        code, backends, explanation = route(assessment,config)
        best = page
        chosen = "pymupdf"
        satisfied = False
        for backend in backends:
            special = parse_paper(registry,corpus,root,backend,version,options,
                                  page_range=str(page["page_number"]),force=True)
            call_runs.append(special)
            if special.get("processed_pages") != [page["page_number"]]:
                continue
            alt = read_json(root/special["cache_path"]/"paper.json")
            equations += len(alt["equations"])
            improved, reason = compare_page(best,alt["pages"][0],inspect_page(best,config),
                                            inspect_page(alt["pages"][0],config),config)
            if improved:
                best,chosen = alt["pages"][0],backend
            satisfied = improved or bool(alt["equations"]) and code=="C"
            if satisfied:
                break
        decisions.append({"page":page["page_number"],"route":code,"selected_backend":chosen,
                          "reason":explanation,"enhanced_risk_satisfied":satisfied})
        pages.append(best)
    reports["S3"] = {**summarize(pages,equations,config),"seconds":time.perf_counter()-started,
                     "calls":len(call_runs),"pages_by_selected_backend":dict(Counter(d["selected_backend"] for d in decisions)),
                     "decisions":decisions,"call_runs":call_runs,"cache_hit":False}
    complete = all(n in papers for n in ("S0","S1","S2")) and all(
        r.get("status") in {"success","page_subset"} for r in call_runs)
    direct = {}
    if complete:
        assert len({runs[x]["parsed_input_sha256"] for x in ("S0","S1","S2")})==1
        for heavy in ("S1","S2"):
            direct[heavy] = 1-reports["S3"]["seconds"]/reports[heavy]["seconds"]
    controls = {key:sum(item.get("page_number")==low for item in value["equations"])
                for key,value in papers.items() if key!="S0"}
    result = {"status":"complete" if complete else "partial","version_id":version,"scope":selected,
              "control_page":low,"risk_page":high,"seed":seed,"timing":"cold_parser_children_sequential",
              "strategies":reports,"relative_wall_time_saving":direct,"control_formula_candidates":controls,
              "human_accuracy":"pending","gpu_peak_mib":None,"runs":runs}
    write_json(path,result)
    return result


def compare_scope(corpus, scope, config, attempts):
    """Compare cached verified results on a preregistered physical-page sample."""
    from .adaptive_parser import assess, specialized_page_index
    from .parser_runner import read_paper
    from .storage import local_path

    groups = {"S0":"pymupdf","S1":"docling","S2":"mineru","S3":"adaptive"}
    requested = {(version,n) for version,item in scope.items() for n in item["pages"]}
    if not requested or any(type(n) is not int or n<1 for _,n in requested):
        raise ValueError("Benchmark requires a finite physical-page scope")
    controls = {(version,item["control"]) for version,item in scope.items() if item["control"]}
    indexed = {group:{} for group in groups}
    runs, fast_docs = find_results(corpus,corpus,scope)
    source_hashes, page_cache = {}, {}
    for version in scope:
        _,_,checksum = read_paper(corpus,version)
        source_hashes[version] = checksum
        primary = fast_docs.get(("pymupdf",version),{})
        page_cache[version] = specialized_page_index((corpus,),version,checksum)
        for page in primary.get("pages",[]):
            loc = version,page["page_number"]
            if loc in requested:
                indexed["S0"][loc] = page,0
        for group in ("S1","S2"):
            for n in scope[version]["pages"]:
                candidate = page_cache[version].get((groups[group],n))
                if candidate:
                    _,(run,doc),_ = candidate
                    page = next(p for p in doc["pages"] if p["page_number"]==n)
                    count = sum(item["page_number"]==n for item in doc["equations"])
                    indexed[group][(version,n)] = page,count,run.get("resources") or {}
    plan = [{"version_id":version,"primary_topic":"qsv" if version==PAPERS[0] else "benchmark"} for version in scope]
    started = time.perf_counter()
    corpus_records, _, decisions = assess(corpus,plan,"standard",config)
    warm_seconds = time.perf_counter() - started
    routed = {(item["version_id"],item["page_number"]):item for item in decisions if (item["version_id"],item["page_number"]) in requested}
    for loc, item in routed.items():
        selected_group = next(group for group in ("S0","S1","S2") if groups[group]==item["selected_backend"])
        if loc in indexed[selected_group]:
            page = indexed[selected_group][loc][0]
            count = sum(c["version_id"]==loc[0] and c["page_number"]==loc[1]
                        for c in corpus_records["equation_candidates.jsonl"])
            indexed["S3"][loc] = page,count

    def stats(values, subset):
        effective = sorted(values.keys() & subset)
        result = summarize([values[key][0] for key in effective],sum(values[key][1] for key in effective),config)
        result.update({"requested_pages":len(subset),"page_success_rate":len(effective)/len(subset) if subset else None,
                       "missing":[list(loc) for loc in sorted(subset - values.keys())]})
        return result

    shared = set.intersection(*(set(value) for value in indexed.values()))
    output = {}
    for group, backend in groups.items():
        device_samples = [item[2] for item in indexed[group].values() if len(item) == 3
                          and item[2].get("cuda_allocations_observed")]
        peaks = [sample["peak_cuda_allocated_bytes"] / 2**20 for sample in device_samples
                 if sample.get("peak_cuda_allocated_bytes") is not None]
        output[group] = {"parser_name":backend,"full_scope":stats(indexed[group],requested),
                         "paired_scope":stats(indexed[group],shared),
                         "pages_with_cuda_allocation_evidence":len(device_samples),
                         "gpu_peak_mib":max(peaks, default=None)}
    output["S3"]["cached_assessment_wall_seconds_full_baseline"] = warm_seconds
    per_run = []
    for item in [r for r in runs if r["backend"]=="pymupdf"] + attempts:
        fields = ("backend","version_id","status","mode","pdf_sha256","requested_pages","processed_pages",
                  "key","elapsed_seconds","resources","native_metrics","cache_hit","error")
        entry = {name:item.get(name) for name in fields}
        if item.get("cache_path"):
            path = local_path(corpus,item["cache_path"])
            if path.is_dir():
                entry["artifact_bytes"] = sum(file.stat().st_size for file in path.rglob("*") if file.is_file())
        pages = item.get("processed_pages",[])
        seconds = item.get("elapsed_seconds")
        entry["seconds_per_processed_page"] = seconds/len(pages) if pages and seconds is not None else None
        per_run.append(entry)
    controls_out = [{"version_id":key[0],"page_number":key[1],
                     "docling_equation_candidates":indexed["S1"].get(key,(None,None))[1],
                     "mineru_equation_candidates":indexed["S2"].get(key,(None,None))[1],
                     "human_review":"pending"} for key in sorted(controls)]
    return {
        "status":"complete_automatic" if shared==requested else "partial_coverage",
        "scope":scope,"source_pdf_sha256":source_hashes,"common_scope":[list(x) for x in sorted(shared)],
        "strategies":output,"controls":controls_out,"per_run":per_run,
        "routing":[{"version_id":key[0],"page_number":key[1],"route":r["route"],
                    "selected_backend":r["selected_backend"],
                    "enhancement_state":r["enhancement_state"]} for key,r in sorted(routed.items())],
        "paired_cold_savings":None,
        "timing_note":"Full-document parser times and cached adaptive assessment are not paired cold trials.",
        "human_metrics":{key:"pending" for key in ("formula_accuracy","condition_recall","location_accuracy",
                                                    "routing_false_negative_rate","routing_false_positive_rate")},
    }
