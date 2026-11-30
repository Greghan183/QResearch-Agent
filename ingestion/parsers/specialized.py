"""Map Docling and MinerU native results into physical-page evidence."""
from collections import defaultdict
from functools import cached_property, lru_cache
import json
import os
from pathlib import Path
from contextlib import nullcontext
import subprocess
from tempfile import gettempdir

from ..resource_manager import gpu_slot
from ..storage import digest
from .base import BackendError, BackendInfo
from .schema import fingerprint, make_block, make_page, make_paper, valid_box

WORKER = Path(__file__).with_name("worker.py")
LABELS = {"section_header": "heading", "title": "heading", "formula": "equation",
          "equation": "equation", "interline_equation": "equation",
          "picture": "figure", "image": "figure", "table": "table", "caption": "caption"}


def equation(block, latex, backend):
    return {**{name: block[name] for name in ("page_number", "bbox", "block_id", "source_reference")},
            "latex": latex, "latex_source": f"{backend}_native" if latex else None}


def docling_records(native, dimensions, requested, key):
    native_pages = {int(number) for number in native["pages"]}
    if any(not 1 <= number <= len(requested) for number in native_pages):
        raise BackendError("Docling reported an unexpected input page")
    blocks, equations = defaultdict(list), []
    items = {item["self_ref"]: item for kind in ("texts", "tables", "pictures", "groups")
             for item in native.get(kind, [])}
    def ordered(refs, parents=()):
        for reference in refs:
            ref = reference["$ref"]
            if ref in parents or ref not in items:
                raise BackendError("Invalid Docling document reading-order reference")
            item = items[ref]
            if "prov" in item:
                yield item
            yield from ordered(item.get("children", []), (*parents, ref))
    for item in ordered(native["body"].get("children", [])):
        provenance = item.get("prov", [])
        kind = LABELS.get(item.get("label"), "text")
        text = (item.get("text") or "").strip()
        for i, prov in enumerate(provenance):
            page_no = prov["page_no"]
            if page_no not in native_pages:
                continue
            number = requested[page_no-1]
            width, height, rotation = dimensions[number-1]
            size = native["pages"][str(page_no)].get("size") or {}
            bbox = prov.get("bbox") or {}
            box = None
            origin = bbox.get("coord_origin")
            if not rotation and abs(size.get("width", -999)-width) < 1 and abs(size.get("height", -999)-height) < 1:
                if origin == "BOTTOMLEFT":
                    box = valid_box([bbox["l"], height-bbox["t"], bbox["r"], height-bbox["b"]], width, height)
                elif origin == "TOPLEFT":
                    box = valid_box([bbox["l"], bbox["t"], bbox["r"], bbox["b"]], width, height)
            charspan = prov.get("charspan")
            part = text
            if len(provenance) > 1:
                part = text[charspan[0]:charspan[1]].strip() if (
                    isinstance(charspan, list) and len(charspan) == 2
                    and all(type(n) is int for n in charspan) and 0 <= charspan[0] < charspan[1] <= len(text)
                ) else ""
            block = make_block(key, number, len(blocks[number]), kind, part or None, box,
                               {"native_ref": item["self_ref"], "provenance_index": i,
                                "native_page": page_no})
            blocks[number].append(block)
            if kind == "equation":
                equations.append(equation(block, part if key["formula_enabled"] and part else None, "docling"))
    return blocks, equations, {requested[n-1] for n in native_pages}


def mineru_records(content, middle, dimensions, requested, key):
    native_pages = {page["page_idx"]: page for page in middle["pdf_info"]}
    if any(type(n) is not int or not 0 <= n < len(requested) for n in native_pages):
        raise BackendError("MinerU reported an unexpected input page")
    blocks, equations = defaultdict(list), []
    for index, item in enumerate(content):
        page_idx = item.get("page_idx")
        if page_idx not in native_pages:
            continue
        number = requested[page_idx]
        width, height, rotation = dimensions[number-1]
        kind = LABELS.get(item.get("type"), "text")
        text = item.get("text")
        text = text.strip() if isinstance(text, str) else None
        box = valid_box(item.get("bbox"), 1000, 1000)
        size = native_pages[page_idx].get("page_size")
        agrees = (isinstance(size, list) and len(size) == 2
                  and abs(size[0]-width) <= 1 and abs(size[1]-height) <= 1)
        agrees = agrees or native_pages[page_idx].get("normalized_page_frame") is True
        physical = ([v * bound / 1000 for v, bound in zip(box, (width, height, width, height))]
                    if box and agrees and not rotation else None)
        block = make_block(key, number, len(blocks[number]), kind, text, physical,
                           {"content_list_index": index, "native_page_index": page_idx})
        blocks[number].append(block)
        if kind == "equation":
            latex = item.get("latex") or text
            latex = latex if key["formula_enabled"] and isinstance(latex, str) and latex.strip() else None
            equations.append(equation(block, latex, "mineru"))
    return blocks, equations, {requested[n] for n in native_pages}


class SpecializedParser:
    def __init__(self, name, version, interpreter, assets):
        self.name = name
        self.required_version = version
        self.interpreter = Path(interpreter).resolve() if interpreter else None
        self.assets = Path(assets).resolve() if assets else None

    @lru_cache(maxsize=12)
    def info(self, device="cpu"):
        available, version, models, reason = self._environment
        if version != self.required_version:
            return BackendInfo(False, version, models, reason, None)
        try:
            probe = subprocess.run(
                [str(self.interpreter), "-IB", str(WORKER), "probe", self.name, device],
                env=self.environment(device), capture_output=True, encoding="utf-8",
                timeout=35, check=True,
            )
            runtime = json.loads(probe.stdout)
            resolved = "cuda" if device != "cpu" and runtime["kernel_smoke"] else "cpu"
            if not available:
                return BackendInfo(False, version, models, reason, None, runtime)
            if runtime["torch"] is None:
                return BackendInfo(False, version, models, runtime["reason"], None, runtime)
            if device == "cuda" and resolved != "cuda":
                return BackendInfo(False, version, models, runtime.get("reason") or "CUDA probe failed",
                                   None, runtime)
            return BackendInfo(True, version, models, None, resolved, runtime)
        except (OSError, ValueError, subprocess.SubprocessError):
            return BackendInfo(False, version, models, "Backend PyTorch probe failed", None)

    @cached_property
    def _environment(self):
        if not self.interpreter or not self.interpreter.is_file():
            return False, None, None, "Configure an explicit local backend Python"
        version = None
        try:
            response = subprocess.run(
                [str(self.interpreter), "-IB", str(WORKER), "version", self.name],
                capture_output=True, encoding="utf-8", timeout=12, check=True,
            )
            version = response.stdout.strip()
            if version != self.required_version:
                return False, version, None, f"Expected {self.name} {self.required_version}"
            if not self.assets or not self.assets.is_dir():
                return False, version, None, "Configure pre-provisioned model assets"
            inventory = [(p.relative_to(self.assets).as_posix(), digest(p)) for p in sorted(self.assets.rglob("*"))
                         if p.is_file() and not p.is_symlink()]
            if not inventory:
                return False, version, None, "No local model files found"
            return True, version, fingerprint(inventory), None
        except (OSError, subprocess.SubprocessError):
            return False, version, None, f"{self.name} package or assets unavailable"

    def environment(self, device):
        env = {k: v for k, v in os.environ.items()
               if not any(word in k.upper() for word in ("TOKEN", "API_KEY", "SECRET", "PASSWORD", "PROXY"))
               and not k.upper().startswith(("MINERU_", "DOCLING_"))}
        env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                    "DO_NOT_TRACK": "1", "OTEL_SDK_DISABLED": "true",
                    "MINERU_MODEL_SOURCE": "local"})
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def parse(self, pdf, output, options, paper, key, dimensions, requested):
        device = key["device"]
        config = {"threads": options.threads, "formula": options.formula,
                  "table": options.table_structure, "device": device}
        env = self.environment(device)
        env["MINERU_DEVICE_MODE"] = device
        env["OMP_NUM_THREADS"] = str(options.threads)
        slot = gpu_slot(Path(gettempdir())/"qresearch-shared", 1) if device == "cuda" else nullcontext()
        with slot, (output/"worker.log").open("wb") as logs:
            try:
                subprocess.run([str(self.interpreter), "-IB", str(WORKER), "parse", self.name,
                                str(pdf), str(output), str(self.assets), json.dumps(config)],
                               cwd=output, env=env, stdout=logs, stderr=subprocess.STDOUT,
                               timeout=options.timeout, check=True)
            except subprocess.TimeoutExpired as exc:
                raise BackendError(f"{self.name} worker timed out") from exc
            except subprocess.CalledProcessError as exc:
                raise BackendError(f"{self.name} worker exited with code {exc.returncode}") from exc
        def load(path):
            return json.loads(path.read_text(encoding="utf-8"))
        if self.name == "docling":
            blocks, equations, covered = docling_records(load(output/"docling.json"), dimensions, requested, key)
        else:
            contents = list(output.rglob("*_content_list.json"))
            middles = list(output.rglob("*_middle.json"))
            if len(contents) != 1 or len(middles) != 1:
                raise BackendError("MinerU did not return one content list and page inventory")
            blocks, equations, covered = mineru_records(load(contents[0]), load(middles[0]),
                                                        dimensions, requested, key)
        pages = [make_page(n, dimensions, blocks[n], [] if any(b["text"] for b in blocks[n])
                           else ["empty_text"]) for n in sorted(covered)]
        return make_paper(key, dimensions, requested, pages, equations)
