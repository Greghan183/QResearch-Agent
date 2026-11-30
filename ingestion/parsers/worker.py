"""Entry point for optional pre-provisioned parser interpreters."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time


def block_external_io(event, _args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname",
                 "socket.gethostbyaddr", "socket.sendto", "subprocess.Popen",
                 "os.system", "os.exec", "os.posix_spawn", "os.spawn"}:
        raise PermissionError(f"Offline parser blocked {event}")


def probe_torch(device):
    result = {"torch": None, "cuda": None, "kernel_smoke": False}
    try:
        import torch

        result.update(torch=str(torch.__version__), cuda=torch.version.cuda,
                      cuda_available=bool(torch.cuda.is_available()))
        if device == "cpu":
            return result
        if not result["cuda_available"]:
            result["reason"] = "PyTorch CUDA is unavailable in this backend environment"
            return result
        result.update(gpu_name=torch.cuda.get_device_name(0),
                      capability=list(torch.cuda.get_device_capability(0)),
                      supported_arches=torch.cuda.get_arch_list())
        tensor = torch.ones(4, device="cuda:0") * 2
        torch.cuda.synchronize(0)
        result["kernel_smoke"] = tensor[0].item() == 2
    except (ImportError, OSError, RuntimeError) as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


def docling(pdf, out, models, cfg):
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions(
        artifacts_path=models, accelerator_options=AcceleratorOptions(
            device=AcceleratorDevice.CUDA if cfg["device"] == "cuda" else AcceleratorDevice.CPU,
            num_threads=cfg["threads"]),
        do_ocr=False, do_formula_enrichment=cfg["formula"], do_table_structure=cfg["table"],
        enable_remote_services=False, allow_external_plugins=False,
    )
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    result = converter.convert(pdf, raises_on_error=True)
    (out/"docling.json").write_text(
        json.dumps(result.document.export_to_dict(), ensure_ascii=False), encoding="utf-8")


def mineru(pdf, out, models, cfg):
    config_path = out/"mineru-local.json"
    config_path.write_text(json.dumps({"model": {"base_dir": str(models), "source": "local",
                                                 "small_backend": "torch"}}), encoding="utf-8")
    os.environ["MINERU_CONFIG"] = str(config_path)
    os.environ["MINERU_HOME"] = str(out/"mineru-runtime")
    from mineru.parser import parse
    from mineru.render.content_list import render_content_list

    result = parse(pdf, tier="basic", ocr_mode="auto", image_analysis=False)
    content = render_content_list(result.middle_json)
    (out/"mineru-native.json").write_text(result.to_json(), encoding="utf-8")
    (out/"mineru_content_list.json").write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")
    pages = [{"page_idx": page.page_idx, "normalized_page_frame": True}
             for page in result.pages if page.blocks]
    (out/"mineru_middle.json").write_text(json.dumps({"pdf_info": pages}), encoding="utf-8")


def run_parser(backend, pdf, out, models, cfg):
    device = cfg["device"]
    stats = {"device": device, "peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None,
             "cuda_allocations_observed": False}
    if device == "cuda":
        import torch

        torch.cuda.synchronize(0)
        torch.cuda.reset_peak_memory_stats(0)
        initial = torch.cuda.memory_allocated(0)
    started = time.perf_counter()
    {"docling": docling, "mineru": mineru}[backend](pdf, out, models, cfg)
    if device == "cuda":
        torch.cuda.synchronize(0)
        peak = torch.cuda.max_memory_allocated(0)
        stats.update(peak_cuda_allocated_bytes=peak,
                     peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(0),
                     cuda_allocations_observed=peak > initial)
    stats["worker_elapsed_seconds"] = time.perf_counter()-started
    (out/"resources.json").write_text(json.dumps(stats),encoding="utf-8")


if __name__ == "__main__":
    action, backend, *rest = sys.argv[1:]
    sys.addaudithook(block_external_io)
    if action == "version":
        print(version(backend))
    elif action == "probe":
        print(json.dumps(probe_torch(rest[0])))
    elif action == "parse":
        pdf, out, models, options = rest
        run_parser(backend, Path(pdf), Path(out), Path(models), json.loads(options))
