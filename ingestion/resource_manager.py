"""Local resource probes and budget-aware downloader transport."""
from contextlib import contextmanager
from pathlib import Path
import platform
import shutil
import subprocess

from .downloader import DownloadError
from .repository import corpus_lock

GIB = 1024 ** 3


def resources(path):
    ram = None
    try:
        ram = next(int(line.split()[1])*1024 for line in Path("/proc/meminfo").read_text().splitlines()
                   if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        try:
            import psutil
            ram = int(psutil.virtual_memory().available)
        except (ImportError, RuntimeError):
            pass
    gpu = []
    if shutil.which("nvidia-smi"):
        try:
            query = subprocess.run(
                ["nvidia-smi","--query-gpu=name,memory.total,memory.free","--format=csv,noheader,nounits"],
                capture_output=True,text=True,check=True,timeout=8)
            for line in query.stdout.splitlines():
                name,total,free = (part.strip() for part in line.rsplit(",",2))
                gpu.append({"name":name,"total_mib":int(total),"free_mib":int(free)})
        except (OSError,ValueError,subprocess.SubprocessError):
            pass
    ollama = None
    if shutil.which("ollama"):
        try:
            summary = subprocess.run(["ollama","ps"],capture_output=True,text=True,check=True,timeout=4)
            ollama = max(0,len(summary.stdout.splitlines())-1)
        except (OSError, subprocess.SubprocessError):
            pass
    return {"platform":platform.system(),"free_disk_bytes":shutil.disk_usage(path).free,
            "available_memory_bytes":ram,"visible_gpu":gpu,"ollama_model_count":ollama,
            "python":platform.python_version(),"specialized_backend_devices":["cpu","cuda","auto"]}


def check_workspace(path, target, *, probe=resources):
    state = probe(path)
    required = (20 if target>=100 else 2)*GIB
    if state["free_disk_bytes"] < required:
        raise RuntimeError(f"Available disk is below the required {required//GIB} GiB for target {target}")
    return state


@contextmanager
def gpu_slot(root, minimum_mib, *, probe=resources):
    """Preflight lock for deployments using an independently configured CUDA backend."""
    with corpus_lock(root / "gpu"):
        state = probe(root)
        if not state["visible_gpu"] or max(g["free_mib"] for g in state["visible_gpu"])<minimum_mib:
            raise RuntimeError("Insufficient observable GPU memory")
        if state["ollama_model_count"]:
            raise RuntimeError("Ollama has resident models; choose a non-conflicting window")
        yield state


class BudgetResponse:
    def __init__(self,response,queue,cap,progress=None):
        self.response,self.queue,self.cap = response,queue,cap
        self.progress = progress
        self.headers,self.status_code = response.headers,response.status_code

    def iter_bytes(self,chunk_size=65536):
        for chunk in self.response.iter_bytes(chunk_size=min(16384,chunk_size)):
            if not self.queue.debit("pdf_payload_bytes",len(chunk),self.cap):
                raise DownloadError("TrafficBudget","PDF payload budget exhausted",stop=True)
            if self.progress:
                self.progress()
            yield chunk


class BudgetHTTP:
    """Keep actual payload allowance independent of per-file limits and retries."""
    def __init__(self,client,queue,cap):
        self.client,self.queue,self.cap = client,queue,cap
        self.progress = None

    @contextmanager
    def stream(self,*args,**kwargs):
        with self.client.stream(*args,**kwargs) as response:
            if response.status_code==200:
                length = response.headers.get("Content-Length","")
                if length.isdigit() and int(length)>self.cap-self.queue.used("pdf_payload_bytes"):
                    raise DownloadError("TrafficBudget","Content-Length exceeds the remaining budget",stop=True)
            yield BudgetResponse(response,self.queue,self.cap,self.progress)
