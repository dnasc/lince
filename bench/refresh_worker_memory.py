"""Measure mapped Rust worker memory before and after an incremental artefact refresh on macOS."""

from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from load_test import annotate
from worker_scale import WorkerMemoryError, listen_port, require_shared_index, run_server

from lince.artefacts.refresh import RefreshTarget, refresh_rows
from lince.corpus.aida import read_aida
from lince.kb.adapters import WIKIDATA
from lince.kb.store import KnowledgeBase
from lince.serving.api import app_from_env


class RusageInfoV0(ctypes.Structure):
    # Darwin <sys/resource.h>, RUSAGE_INFO_V0. The kernel writes the entire struct.
    _fields_ = [
        ("uuid", ctypes.c_uint8 * 16),
        ("user_time", ctypes.c_uint64),
        ("system_time", ctypes.c_uint64),
        ("pkg_idle_wkups", ctypes.c_uint64),
        ("interrupt_wkups", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("wired_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("phys_footprint", ctypes.c_uint64),
        ("proc_start_abstime", ctypes.c_uint64),
        ("proc_exit_abstime", ctypes.c_uint64),
    ]


def worker_memory(pid: int) -> dict:
    usage = RusageInfoV0()
    proc_pid_rusage = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True).proc_pid_rusage
    proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    proc_pid_rusage.restype = ctypes.c_int
    if proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        error = ctypes.get_errno()
        raise OSError(error, f"worker {pid}: {os.strerror(error)}")
    return {
        "pid": pid,
        "rss_bytes": usage.resident_size,
        "physical_footprint_bytes": usage.phys_footprint,
        "start_abstime": usage.proc_start_abstime,
    }


def app():
    instance = app_from_env()

    @instance.middleware("http")
    async def worker_identity(request, call_next):
        response = await call_next(request)
        response.headers["X-Lince-Bench-Worker"] = str(os.getpid())
        return response

    return instance


def clone(source: Path, target: Path) -> None:
    subprocess.run(["/bin/cp", "-cRL", str(source), str(target)], check=True, timeout=120)  # noqa: S603


# Card settings that name an artefact directory, and where the scratch copy goes. The refresh
# writes into these copies, so the workers must read the same ones.
ARTEFACTS = {
    "dense_path": "dense",
    "kge_path": "kge",
    "gnn_path": "gnn",
    "type_path": "types",
    "tcoh_path": "types",
    "team_path": "team",
    "graph_dir": "graph",
}


def prepare_scratch(kb: Path, card: Path, root: Path) -> Path:
    scratch_kb = root / kb.name
    clone(kb, scratch_kb)
    for suffix in (".index", ".csr"):
        clone(Path(f"{kb}{suffix}"), Path(f"{scratch_kb}{suffix}"))
    scratch_card = root / card.name
    clone(card.with_suffix(""), scratch_card.with_suffix(""))
    data = json.loads(card.read_text())
    data["settings"].pop("model_path", None)  # serving_settings uses the file next to the card
    cloned: dict[Path, Path] = {}
    for key, value in data["settings"].items():
        if key.endswith("_dir") and value and not Path(value).exists():
            continue  # a default directory the card's graph_extra does not read
        if not value or not (key.endswith(("_path", "_dir")) or key in ARTEFACTS):
            continue
        source = Path(value).resolve(strict=True)
        if key in ARTEFACTS:
            target = cloned.get(source, root / ARTEFACTS[key])
            if source not in cloned:
                clone(source, target)
                cloned[source] = target
            source = target
        elif key == "prune_model_path":
            target = root / "prune" / source.name
            target.parent.mkdir()
            clone(source, target)
            sidecar = Path(f"{source}.json")
            if sidecar.is_file():
                clone(sidecar, Path(f"{target}.json"))
            source = target
        data["settings"][key] = str(source)
    scratch_card.write_text(json.dumps(data))
    return scratch_card


def select_description(source: Path, scratch: Path, entity: str) -> None:
    dataset = ds.dataset(source, format="parquet")
    key = "uri" if "uri" in dataset.schema.names else "qid"
    value = entity if key == "uri" else entity.rsplit("/", 1)[-1]
    match = dataset.to_table(columns=["text"], filter=ds.field(key) == value)
    pq.write_table(
        match.append_column("uri", pa.array([entity] * len(match), type=pa.string())), scratch
    )


def refresh(kb_path: Path, root: Path, descriptions: Path, entity: str) -> dict:
    delta = root / "refresh.nt"
    delta.write_text(
        f'<{entity}> <http://www.w3.org/2004/02/skos/core#altLabel> "Lince benchmark alias zz95673"@en .\n'
    )
    # Fine types stay out: the refresh empties the touched rows of the script-built index (#144).
    target = RefreshTarget(
        root / "dense",
        root / "kge",
        root / "gnn",
        root / "graph",
        root / "no-fine-types",
        descriptions,
        fine_type_hops=0,
        team=root / "team" if (root / "team").is_dir() else None,
    )
    with closing(KnowledgeBase(kb_path, WIKIDATA, read_only=False)) as kb:
        if entity not in kb.ids([entity]):
            raise ValueError(
                f"{entity} must already exist to refresh without growing vector arrays"
            )
        result = kb.apply_delta([delta], refresher=lambda *args: refresh_rows(target, *args))
    details = result["refresh"]
    if "dense" not in details or "kge" not in details or not details["dense"]["rows"]:
        raise RuntimeError(f"the refresh did not publish the expected artefact patch: {details}")
    return result


def batch(client: httpx.Client, url: str, texts: list[str], version: int) -> tuple[int, list]:
    response = client.post(
        f"{url}/disambiguate/batch", json={"documents": [{"text": text} for text in texts]}
    )
    response.raise_for_status()
    data = response.json()
    if data["kb_version"] != version or len(data["results"]) != len(texts):
        raise RuntimeError(f"batch did not use all documents at KB version {version}")
    ordered = []
    for i, item in enumerate(data["results"]):
        if item["id"] != str(i) or "error" in item or item["kb_version"] != version:
            raise RuntimeError(f"invalid batch result for document {i}: {item}")
        ordered.append([e["disambiguatedURL"] for e in item["entities"]])
    return int(response.headers["X-Lince-Bench-Worker"]), ordered


def observe_workers(
    urls: list[str], texts: list[str], version: int, rows: list, concurrent: bool = False
) -> str:
    """One batch per worker; ``concurrent`` sends them at once, as a delta makes every worker rebuild."""
    with httpx.Client(timeout=300) as client:
        if concurrent:
            with ThreadPoolExecutor(len(urls)) as pool:
                answers = list(pool.map(lambda url: batch(client, url, texts, version), urls))
        else:
            answers = [batch(client, url, texts, version) for url in urls]
    reference = None
    pids = set()
    for pid, ordered in answers:
        if reference is not None and ordered != reference:
            raise RuntimeError("workers returned different URIs for the same KB version")
        reference = ordered
        if pid in pids:
            raise RuntimeError(f"worker {pid} answered on more than one port")
        pids.add(pid)
    rows[:] = [worker_memory(pid) for pid, _ in answers]
    return hashlib.sha256(json.dumps(reference).encode()).hexdigest()


@contextmanager
def peak_footprint(pids: list[int], out: dict, every: float = 0.2):
    """Highest physical footprint per worker and of their sum while the block runs."""
    done = threading.Event()
    per = dict.fromkeys(pids, 0)
    total = 0

    def sample() -> None:
        nonlocal total
        while True:
            now = [worker_memory(pid)["physical_footprint_bytes"] for pid in pids]
            for pid, value in zip(pids, now, strict=True):
                per[pid] = max(per[pid], value)
            total = max(total, sum(now))
            if done.wait(every):
                return

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()
        out.update(peak_footprint_bytes=per, peak_total_footprint_bytes=total)


def serve_group(ports: list[str]) -> int:
    # A shared listener does not guarantee that each worker gets a request.
    workers = []
    stopping = False

    def shutdown(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, shutdown)
    try:
        for port in ports:
            if stopping:
                return 0
            cmd = [
                sys.executable,
                "-m",
                "uvicorn",
                "refresh_worker_memory:app",
                "--app-dir",
                str(Path(__file__).parent),
                "--factory",
                "--port",
                port,
                "--workers",
                "1",
            ]
            workers.append(subprocess.Popen(cmd))  # noqa: S603
        while not stopping:
            for worker in workers:
                code = worker.poll()
                if code is not None:
                    return code or 1
            time.sleep(0.1)
        return 0
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        deadline = time.monotonic() + 10
        for worker in workers:
            try:
                worker.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()


def measure(args, workers: int, texts: list[str], root: Path, row: dict) -> dict:
    card = prepare_scratch(args.kb, args.card, root)
    kb_path = root / args.kb.name
    require_shared_index(kb_path)
    descriptions = root / "descriptions.parquet"
    select_description(args.descriptions, descriptions, args.entity)
    with closing(KnowledgeBase(kb_path, WIKIDATA, read_only=True)) as kb:
        version = kb.fingerprint()["version"]
    ports: set[int] = set()
    while len(ports) < workers:
        ports.add(listen_port())
    cmd = [sys.executable, __file__, "--serve-group", *(str(port) for port in sorted(ports))]
    env = dict(
        os.environ,
        LINCE_KB=str(kb_path),
        LINCE_MODEL_CARD=str(card),
        LINCE_WIKIDATA="1",
        LINCE_PROJECT="",
        LINCE_WRITABLE="0",
        LINCE_MMAP="1",
        LINCE_BATCH_ENGINE="rust",
        LINCE_MODEL_DIR=str(args.model_dir),
        LINCE_PREDICT_THREADS="1",
        LINCE_BATCH_THREADS="1",
        RAYON_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        HF_HUB_OFFLINE="1",
    )
    urls = [f"http://127.0.0.1:{port}" for port in sorted(ports)]

    def run() -> dict:
        before, after = [], []
        row.update(base_version=version, before=before, after=after)
        digest = observe_workers(urls, texts, version, before)
        row["answers_sha256"] = digest
        row["refresh"] = refresh(kb_path, root, descriptions, args.entity)
        new_version = row["refresh"]["version"]
        if new_version != version + 1:
            raise RuntimeError("scratch refresh did not advance the KB version")
        with peak_footprint([r["pid"] for r in before], row):
            # refreshed PageRank and team rows may move answers; all workers must still agree
            row["answers_after_sha256"] = observe_workers(
                urls, texts, new_version, after, concurrent=True
            )
        identities = lambda stage: {(r["pid"], r["start_abstime"]) for r in stage}  # noqa: E731
        if identities(before) != identities(after):
            raise RuntimeError("workers restarted across the refresh")
        return {}

    return run_server(
        workers, cmd, env, args.out.parent / f"refresh-workers-{workers}.log", 20, run, preflight=20
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("kb", "card", "descriptions", "model-dir", "scratch", "lock", "out"):
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--entity", default="http://www.wikidata.org/entity/Q42")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), nargs="+", default=[1, 2, 4])
    args = parser.parse_args()
    if not re.fullmatch(r"https?://www\.wikidata\.org/entity/Q[1-9][0-9]*", args.entity):
        parser.error("--entity must be a Wikidata item URI")
    os.environ["HF_HUB_OFFLINE"] = "1"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    texts = [annotate(doc) for doc in read_aida("testb")[:8]]
    if not texts:
        raise RuntimeError("the benchmark needs AIDA testb documents")
    rows = []
    reference = None
    with args.lock.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for workers in args.workers:
            row = {"workers": workers}
            rows.append(row)
            try:
                with TemporaryDirectory(prefix=f"refresh-{workers}-", dir=args.scratch) as scratch:
                    row.update(measure(args, workers, texts, Path(scratch).resolve(), row))
                digest = row["answers_sha256"], row["answers_after_sha256"]
                if reference is not None and digest != reference:
                    raise RuntimeError("URI answers changed with the worker count")
                reference = digest
            except Exception as exc:
                row["stop"] = str(exc)
                if isinstance(exc, WorkerMemoryError):
                    row.update(
                        threshold_pct=exc.threshold_pct, min_memory_free_pct=exc.observed_pct
                    )
                raise
            finally:
                args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve-group"]:
        sys.exit(serve_group(sys.argv[2:]))
    main()
