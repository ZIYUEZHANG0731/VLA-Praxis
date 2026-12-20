"""Manage the child processes owned by one local collection job."""

import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time
import urllib.request

import sys

import dev_rpc as common
from g5_capacity import WORK
from agent_components import record

__all__ = ["record"]

RUN = Path(__file__).resolve().parent

R = Path(os.environ.get("PRAXIS_RPENT", WORK / "src/RPent_g3")).resolve()
RUNTIME = Path(os.environ.get("PRAXIS_ROBOT_PYTHON", sys.executable))
API = Path(os.environ.get("PRAXIS_AGENT_PYTHON", sys.executable))
MODEL = "Qwen/Qwen3.6-27B"
SHUTDOWN = threading.Event()
OWN_LOCK = threading.Lock()
OWN = {}
EVENTS = []
CROSS = []


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return (
        [json.loads(line) for line in path.read_text().splitlines() if line]
        if path.is_file()
        else []
    )


def write(path, value):
    common.write(path, value)


def nvidia(kind, fields):
    return subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"],
        text=True,
        timeout=7,
    ).splitlines()


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def setup_env(gpu, case=None):
    # The simulator, policy and planner use local assets. Pass only runtime settings.
    allowed = (
        "HOME",
        "PATH",
        "LANG",
        "LC_ALL",
        "LD_LIBRARY_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "MUJOCO_GL",
        "PYOPENGL_PLATFORM",
        "PYTHONPATH",
        "LIBERO_CONFIG_PATH",
        "OPENPI_DATA_HOME",
        "PRAXIS_RUN",
        "PRAXIS_RUNTIME",
        "PRAXIS_LIBERO",
        "PRAXIS_MODELS",
        "PRAXIS_DATA",
        "G5_FULL_PHYSICS_TRACE",
    )
    e = {key: os.environ[key] for key in allowed if key in os.environ}
    for name in (
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "TORCH_HOME",
        "TRITON_CACHE_DIR",
        "VLLM_CACHE_ROOT",
        "FLASHINFER_WORKSPACE_BASE",
        "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR",
        "CUDA_CACHE_PATH",
        "TMPDIR",
        "MPLCONFIGDIR",
        "MESA_SHADER_CACHE_DIR",
        "NUMBA_CACHE_DIR",
        "__GL_SHADER_DISK_CACHE_PATH",
    ):
        path = (WORK / "cache" / "cache") / name.lower()
        path.mkdir(parents=True, exist_ok=True)
        e[name] = str(path)
    e.update(
        CUDA_VISIBLE_DEVICES="" if gpu is None else str(gpu),
        VLA_ALLOWED_PHYSICAL_GPUS="0,1,2,3",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        PYTHONPATH=os.pathsep.join((str(RUN), str(R), e.get("PYTHONPATH", ""))).rstrip(os.pathsep),
        RPENT_REPO_ROOT=str(R),
        LIBERO_TYPE="pro",
        VLA_LIBERO_MP_START_METHOD="spawn",
    )
    # Child services start in a per-episode directory. Resolve roots before changing cwd.
    for key in ("PRAXIS_RUNTIME", "PRAXIS_RUN", "PRAXIS_MODELS", "PRAXIS_DATA", "PRAXIS_LIBERO"):
        if e.get(key):
            e[key] = str(Path(e[key]).resolve())
    if case is not None:
        e["G5_CASE"] = str(case.resolve())
    if gpu is not None:
        e["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    return e


def require_loopback():
    if {name for _, name in socket.if_nameindex()} != {"lo"}:
        raise RuntimeError("Run the collector inside a loopback-only Linux environment")


def spawn(command, gpu, path, e):
    require_loopback()
    if SHUTDOWN.is_set():
        raise RuntimeError(EVENTS)
    with path.open("xb") as stream:
        p = subprocess.Popen(
            command,
            env=e,
            cwd=path.parent,
            stdout=stream,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    with OWN_LOCK:
        OWN[p.pid] = (p, gpu)
    return p


def stop(p):
    if p is None:
        return
    with OWN_LOCK:
        if OWN.get(p.pid, (None,))[0] is not p:
            return
        if p.poll() is not None:
            OWN.pop(p.pid, None)
            return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        p.wait(timeout=18)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait(timeout=12)
    with OWN_LOCK:
        OWN.pop(p.pid, None)


def wait_http(p, port_, vllm=False):
    ready = time.monotonic() + (900 if vllm else 350)
    while time.monotonic() < ready:
        if SHUTDOWN.is_set() or p.poll() is not None:
            raise RuntimeError(f"Service stopped during startup with {p.poll()}")
        try:
            if vllm:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{port_}/health", timeout=2
                ) as response:
                    if response.status == 200:
                        return
            else:
                with socket.create_connection(("127.0.0.1", port_), timeout=1):
                    return
        except OSError:
            pass
        time.sleep(1)
    raise TimeoutError("Loopback service readiness deadline")


def wait_client(p, deadline_secs=4200):
    until = time.monotonic() + deadline_secs
    while p.poll() is None and not SHUTDOWN.is_set():
        if time.monotonic() >= until:
            raise TimeoutError("Agent process deadline")
        time.sleep(1)
    if SHUTDOWN.is_set():
        raise RuntimeError(EVENTS)
    return p.wait()
