"""Speed and accuracy of the Torch port on one device.

    uv run python scripts/bench.py --device cuda [--quick] [--out results.json]

Accuracy: the 200 ms "Peter picked." fixture rendered with the Rust's noise on the device, in
float64 and float32, against the Rust's output (relative max error and SNR).

Speed: every combination of dtype x compile x chunking x batch size x grad, on a moving pose,
in seconds of wall time per second of audio per batch (``s/s``) and per item (``s/item-s``).
Each configuration is warmed up first on a 2-frame render with the same batch size, dtype and
grad mode, so compile time is reported apart. A configuration that fails (OOM, compile error)
is reported and skipped. CHIMERA_COMPILE_MODE picks torch.compile's mode (e.g.
reduce-overhead); run one process per mode, since the compiled step is cached.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import os
import platform
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from chimera_torch.control import DEFAULT_SOURCE
from chimera_torch.geometry import NEUTRAL_START
from chimera_torch.network import CM_H2O
from chimera_torch.synth import PARAM_NAMES, Voice, chimera, default_params, render_blocks

FIXTURE = Path(__file__).parent.parent / "tests" / "fixtures" / "chimera_peter_200ms.json.gz"
CONTROL_RATE = 100.0


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def trace_blocks(doc, dtype, device):
    """The trace's per-block articulators and source settings as ``synth`` parameters."""
    rows = []
    for c in doc["ctrl"]:
        g = c["glottis"]
        rows.append(
            c["artic"]
            + [g["f0"], c["p_lung"] / CM_H2O, g["abduction"] - 0.1 * DEFAULT_SOURCE["breathiness"] ** 2, g["closure"]]
            + [DEFAULT_SOURCE[n] for n in ("breathiness", "tension", "brightness", "roughness")]
        )
    return torch.tensor(rows, dtype=dtype, device=device)[None]


def accuracy(device: str) -> list[dict]:
    with gzip.open(FIXTURE, "rt") as f:
        doc = json.load(f)
    ref = np.asarray(doc["out"])
    rows = []
    for dtype in (torch.float64, torch.float32):
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                r = render_blocks(
                    Voice.build(dtype=dtype, device=device),
                    trace_blocks(doc, dtype, device),
                    doc["header"]["n_out"],
                    start=torch.tensor([NEUTRAL_START], dtype=dtype, device=device),
                    noise="rust",
                )
            sync(device)
            out = r["out"][0].double().cpu().numpy()
            err = np.abs(out - ref).max() / np.abs(ref).max()
            snr = 10 * math.log10(np.sum(ref**2) / max(np.sum((out - ref) ** 2), 1e-300))
            row = dict(dtype=str(dtype), rel_max_err=float(err), snr_db=snr, finite=bool(np.isfinite(out).all()))
        except Exception as e:  # noqa: BLE001
            row = dict(dtype=str(dtype), error=repr(e)[:300])
        row["seconds"] = time.perf_counter() - t0
        print("accuracy", json.dumps(row), flush=True)
        rows.append(row)
    return rows


def moving_params(B: int, frames: int, dtype, device) -> torch.Tensor:
    """A pose that moves: the lips and tongue body swing, the pitch glides, per item a phase."""
    p = default_params(B, frames, dtype=torch.float64)
    t = torch.arange(frames, dtype=torch.float64) / CONTROL_RATE
    ph = torch.linspace(0, 2 * math.pi, B, dtype=torch.float64)[:, None]
    p[..., PARAM_NAMES.index("lipAp")] = 0.5 + 0.45 * torch.sin(2 * math.pi * 3 * t + ph)
    p[..., PARAM_NAMES.index("f0")] = 110 * (1 + 0.2 * torch.sin(2 * math.pi * 1.5 * t + ph))
    return p.to(dtype=dtype, device=device)


def run(device, dtype, compile, chunk_ms, B, grad, seconds):
    frames = max(2, round(seconds * CONTROL_RATE))

    def once(n_frames):
        p = moving_params(B, n_frames, dtype, device).requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            y = chimera(p, seed=0, control_rate=CONTROL_RATE, dtype=dtype, compile=compile, chunk_ms=chunk_ms)
            if grad:
                y.pow(2).mean().backward()
        sync(device)
        ok = bool(torch.isfinite(y).all()) and (not grad or bool(torch.isfinite(p.grad).all()))
        return ok

    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    import torch._dynamo.utils as du

    du.counters.clear()
    t0 = time.perf_counter()
    # a chunked render's batch is B x the chunk count, so it warms up at full length: a 2-frame
    # warmup would leave the timed run to compile for the larger batch
    once(frames if chunk_ms else 2)
    warm = time.perf_counter() - t0
    t0 = time.perf_counter()
    finite = once(frames)
    wall = time.perf_counter() - t0
    audio = frames / CONTROL_RATE
    row = dict(
        dtype=str(dtype).removeprefix("torch."),
        compile=compile,
        chunk_ms=chunk_ms,
        B=B,
        grad=grad,
        audio_s=audio,
        wall_s=round(wall, 2),
        s_per_audio_s=round(wall / audio, 2),
        s_per_item_s=round(wall / audio / B, 4),
        warmup_s=round(warm, 1),
        finite=finite,
    )
    if compile:  # what torch.compile actually did (0 graphs = it ran eager)
        row["dynamo"] = dict(
            graphs=du.counters["stats"].get("unique_graphs", 0),
            breaks=sum(du.counters["graph_break"].values()),
            recompile_limit=sum(v for k, v in du.counters["frames"].items() if "limit" in k),
        )
    if device.startswith("cuda"):
        row["peak_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seconds", type=float, default=0.2, help="audio per render")
    ap.add_argument("--batches", default="1,16,64,256")
    ap.add_argument("--dtypes", default="float32,float64")
    ap.add_argument("--compile", default="0,1")
    ap.add_argument("--chunk-ms", default="none,50")
    ap.add_argument("--grad", default="0,1")
    ap.add_argument("--quick", action="store_true", help="B=1,16; float32; 0.1 s")
    ap.add_argument("--skip-accuracy", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.quick:
        a.batches, a.dtypes, a.seconds = "1,16", "float32", 0.1

    info = dict(
        torch=torch.__version__,
        device=a.device,
        gpu=torch.cuda.get_device_name() if a.device.startswith("cuda") else None,
        cpu=platform.processor() or platform.machine(),
        threads=torch.get_num_threads(),
        compile_mode=os.environ.get("CHIMERA_COMPILE_MODE") or "default",
    )
    print("info", json.dumps(info), flush=True)
    res = dict(info=info, accuracy=[] if a.skip_accuracy else accuracy(a.device), speed=[])

    dtypes = [getattr(torch, d) for d in a.dtypes.split(",")]
    compiles = [c == "1" for c in a.compile.split(",")]
    chunks = [None if c == "none" else float(c) for c in a.chunk_ms.split(",")]
    batches = [int(b) for b in a.batches.split(",")]
    grads = [g == "1" for g in a.grad.split(",")]
    for dtype, comp, chunk, grad, B in itertools.product(dtypes, compiles, chunks, grads, batches):
        try:
            row = run(a.device, dtype, comp, chunk, B, grad, a.seconds)
        except Exception as e:  # noqa: BLE001
            row = dict(dtype=str(dtype), compile=comp, chunk_ms=chunk, B=B, grad=grad, error=repr(e)[:300])
            traceback.print_exc()
            if a.device.startswith("cuda"):
                torch.cuda.empty_cache()
        print("speed", json.dumps(row), flush=True)
        res["speed"].append(row)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
