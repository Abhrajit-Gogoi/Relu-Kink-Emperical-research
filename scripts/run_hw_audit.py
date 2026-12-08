#!/usr/bin/env python3
"""Hardware/build audit for the Experiment 1 vs. Experiment 2 zero-rate gap.

Runs two blocks on one device:

* ``exp1_mc``  -- the BF16 and FP16 cells of Experiment 1 (all four norms,
  bias on and off), using the same initialization seeds, the same saved batch
  file, and the same slope pair as ``run_exp1_monte_carlo.py``.
* ``exp2_step1_topoA`` -- the step-1 exact-zero check of Experiment 2
  Topology A (seeds 1..10, first saved batch), using ``run_seed`` from
  ``run_exp2_trajectory.py``.

Outputs (never overwriting existing result files):

* ``results/hw_audit_<device_tag>.csv``
* ``results/hw_audit_<device_tag>_meta.json``

At the end the script prints a side-by-side table of every
``results/hw_audit_*.csv`` already on disk, so a T4 run can be compared with
the RTX 4060 and CPU runs by copying its two files into ``results/``.

Run from ``relu-kink/``::

    python scripts/run_hw_audit.py --device cuda
    python scripts/run_hw_audit.py --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_exp1_monte_carlo import (  # noqa: E402
    BATCH_SIZE,
    load_mnist_train,
    load_saved_batches,
    run_cell_counts,
)
from scripts.run_exp2_trajectory import run_seed  # noqa: E402
from src.determinism import seed_everything  # noqa: E402
from src.models import MLP_WIDTHS  # noqa: E402

RESULTS = ROOT / "results"
AUDIT_COLUMNS = (
    "section",
    "device_tag",
    "precision",
    "norm",
    "topology",
    "with_bias_and_shift",
    "s",
    "m",
    "q",
    "n_seeds",
    "exact_zeros",
    "total_preactivations",
    "exact_zero_rate",
    "bifurcation_weight_prop",
    "bifurcation_batch_prop",
    "step1_exact_zeros",
    "step1_zeros_per_batch",
    "step1_diverging_seeds",
)
EXP1_PRECISIONS = ("bfloat16", "float16")
EXP1_NORMS = ("NoNorm", "LayerNorm", "RMSNorm", "BatchNorm1d")
EXP2_PRECISIONS = ("bfloat16", "float16", "float32")
EXP2_NORMS = ("NoNorm", "LayerNorm", "RMSNorm")


def _cublas_version() -> str | None:
    for getter in (
        lambda: torch.backends.cuda.cublas.version(),
        lambda: torch._C._cuda_getCublasVersion(),
    ):
        try:
            return str(getter())
        except Exception:
            continue
    # Torch does not always expose cuBLAS; read it from the bundled library.
    try:
        import ctypes
        import glob

        libdir = Path(torch.__file__).resolve().parent / "lib"
        for pattern in ("cublas64_*.dll", "libcublas.so*", "libcublas.*.dylib"):
            for path in sorted(glob.glob(str(libdir / pattern))):
                try:
                    library = ctypes.CDLL(path)
                    value = ctypes.c_int()
                    function = getattr(library, "cublasGetVersion", None) or getattr(
                        library, "cublasGetVersion_v2", None
                    )
                    if function is None:
                        continue
                    if function(ctypes.byref(value)) == 0 and value.value:
                        raw = int(value.value)
                        return f"{raw // 10000}.{(raw // 100) % 100}.{raw % 100}"
                except Exception:
                    continue
    except Exception:
        pass
    # Colab and system CUDA installs keep cuBLAS outside torch/lib.
    try:
        import ctypes
        import ctypes.util

        path = ctypes.util.find_library("cublas")
        if path:
            library = ctypes.CDLL(path)
            value = ctypes.c_int()
            function = getattr(library, "cublasGetVersion", None) or getattr(
                library, "cublasGetVersion_v2", None
            )
            if function is not None and function(ctypes.byref(value)) == 0 and value.value:
                raw = int(value.value)
                return f"{raw // 10000}.{(raw // 100) % 100}.{raw % 100}"
    except Exception:
        pass
    return None


def _nvidia_driver_version() -> str | None:
    try:
        import subprocess

        found = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip().splitlines()
        return found[0].strip() if found else None
    except Exception:
        return None


def _flags() -> dict:
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    return {
        "cuda.matmul.allow_tf32": bool(matmul.allow_tf32),
        "cudnn.allow_tf32": bool(cudnn.allow_tf32),
        "cudnn.deterministic": bool(cudnn.deterministic),
        "cudnn.benchmark": bool(cudnn.benchmark),
        "cuda.matmul.allow_bf16_reduced_precision_reduction": getattr(
            matmul, "allow_bf16_reduced_precision_reduction", None
        ),
        "cuda.matmul.allow_fp16_reduced_precision_reduction": getattr(
            matmul, "allow_fp16_reduced_precision_reduction", None
        ),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "torch_num_threads": int(torch.get_num_threads()),
    }


def environment_meta(device: torch.device) -> dict:
    cuda = torch.cuda.is_available()
    props = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    flags_before = _flags()
    # The runners call seed_everything() before every model construction.
    seed_info = seed_everything(0)
    flags_after = _flags()
    try:
        import torchvision

        torchvision_version = torchvision.__version__
    except Exception:  # pragma: no cover - torchvision is optional for the audit
        torchvision_version = None
    return {
        "audit": "run_hw_audit.py",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision_version,
        "cuda_available": cuda,
        "torch_version_cuda": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cublas_version": _cublas_version(),
        "nvidia_driver_version": _nvidia_driver_version(),
        "torch_cuda_arch_list": torch.cuda.get_arch_list() if cuda else [],
        "cuda_build": torch.version.cuda is not None,
        "mkl_available": bool(torch.backends.mkldnn.is_available()),
        "device": str(device),
        "device_name": props.name if props is not None else "",
        "device_capability": f"{props.major}.{props.minor}" if props is not None else "",
        "device_total_memory_gb": round(props.total_memory / 1024**3, 2) if props is not None else "",
        "multi_processor_count": props.multi_processor_count if props is not None else "",
        "cuda_bf16_supported": bool(torch.cuda.is_bf16_supported()) if cuda else False,
        "flags_before_seed_everything": flags_before,
        "flags_after_seed_everything": flags_after,
        "seed_everything_info": seed_info,
    }


def device_tag_for(device: torch.device) -> str:
    if device.type != "cuda":
        return "cpu"
    name = torch.cuda.get_device_name(device).lower()
    if "4060" in name:
        return "cuda_rtx4060"
    if "t4" in name:
        return "cuda_t4"
    return "cuda_" + re.sub(r"[^a-z0-9]+", "", name)[:24]


def run_exp1_block(device: torch.device, tag: str, m: int, q: int) -> list[dict]:
    images, labels = load_mnist_train(ROOT / "data")
    index_path = RESULTS / "reproduction_batch_indices.npy"
    indices = load_saved_batches(index_path, max(q, 200), BATCH_SIZE, images.shape[0], 0)[:q]
    rows: list[dict] = []
    total_cells = len(EXP1_PRECISIONS) * len(EXP1_NORMS) * 2
    cell_index = 0
    for precision in EXP1_PRECISIONS:
        for norm in EXP1_NORMS:
            for with_bias in (True, False):
                cell_index += 1
                job = {
                    "precision": precision,
                    "norm": norm,
                    "with_bias_and_shift": with_bias,
                    "keep_native_dtype": True,
                }
                print(
                    f"[exp1 {cell_index}/{total_cells}] {precision} {norm} bias={with_bias}",
                    flush=True,
                )
                cell_rows, info = run_cell_counts(
                    job,
                    images,
                    labels,
                    indices,
                    m,
                    (0.5, 1.0),
                    0,
                    widths=MLP_WIDTHS,
                    device=device,
                )
                exact = int(round(info["zero_rate"] * info["total_preactivations"]))
                for cell_row in cell_rows:
                    rows.append(
                        {
                            "section": "exp1_mc",
                            "device_tag": tag,
                            "precision": precision,
                            "norm": norm,
                            "topology": "A",
                            "with_bias_and_shift": "true" if with_bias else "false",
                            "s": cell_row["s"],
                            "m": m,
                            "q": q,
                            "n_seeds": "",
                            "exact_zeros": exact,
                            "total_preactivations": info["total_preactivations"],
                            "exact_zero_rate": cell_row["exact_zero_rate"],
                            "bifurcation_weight_prop": cell_row["bifurcation_weight_prop"],
                            "bifurcation_batch_prop": cell_row["bifurcation_batch_prop"],
                            "step1_exact_zeros": "",
                            "step1_zeros_per_batch": "",
                            "step1_diverging_seeds": "",
                        }
                    )
    return rows


def run_exp2_block(device: torch.device, tag: str, n_seeds: int) -> list[dict]:
    images, labels = load_mnist_train(ROOT / "data")
    index_path = RESULTS / "reproduction_batch_indices.npy"
    indices = load_saved_batches(index_path, 200, BATCH_SIZE, images.shape[0], 0)[:1]
    rows: list[dict] = []
    total_cells = len(EXP2_PRECISIONS) * len(EXP2_NORMS)
    cell_index = 0
    for precision in EXP2_PRECISIONS:
        for norm in EXP2_NORMS:
            cell_index += 1
            print(f"[exp2 step1 {cell_index}/{total_cells}] {precision} {norm}", flush=True)
            zeros = {0.5: 0, 1.0: 0}
            diverging = {0.5: 0, 1.0: 0}
            for seed in range(1, n_seeds + 1):
                records = run_seed(
                    seed,
                    precision,
                    images,
                    labels,
                    indices,
                    norm=norm,
                    topology="A",
                    widths=MLP_WIDTHS,
                    device=device,
                )
                for record in records:
                    if record["step_k"] != 1:
                        continue
                    slope = float(record["s"])
                    if slope in zeros:
                        zeros[slope] += int(record["exact_zero_count_k"])
                        if int(record["first_bifurcation_step"]) <= 1:
                            diverging[slope] += 1
            # Topology A applies ReLU on every hidden layer (depth = len(widths) - 2).
            total = BATCH_SIZE * MLP_WIDTHS[1] * (len(MLP_WIDTHS) - 2) * n_seeds
            for slope in (0.5, 1.0):
                rows.append(
                    {
                        "section": "exp2_step1_topoA",
                        "device_tag": tag,
                        "precision": precision,
                        "norm": norm,
                        "topology": "A",
                        "with_bias_and_shift": "true",
                        "s": "0.5" if slope == 0.5 else "1.0",
                        "m": "",
                        "q": "",
                        "n_seeds": n_seeds,
                        "exact_zeros": zeros[slope],
                        "total_preactivations": total,
                        "exact_zero_rate": f"{zeros[slope] / total:.17g}",
                        "bifurcation_weight_prop": "",
                        "bifurcation_batch_prop": "",
                        "step1_exact_zeros": zeros[slope],
                        "step1_zeros_per_batch": zeros[slope] / n_seeds,
                        "step1_diverging_seeds": diverging[slope],
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def print_comparison(results_dir: Path, current_tag: str) -> None:
    paths = sorted(results_dir.glob("hw_audit_*.csv"))
    if not paths:
        return
    tables: dict[str, dict[tuple, dict]] = {}
    for path in paths:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if not rows:
            continue
        tag = rows[0]["device_tag"]
        tables[tag] = {(r["section"], r["precision"], r["norm"], r["with_bias_and_shift"], r["s"]): r for r in rows}
    tags = list(tables)
    print("\n=== Side-by-side audit (all results/hw_audit_*.csv on disk) ===", flush=True)
    print("exp1_mc: p0 = exact-zero rate, V = bifurcation weight prop, B = bifurcation batch prop (s = 1.0)\n")
    keys = sorted({key for table in tables.values() for key in table if key[0] == "exp1_mc" and key[4] == "1.0"})
    header = f"{'precision':<10} {'norm':<12} {'bias':<5}"
    for tag in tags:
        header += f" | {tag + ' p0':>18} {tag + ' V':>8} {tag + ' B':>8}"
    print(header)
    for key in keys:
        line = f"{key[1]:<10} {key[2]:<12} {key[3]:<5}"
        for tag in tags:
            row = tables[tag].get(key)
            if row is None:
                line += f" | {'--':>18} {'--':>8} {'--':>8}"
            else:
                line += (
                    f" | {float(row['exact_zero_rate']):>18.4e} "
                    f"{float(row['bifurcation_weight_prop']):>8.4f} "
                    f"{float(row['bifurcation_batch_prop']):>8.5f}"
                )
        print(line)
    print("\nexp2_step1_topoA: total exact zeros at step 1 over 10 seeds (mean per batch)\n")
    keys = sorted({key for table in tables.values() for key in table if key[0] == "exp2_step1_topoA"})
    header = f"{'precision':<10} {'norm':<12} {'s':<4}"
    for tag in tags:
        header += f" | {tag:>18}"
    print(header)
    for key in keys:
        line = f"{key[1]:<10} {key[2]:<12} {key[4]:<4}"
        for tag in tags:
            row = tables[tag].get(key)
            if row is None:
                line += f" | {'--':>18}"
            else:
                line += f" | {row['step1_exact_zeros'] + ' (' + format(float(row['step1_zeros_per_batch']), '.2f') + ')':>18}"
        print(line)
    print(f"\ncurrent run tag: {current_tag}", flush=True)


def colab_command() -> str:
    remote = "https://github.com/Abhrajit-Gogoi/Relu-Kink-Emperical-research.git"
    try:
        import subprocess

        found = subprocess.run(
            ["git", "config", "--get", "remote.origin.url"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if found:
            remote = found
    except Exception:
        pass
    return f"""colab new -s relu-hw-audit --gpu T4
# If scripts/run_hw_audit.py is not pushed yet, clone once, then upload the local script:
#   echo '!git clone {remote} /content/relu-kink-audit' | colab exec -s relu-hw-audit
#   colab upload -s relu-hw-audit scripts/run_hw_audit.py /content/relu-kink-audit/scripts/run_hw_audit.py
# Single run command (clone is a no-op if the directory already exists):
echo '!git clone {remote} /content/relu-kink-audit 2>/dev/null; cd /content/relu-kink-audit && pip install -q -r requirements.txt && python scripts/run_hw_audit.py --device cuda --m 10 --q 10' | colab exec -s relu-hw-audit --timeout 0
colab download -s relu-hw-audit /content/relu-kink-audit/results/hw_audit_cuda_t4.csv results/hw_audit_cuda_t4.csv
colab download -s relu-hw-audit /content/relu-kink-audit/results/hw_audit_cuda_t4_meta.json results/hw_audit_cuda_t4_meta.json
colab stop -s relu-hw-audit"""


def main() -> int:
    global RESULTS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--m", type=int, default=10, help="initializations per Experiment 1 cell")
    parser.add_argument("--q", type=int, default=10, help="batches per Experiment 1 cell")
    parser.add_argument("--seeds", type=int, default=10, help="Experiment 2 step-1 seeds")
    parser.add_argument("--tag", default=None, help="device tag for output filenames")
    parser.add_argument("--results", default=str(RESULTS))
    parser.add_argument("--skip-exp1", action="store_true")
    parser.add_argument("--skip-exp2", action="store_true")
    args = parser.parse_args()

    RESULTS = Path(args.results)
    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.device == "cpu":
        device = torch.device("cpu")
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    tag = args.tag or device_tag_for(device)
    print(f"device {device} tag {tag}", flush=True)

    meta = environment_meta(device)
    meta.update(
        {
            "device_tag": tag,
            "m": args.m,
            "q": args.q,
            "seeds": args.seeds,
            "batch_index_file": "results/reproduction_batch_indices.npy",
            "exp1_precisions": list(EXP1_PRECISIONS),
            "exp1_norms": list(EXP1_NORMS),
            "exp2_precisions": list(EXP2_PRECISIONS),
            "exp2_norms": list(EXP2_NORMS),
        }
    )

    rows: list[dict] = []
    if not args.skip_exp1:
        rows.extend(run_exp1_block(device, tag, args.m, args.q))
    if not args.skip_exp2:
        rows.extend(run_exp2_block(device, tag, args.seeds))

    csv_name = f"hw_audit_{tag}.csv"
    meta_name = f"hw_audit_{tag}_meta.json"
    write_csv(RESULTS / csv_name, rows)
    meta["csv"] = f"results/{csv_name}"
    (RESULTS / meta_name).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote results/{csv_name}", flush=True)
    print(f"wrote results/{meta_name}", flush=True)

    print_comparison(RESULTS, tag)
    print("\n=== Exact command for the Google Colab T4 audit ===\n")
    print(colab_command(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
