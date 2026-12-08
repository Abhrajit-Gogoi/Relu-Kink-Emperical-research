# Pre-submission review fixes — verification report

**Repository:** `relu-kink/` (remote `https://github.com/Abhrajit-Gogoi/Relu-Kink-Emperical-research.git`)
**Date:** 2026-12-08
**Scope:** four review items — (1) Experiment 1 vs. 2 / cross-hardware exact-zero audit, (2) `figure4()` slope fix, (3) H4 Wilcoxon tests and Table 4 labels, (4) README hypothesis statuses and provenance check.

No existing `results/*.csv` produced by the study was overwritten. New outputs are
`results/hw_audit_*.csv`, `results/hw_audit_*_meta.json`, and
`results/exp3_wilcoxon_verified.csv`. The review fixes were committed as `2cb49e2`;
the T4 audit outputs and follow-up updates are in a second local commit.

---

## 1. Experiment 1 vs. Experiment 2 and cross-hardware exact-zero rate

### 1.1 Source-level comparison (Experiment 1 cell vs. Experiment 2 step 1)

The two runners are semantically equivalent for the common cell
(Topology A, `NoNorm`/`LayerNorm`/`RMSNorm`, bias and shift on):

| Aspect | Experiment 1 (`run_cell_counts`) | Experiment 2 (`run_seed`, step 1) |
| :--- | :--- | :--- |
| Model | `ConfigurableMLP(widths=(784,256,256,256,10), norm=…, s=0, with_bias_and_shift=True, keep_native_dtype=True)` | same constructor, `s` set per twin |
| Initialization | `build_mlp(seed=0..m-1)`, Kaiming uniform in FP32 then cast | `spawn_twins(seed)`, `initialize_kaiming_` in FP32 then cast |
| Batch | `results/reproduction_batch_indices.npy`, rows `0..q-1` | same file, row `0` |
| Forward | native dtype (`BF16`/`FP16`), explicit norm, `ProxyReLU` | identical |
| Zero predicate | `z == 0` in native dtype via `KinkCollisionTracker` | identical |
| Aggregation | 200 initializations × 100 batches; zeros counted on the `s = 0` forward | 10 seeds × 1 step; tracker reset every step |
| Seeds | init seeds `0..199` | seeds `1..10` |

Neither runner sets `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction`
or `allow_fp16_reduced_precision_reduction`; both remain at their default `True`.
`seed_everything` only disables TF32 when CUDA is available. The remaining
candidates were therefore the device/kernel (RTX 4060 sm_89 vs. Colab T4 sm_75,
CPU BLAS upcast), the PyTorch build, and the different seed/batch aggregation.

### 1.2 Audit script

`scripts/run_hw_audit.py` runs, on one device:

* `exp1_mc`: BF16 and FP16 × {NoNorm, LayerNorm, RMSNorm, BatchNorm1d} × bias on/off,
  using `run_cell_counts` with `m = 10`, `q = 10`, init seeds `0..9`, slope pair `(0.5, 1.0)`.
* `exp2_step1_topoA`: Topology A, BF16/FP16/FP32 × the three norms, seeds `1..10`,
  batch row `0`, using `run_seed` and keeping step 1 only.

It writes `results/hw_audit_<device_tag>.csv` and a metadata JSON recording Python,
PyTorch, CUDA/cuDNN/cuBLAS, GPU name/capability, NVIDIA driver, compiled arch list,
TF32/bf16-reduction/fp16-reduction/determinism flags, and thread count. The script
prints a side-by-side table of every `hw_audit_*.csv` on disk.

**Denominator correction.** The first pass divided the Experiment 2 zero count by one
hidden layer (`128 × 256 × 10`). Topology A applies ReLU on three hidden layers, so
one step contains `128 × 256 × 3 = 98,304` pre-activations; a direct forward through
the model confirms `tracker.total_elements = 98304`. The script now uses
`BATCH_SIZE × MLP_WIDTHS[1] × (len(MLP_WIDTHS) − 2) × n_seeds`, and the already-written
RTX 4060 and CPU rows were corrected to the same denominator. The zero counts themselves
are unchanged.

### 1.3 RTX 4060 results (m = 10, q = 10)

Bias-on Experiment 1 cells vs. the Experiment 2 step-1 block on the same device:

| Precision | Norm | Exp 1 p̂₀ | Exp 1 zeros/batch | Exp 2 step-1 p̂₀ | Exp 2 zeros/batch | Exp 1 V / B |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| BF16 | NoNorm | 2.7364e-05 | 2.69 | 3.7638e-05 | 3.70 | 1.00 / 0.93 |
| BF16 | LayerNorm | 1.1759e-04 | 11.56 | 1.1902e-04 | 11.70 | 1.00 / 1.00 |
| BF16 | RMSNorm | 2.7466e-05 | 2.70 | 3.7638e-05 | 3.70 | 1.00 / 0.93 |
| FP16 | NoNorm | 3.9673e-06 | 0.39 | 4.0690e-06 | 0.40 | 1.00 / 0.35 |
| FP16 | LayerNorm | 1.4648e-05 | 1.44 | 1.4242e-05 | 1.40 | 1.00 / 0.77 |
| FP16 | RMSNorm | 3.9673e-06 | 0.39 | 4.0690e-06 | 0.40 | 1.00 / 0.35 |

The two blocks now agree to within sampling noise on the same GPU (largest ratio
3.70/2.69 = 1.38 for BF16 `NoNorm`, where Experiment 1 averages ten batches and
Experiment 2 uses only batch row 0). The full Experiment 1 run (`m = 200`, `q = 100`)
gives BF16 `NoNorm` p̂₀ = 2.9857e-05 (B = 0.9436), BF16 `LayerNorm` 1.1222e-04
(B = 0.9999), BF16 `RMSNorm` 2.9855e-05 (B = 0.9436), and FP16 values within 8% of the
audit, so the audit reproduces the published Exp. 1 cells.

The audit also confirms the bias split: with `bias=off`, BF16 `NoNorm`/`RMSNorm`
have zero exact zeros at `m = 10, q = 10`, while BF16 `LayerNorm` remains at
1.25e-04; FP16 behaves the same way (0 vs. 1.60e-05).

### 1.4 Colab T4 comparison

`results/exp2_trajectories.csv` already contains the T4 stage-4 run with the same
seeds and batch row, and the T4 audit (`results/hw_audit_cuda_t4.csv`) reproduces its
step-1 counts exactly. Step 1, `s = 1`:

| Precision | Norm | T4 zeros (10 seeds) | T4 zeros/batch | RTX 4060 zeros/batch |
| :--- | :--- | ---: | ---: | ---: |
| BF16 | NoNorm | 0 | 0.00 | 3.70 |
| BF16 | LayerNorm | 129 | 12.90 | 11.70 |
| BF16 | RMSNorm | 0 | 0.00 | 3.70 |
| FP16 | NoNorm | 0 | 0.00 | 0.40 |
| FP16 | LayerNorm | 15 | 1.50 | 1.40 |
| FP16 | RMSNorm | 0 | 0.00 | 0.40 |

The T4 Experiment 1 block shows the same pattern with bias on: BF16 `NoNorm` and
`RMSNorm` have `p̂₀ = 0`, BF16 `LayerNorm` has 1.2553e-04 (12.34/batch), FP16
`NoNorm`/`RMSNorm` have 0, and FP16 `LayerNorm` has 1.5157e-05 (1.49/batch). The
T4 `LayerNorm` rates agree with the RTX 4060 (BF16 1.1759e-04, FP16 1.4648e-05) and
CPU (BF16 1.2512e-04, FP16 1.4954e-05), while the unnormalized/RMS cells do not.
Over the full 200-step trajectory the T4 produces almost no `NoNorm`/`RMSNorm`
zeros: `NoNorm` 3 in 2,000 batch-steps (0.0015/batch; seeds 4, 8, 10 at steps 78, 68,
149), `RMSNorm` 4 (0.0020/batch; seeds 2, 6, 9, 10), versus `LayerNorm` 981
(0.4905/batch, at least one zero in 188/200 steps and all 10 seeds from step 1).
On the T4 at step 1, BF16 `NoNorm`/`RMSNorm` `min|z|` ranged from 8.57e-07 to
1.99e-05, i.e. close to zero but never exactly zero.

The T4 Experiment 2 matrix does not contain FP16 (it ran BF16/FP32/FP64); the FP16
rows above come from the T4 audit described in §1.7, not from stage 4.

### 1.5 CPU audit (same build, device CPU)

The CPU block ran on the same `torch 2.14.1+cu130` / Python 3.14.3 build with
`--device cpu`, one thread after `seed_everything`, and oneDNN enabled. Step-1 zeros
(10 seeds, batch row 0):

| Precision | Norm | CPU zeros | CPU / batch | RTX 4060 / batch | T4 / batch |
| :--- | :--- | ---: | ---: | ---: | ---: |
| BF16 | NoNorm | 0 | 0.00 | 3.70 | 0.00 |
| BF16 | LayerNorm | 128 | 12.80 | 11.70 | 12.90 |
| BF16 | RMSNorm | 0 | 0.00 | 3.70 | 0.00 |
| FP16 | NoNorm | 0 | 0.00 | 0.40 | 0.00 |
| FP16 | LayerNorm | 12 | 1.20 | 1.40 | 1.50 |
| FP16 | RMSNorm | 0 | 0.00 | 0.40 | 0.00 |
| FP32 | all | 0 | 0.00 | 0.00 | 0.00 |

The bias-on Experiment 1 block on CPU shows the same split. BF16 `LayerNorm` is
1.2512e-04 (12.30 zeros/batch), within 7% of the RTX 4060 value (1.1759e-04,
11.56/batch), and FP16 `LayerNorm` is 1.4954e-05 (1.47/batch) versus 1.4648e-05
(1.44/batch). In contrast, BF16 `NoNorm` collapses to 1.0173e-07 (0.01/batch, V = 0.10,
B = 0.010) and BF16 `RMSNorm` to 0, versus ~2.7e-05 (2.7/batch) on the RTX 4060; FP16
`NoNorm`/`RMSNorm` are also 0. `BatchNorm1d`, whose centering dominates the zeros,
agrees across devices (BF16 1.3416e-03 versus 1.3454e-03; FP16 1.6144e-04 versus
1.5940e-04).

This is the clean three-way separation: LayerNorm/BatchNorm zeros are produced by
elementwise centering and are device-independent; NoNorm/RMSNorm zeros are produced
by GEMM accumulation and appear only with native BF16/FP16 GEMMs on the RTX 4060.
The CPU oneDNN path and the T4's emulated BF16 both agree at zero step-1 zeros for
those cells. The T4 audit's FP16 block follows the same split: 0 `NoNorm`, 15
`LayerNorm` (1.50/batch), 0 `RMSNorm`.

### 1.6 Metadata recorded by the hardware audits

RTX 4060 (`results/hw_audit_cuda_rtx4060_meta.json`):

| Field | Value |
| :--- | :--- |
| Platform | Windows 11, Python 3.14.3 |
| PyTorch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| CUDA / cuDNN / cuBLAS | 13.0 / 92400 / 13.0.0 |
| NVIDIA driver | 617.42 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, capability 8.9, 8.0 GB, 24 SMs |
| Compiled arch list | sm_75, sm_80, sm_86, sm_90, sm_100, sm_120 (no sm_89) |
| Native BF16 | yes |
| TF32 matmul (after `seed_everything`) | false |
| bf16 / fp16 reduced-precision reduction | true / true |
| Deterministic algorithms (after `seed_everything`) | true |

T4 (`results/hw_audit_cuda_t4_meta.json`, timestamp `2026-12-08T05:54:35Z`):

| Field | Value |
| :--- | :--- |
| Platform | Linux 6.6.159, Python 3.13.16 |
| PyTorch / torchvision | 2.14.1+cu130 / 0.29.1+cu130 |
| CUDA / cuDNN / cuBLAS | 13.0 / 92801 / 13.1.1 |
| NVIDIA driver | 580.82.07 |
| GPU | Tesla T4, capability 7.5, 14.56 GB, 40 SMs |
| Compiled arch list | sm_75, sm_80, sm_86, sm_90, sm_100, sm_120 |
| `cuda_bf16_supported` | true (PyTorch support flag; the T4 executes BF16 by emulation) |
| TF32 matmul (after `seed_everything`) | false |
| bf16 / fp16 reduced-precision reduction | true / true |
| Deterministic algorithms (after `seed_everything`) | true |

The RTX arch list has no `sm_89`, so the RTX 4060 cannot execute an sm_89-specific image;
it runs a compatible lower-arch image (most likely sm_86 SASS) or JIT-compiled PTX.
The T4 (capability 7.5) executes `sm_75` SASS and emulates BF16. This is the most plausible
cause of the `NoNorm`/`RMSNorm` difference: those zeros come from GEMM accumulation,
whose rounding depends on the compiled kernel. LayerNorm zeros come from the
elementwise `x − mean` centering and reproduce on all three devices.

The older stage-4 metadata (`results/exp2_trajectories_meta.json`) records
`torch 2.14.1+cu130`, Python 3.13.16, `colab: true`, but leaves `device_name` empty
and points `csv` at `results/exp2_trajectories_partial.csv` even though
`results/exp2_trajectories.csv` is the complete file. This is a metadata-bookkeeping
defect, not a data defect. `results/hw_audit_cuda_t4_meta.json` now carries the
authoritative T4 device and build fields, and the RTX audit metadata carries the
previously missing `cublas_version`, `nvidia_driver_version`, and
`torch_cuda_arch_list` fields.

### 1.7 Exact Colab T4 audit command

`scripts/run_hw_audit.py` prints this command; it uses the Colab CLI's `exec` over
stdin and downloads both outputs. The command was executed on 2026-12-08 and produced
`results/hw_audit_cuda_t4.csv` (50 rows: 32 Experiment 1 and 18 Experiment 2) and
`results/hw_audit_cuda_t4_meta.json`.

```bash
colab new -s relu-hw-audit --gpu T4
# If scripts/run_hw_audit.py is not pushed yet, clone once, then upload the local script:
#   echo '!git clone https://github.com/Abhrajit-Gogoi/Relu-Kink-Emperical-research.git /content/relu-kink-audit' | colab exec -s relu-hw-audit
#   colab upload -s relu-hw-audit scripts/run_hw_audit.py /content/relu-kink-audit/scripts/run_hw_audit.py
echo '!git clone https://github.com/Abhrajit-Gogoi/Relu-Kink-Emperical-research.git /content/relu-kink-audit 2>/dev/null; cd /content/relu-kink-audit && pip install -q -r requirements.txt && python scripts/run_hw_audit.py --device cuda --m 10 --q 10' | colab exec -s relu-hw-audit --timeout 0
colab download -s relu-hw-audit /content/relu-kink-audit/results/hw_audit_cuda_t4.csv results/hw_audit_cuda_t4.csv
colab download -s relu-hw-audit /content/relu-kink-audit/results/hw_audit_cuda_t4_meta.json results/hw_audit_cuda_t4_meta.json
colab stop -s relu-hw-audit
```

Because commit `2cb49e2` is local only, the repository clone did not contain
`scripts/run_hw_audit.py`; the run therefore used the `colab upload` line. The script
is now tracked in the local repository, and pushing the commits removes that step.

The run's metadata left `cublas_version` null because the lookup searched only
`torch/lib`, while Colab keeps cuBLAS in the system CUDA path. The script now falls
back to `ctypes.util.find_library("cublas")`, and the field was filled from that
library (`cublasGetVersion` = 130101, recorded as `13.1.1`). The CSV was not rerun or
altered; only the metadata field was completed.

---

## 2. `figure4()` now plots `s = 1.0`

The old `figure4()` filtered only `step_k == 200` and `precision == "bfloat16"`, then
took `match[0]`. `results/exp2_summary.csv` orders the two slopes as 0.5 then 1.0, so
the bars were the s = 0.5 rows (e.g. LayerNorm A 11.711296, cosine 0.996476) while the
manuscript text and Table 3 quote `D_1^(200)` and gradient cosine at s = 1
(11.813348, 0.996548).

The fix:

* `figure4()` filters `float(r["s"]) == 1.0`.
* `_figure4_series()` requires exactly one BF16/s=1.0/step-200 row per topology × norm
  and aborts otherwise.
* `verify_figure4()` checks every bar against `results/exp2_summary.csv`, against the
  median of the ten raw step-200 rows in `results/exp2_trajectories.csv`, and against
  the corresponding cells of `paper/tables/table3.tex`.

Verification output (BF16, s = 1.0, step 200):

| Norm | Topology | Bar D₁ | Raw median D₁ | Bar cos | Raw median cos |
| :--- | :---: | ---: | ---: | ---: | ---: |
| LayerNorm | A | 11.813348 | 11.813348 | 0.996548 | 0.996548 |
| LayerNorm | B | 42.303542 | 42.303542 | 0.985692 | 0.985692 |
| NoNorm | B | 53.552896 | 53.552896 | 0.985200 | 0.985200 |
| RMSNorm | B | 41.965501 | 41.965501 | 0.988026 | 0.988026 |
| all three | C | 0 | 0 | 1.000000 | 1.000000 |

`max |bar − summary|` and `max |bar − raw median|` are both `0.0`, and every plotted
value matches its Table 3 cell. `figures/figure4.pdf` was regenerated. The manuscript
includes `paper/figures/figure4.png`, so that raster copy was also regenerated from the
corrected PDF (the old copy is saved outside the repository at
`%TEMP%/opencode/figure4_pre_fix.png`). `paper/main.pdf` was not recompiled.

---

## 3. H4 Wilcoxon tests and Table 4

The old Table 4 read `record_type == "wilcoxon"` rows from
`results/exp3_training_mnist.csv` and reported a single `Wilcoxon p` column. Those rows
were stale relative to the per-run data, and the column did not say which metric or
which comparator the test used.

`build_tables_and_figures.py` now computes the tests directly from the `record_type ==
"run"` rows, paired on seed, with two-sided Wilcoxon tests (scipy `method="auto"`; the
H4 comparisons use the exact distribution). It writes
`results/exp3_wilcoxon_verified.csv` (48 rows: six precision × norm cells × eight
comparison/metric combinations) including `n_pairs`, wins for each side, ties, median
difference, p-value, and the method actually used. Table 4 now has three explicitly
labelled columns:

* `p (acc, vs s=0)`
* `p (TV_ℓ, vs s=0)`
* `p (TV_ℓ, vs s=0.5)` (only for GELU)

H4 result: GELU has strictly lower `TV_ℓ` than ReLU `s = 0.5` in 5/5 seeds in all six
cells, exact two-sided `p = 0.0625` each. With five paired seeds the smallest attainable
two-sided p-value is `2 × (1/2)^5 = 0.0625`, so the direction is unanimous but the test
is underpowered at α = 0.05. On final test accuracy GELU leads in five of six cells; the
exception is BF16 `NoNorm` (3 wins, 2 ties, p = 0.25).

All 24 data rows of the regenerated `paper/tables/table4.tex` were independently
recomputed from `results/exp3_training_mnist.csv`; every mean accuracy, mean `TV_ℓ`,
and p-value matched (no failures).

---

## 4. README hypothesis statuses and provenance

`README.md` now reports:

| ID | Status | Basis |
| :--- | :--- | :--- |
| H1 | Supported with biases/centering; reverses without biases; NoNorm/RMSNorm zeros are kernel-dependent | BF16 > FP16 ≫ FP32 with bias on; FP16 > BF16 for `NoNorm`/`RMSNorm` with bias off; same-device audit agrees, and BF16 `NoNorm`/`RMSNorm` step-1 zeros are 37 on RTX 4060 vs. 0 on CPU and T4, while LayerNorm is 117/128/129 |
| H2 | Partially supported | LayerNorm > RMSNorm in BF16/FP16, reverses in FP32; accuracy buffering is not supported for ReLU (only BF16 GELU improves) |
| H3 | Supported in median vs. Topology B, with upper-quartile and Pre-Norm caveats | B splits immediately; C median `k* = 201`, `D_1^(200) = 0`; C's upper quartile is nonzero for BF16 `NoNorm`/`RMSNorm`, and C also moves the norm inside the branch |
| H4 | Directionally supported, underpowered | 5/5 seeds lower `TV_ℓ` in all six cells, exact p = 0.0625 |

The environment section now separates CPU, RTX 4060, and T4 runs, and the pipeline
lists the audit script. Provenance checks performed for this report:

* Remote confirmed as `https://github.com/Abhrajit-Gogoi/Relu-Kink-Emperical-research.git`.
* Experiment 2 reuses exactly two cells, `(A, float64, NoNorm)` and
  `(A, float32, NoNorm)`; their 8,000 rows are identical to
  `results/reproduction_traj.csv`. The other 25 cells ran on the T4.
* BF16 diverging seeds (`first_bifurcation_step ≤ 200`, s = 1): A/NoNorm 3/10
  (seeds 4, 8, 10), A/LayerNorm 10/10, A/RMSNorm 2/10 (2, 10), B all 10/10,
  C/NoNorm 3/10 (1, 4, 5), C/LayerNorm 2/10 (6, 9), C/RMSNorm 3/10 (5, 8, 9).
* T4 BF16 LayerNorm Topology A: 129 zeros at step 1 (12.9/batch), then 981 zeros over
  steps 1–200 (mean 0.4905/batch), with 188/200 steps nonzero.

---

## 5. Files changed

| File | Change |
| :--- | :--- |
| `scripts/run_hw_audit.py` | new cross-hardware audit; metadata, side-by-side table, Colab command, system-cuBLAS fallback |
| `scripts/build_tables_and_figures.py` | `compute_exp3_wilcoxon`, verified CSV, metric-labelled Table 4, s=1.0 `figure4`, `verify_figure4` |
| `results/hw_audit_cuda_rtx4060.csv`, `_meta.json` | RTX 4060 audit output (denominator corrected before finalizing) |
| `results/hw_audit_cpu.csv`, `_meta.json` | CPU audit output (see §1.5) |
| `results/hw_audit_cuda_t4.csv`, `_meta.json` | T4 audit output (50 rows: 32 Exp. 1 + 18 Exp. 2) and T4 build metadata |
| `results/review_fixes_report.md` | this verification report |
| `results/exp3_wilcoxon_verified.csv` | 48 paired tests with wins/ties/median diff/method |
| `paper/tables/table4.tex` | regenerated with labelled p-value columns |
| `paper/tables/table1.tex`–`table3.tex` | regenerated; only line-ending differences from HEAD |
| `figures/figure4.pdf` | regenerated with s = 1.0 bars |
| `paper/figures/figure4.png` | regenerated from the corrected PDF for the manuscript build |
| `README.md` | H1–H4 statuses, environment history, audit pipeline, device caveat, T4 results |

Pre-existing working-tree changes in `paper/main.tex`, `paper/main.pdf`,
`paper/main.bbl`, `paper/page_pngs/`, and `paper/page_txt/` were left untouched.
The review fixes are committed as `2cb49e2`; the T4 audit outputs, cuBLAS fallback,
and the T4 report/README updates are in a follow-up local commit. Nothing has been
pushed.

## 6. Remaining actions

1. Push the two local commits (`2cb49e2` and the T4 follow-up); neither is on the
   remote yet.
2. Optionally add seeds to Experiment 3 if a significant H4 test at α = 0.05 is
   required; five paired seeds cannot produce p < 0.0625.
3. Recompile `paper/main.pdf` so the corrected `figure4.png` and Table 4 appear in the
   manuscript PDF.
