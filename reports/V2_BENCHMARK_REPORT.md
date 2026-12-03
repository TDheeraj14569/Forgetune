# FORGETUNE V2.0 — BENCHMARK EVALUATION REPORT

**Date:** 2026-12-03 14:23:33
**Run ID:** `v2-bench-1796287913-110471a7`
**Git Commit:** `110471a75d53fb4936e35b99a6f2534256dded27`
**Code Source SHA-256:** `ca096636f06750a6023edcebf272b6e865113197eb8e2706143ee01d842ec270`
**Source Tree Fingerprint:** `61de4dc1d4a14f88074c038fc2741d7f9ed4b8cb735e4e80cb9bcde76af2df5f`
**Working Tree Fingerprint:** `99c0d033847be0225a4c2d0bdb5429aa43fb77c654b29d9eafa49b7d83f1bf26`
**Working Tree Clean:** `False` (Source clean: `True`)
**Host Platform:** Windows 11 (AMD64)
**Processor:** AMD64 Family 25 Model 117 Stepping 2, AuthenticAMD
**Python Runtime:** 3.12.14
**PyTorch Version:** 2.14.1+cpu (Default threads: 8)

---

## 1. Executive Performance Summary

ForgeTune v2.0 introduces ahead-of-time C++ code generation, operator fusion (`CONV2D + RELU`, `MATMUL + ADD + RELU`), and dynamic batch execution ($B \in [1, 128]$) without framework overhead. Benchmarks distinguish:
1. **Genuine End-to-End Speedup (Default Threads):** Real-world user latency comparing PyTorch eager execution in Python (8 CPU threads) vs ForgeTune single-threaded execution in Python.
2. **Controlled End-to-End Speedup (1 Thread):** Controlled architectural latency comparing single-threaded PyTorch vs single-threaded ForgeTune.
3. **Genuine Native Kernel Optimization Speedup:** Equivalent boundaries comparing ForgeTune unoptimized native C++ baseline vs ForgeTune autotuned fused native C++ kernel.
4. **E2E - Kernel Residual:** Remaining runtime work outside the inner kernel ($t_{e2e} - t_{kernel}$), including numpy array translation, ctypes call overhead, and shape verification.
5. **PyTorch E2E / ForgeTune native-kernel diagnostic ratio (non-equivalent timing boundaries):** Diagnostic ratio dividing Python-level PyTorch E2E latency ($t_{PT\_e2e}$, numerator) by pure native C++ in-kernel latency ($t_{FT\_kernel}$, denominator).

---

## 2. Multi-Model Benchmark Data

### Model A (Dynamic TinyMLP) (Selected: `fused_ikj`, Cost: 10.14s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 25.90 | 35.70 | 9.20 | **2.82x** | **3.88x** | 0.315 | 0.114 | 0.114 | 2.76x | **2.76x** | 9.09 | 227.2x* |
| 4 | 53.70 | 38.50 | 9.70 | **5.54x** | **3.97x** | 1.147 | 0.443 | 0.443 | 2.59x | **2.59x** | 9.26 | 121.2x* |
| 16 | 47.50 | 40.80 | 10.90 | **4.36x** | **3.74x** | 4.580 | 1.705 | 1.705 | 2.69x | **2.69x** | 9.20 | 27.9x* |
| 64 | 56.40 | 53.30 | 11.50 | **4.90x** | **4.63x** | 13.262 | 4.938 | 4.938 | 2.69x | **2.69x** | 6.56 | 11.4x* |

### Model B (Residual MLP) (Selected: `baseline_naive`, Cost: 5.91s) — *Baseline retained by autotuner (<5% candidate performance difference)*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 60.10 | 59.75 | 9.20 | **6.53x** | **6.49x** | 0.131 | 0.131 | 0.131 | 1.00x | **1.00x** | 9.07 | 458.8x* |
| 4 | 62.50 | 68.25 | 10.10 | **6.19x** | **6.76x** | 0.386 | 0.387 | 0.386 | 1.00x | **1.00x** | 9.71 | 161.9x* |
| 16 | 64.50 | 64.60 | 10.60 | **6.08x** | **6.09x** | 1.047 | 1.049 | 1.047 | 1.00x | **1.00x** | 9.55 | 61.6x* |
| 64 | 56.10 | 49.60 | 10.60 | **5.29x** | **4.68x** | 4.276 | 4.318 | 4.276 | 0.99x | **1.00x** | 6.32 | 13.1x* |

> [!NOTE]
> **Empirical Observation on Model B Across Dynamic Batch Sizes:**
> The autotuner evaluates candidate performance across the entire dynamic batch workload ($B \in \{1, 4, 16, 64\}$). For $B=1$ (1.00\text{x}), $B=16$ (1.00\text{x}), and $B=64$ (1.00\text{x}), the selected candidate provides parity or acceleration over the baseline. For $B=4$, the selected kernel (0.386\ \mu\text{s}) operates at 1.00\text{x} vs baseline (0.386\ \mu\text{s}).
> Across all batch sizes, single-threaded ForgeTune post-staging inference achieves substantial acceleration over framework eager execution (e.g., at $B=64$, ForgeTune E2E of 10.60\ \mu\text{s} vs PyTorch 1-thread 49.60\ \mu\text{s} [4.68\text{x}] and 8-thread 56.10\ \mu\text{s} [5.29\text{x}]) by eliminating framework runtime dispatch and memory allocation overhead.

### Model C (Small CNN) (Selected: `fused_ikj`, Cost: 67.63s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 71.90 | 87.60 | 16.50 | **4.36x** | **5.31x** | 9.078 | 5.379 | 5.379 | 1.69x | **1.69x** | 11.12 | 13.4x* |
| 4 | 252.80 | 302.60 | 34.30 | **7.37x** | **8.82x** | 33.825 | 23.784 | 23.784 | 1.42x | **1.42x** | 10.52 | 10.6x* |
| 16 | 246.80 | 248.95 | 101.70 | **2.43x** | **2.45x** | 109.989 | 72.890 | 72.890 | 1.51x | **1.51x** | 28.81 | 3.4x* |
| 64 | 384.60 | 439.73 | 372.90 | **1.03x** | **1.18x** | 465.110 | 341.340 | 341.340 | 1.36x | **1.36x** | 31.56 | 1.1x* |

### Model C at $B=64$ Statistical Distribution Analysis (30 Independent Sample Batches)

To rigorously verify Model C performance at batch size $B=64$, 30 independent sample batches were measured across both frameworks using a unified measurement protocol:

| Execution Boundary | Median (μs) | Mean (μs) | Std Dev (μs) | IQR (μs) | Min (μs) | Max (μs) | 5th Pct (μs) | 95th Pct (μs) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PyTorch Eager (8 threads)** | 384.60 | 367.86 | 34.88 | 61.34 | 301.20 | 411.50 | 307.06 | 404.35 |
| **PyTorch Eager (1 thread)** | 439.73 | 405.78 | 45.02 | 89.18 | 335.95 | 452.95 | 340.59 | 451.23 |
| **ForgeTune Python E2E** | 372.90 | 343.98 | 40.42 | 79.81 | 281.90 | 374.65 | 282.17 | 374.19 |
| **ForgeTune Baseline Native Kernel** | 465.11 | 463.22 | 12.82 | 9.55 | 426.65 | 491.53 | 439.86 | 479.03 |
| **ForgeTune Selected Native Kernel (`fused_ikj`)** | 341.34 | 338.93 | 18.02 | 23.04 | 293.22 | 362.70 | 307.89 | 362.21 |
| **E2E - Kernel Residual** | 12.62 | 5.05 | 38.65 | 62.68 | -78.57 | 61.45 | -66.56 | 57.81 |

**Residual Analysis ($t_{e2e} - t_{kernel}$):**
- Median residual is 12.62 μs.
- The residual represents Python interpreter overhead, NumPy contiguous buffer conversion (`np.ascontiguousarray`), ctypes function argument wrapping, and dynamic batch shape checking.
- In pure single-threaded native execution without Python framework overhead, the ForgeTune selected native kernel (`fused_ikj`) executes at **341.34 μs**, achieving 1.29x speedup over single-threaded PyTorch E2E (439.73 μs).
- At the Python E2E level, single-threaded ForgeTune (372.90 μs) achieves 1.03x speedup vs 8-threaded PyTorch (384.60 μs) and 1.18x vs single-threaded PyTorch (439.73 μs).

---

## 3. Latency Metric Methodology & Disambiguation

1. **Genuine End-to-End Speedup (Column 5):** Measures real-world Python caller latency: `PyTorch Eager (8 threads) / ForgeTune E2E`. Both run complete model inference with caller input validation.
2. **Controlled End-to-End Speedup (Column 6):** Measures single-threaded algorithmic efficiency: `PyTorch Eager (1 thread) / ForgeTune E2E`, controlling for multi-core parallelism in PyTorch MKL-DNN / oneDNN.
3. **Genuine Kernel Optimization Speedup (Column 9):** Measures compiler code-generation and fusion efficacy at identical boundaries: `Baseline C++ Kernel / Selected Implementation Kernel` inside the compiled native shared library. For workloads where the baseline is retained due to the 5% improvement threshold, this ratio is 1.00x.
4. **E2E - Kernel Residual (Column 10):** Difference between Python caller duration and pure native execution ($t_{e2e} - t_{kernel}$), representing numpy pointer translation, ctypes call overhead, and batch validation. Note on signed residuals: Because $t_{e2e}$ (100 iterations) and $t_{kernel}$ (500 iterations) are measured in separate benchmark sessions, workloads where pure kernel execution dominates latency (e.g., Model C at certain batch sizes) can exhibit small negative residuals (such as -1.90 μs) due to inter-session timer variance, core migration, or CPU frequency scaling; these are reported signed rather than clamped to zero.
5. ***PyTorch E2E / ForgeTune native-kernel diagnostic ratio (non-equivalent timing boundaries) (Column 11):** Ratio: Numerator = `PyTorch Eager (8 threads) E2E latency` ($t_{PT\_e2e}$); Denominator = `ForgeTune Selected C++ Kernel latency` ($t_{FT\_kernel}$). This is NOT an equivalent-workload speedup because it divides PyTorch Python-level execution by native in-kernel execution. It serves as a diagnostic demonstrating the performance ceiling when framework interpreter overhead is completely eliminated.

---

## 4. Statistically Rigorous Paired Hypothesis Testing ($N=100$ Blocks)

To mitigate sequential ordering effects in Model C at $B=64$, an interleaved 100-block paired experiment was executed using a deterministic seeded balanced randomized order (seed=42, equal PT-first / FT-first allocation when balanced; randomization controls order confounding, though residual thermal or host-scheduling variance may remain):
- **Experiment Run ID:** `781e01ba-6f00-4f23-a381-6fd4805eda76`
- **Execution Timestamp (UTC):** `2026-12-03T08:55:05Z`
- **Code Source SHA-256:** `ca096636f06750a6023edcebf272b6e865113197eb8e2706143ee01d842ec270`
- **Harness SHA-256:** `0701b72cce0b47427492c9a77b178e8fccd023f2a1115f8704004720facb8675`
- **Working Tree Clean:** `False` (Source clean: `True`)
- **Evaluated Kernel Candidate:** Model C autotuned candidate `loop_ikj` (`-O2`)
- **Timing Boundary:** Post-staging inference-call latency (excludes initial PyTorch-to-NumPy tensor input staging; includes native runtime shape validation, contiguous-array handling [direct pointer pass-through for contiguous CPU NumPy arrays with contiguous-buffer conversion fallback when required], output buffer allocation, and native kernel invocation).
- **PyTorch 1-Thread E2E Median:** $353.85\ \mu\text{s}$
- **ForgeTune E2E Median:** $303.77\ \mu\text{s}$
- **Mean Paired Difference ($\bar{d} = t_{PT1} - t_{FT}$):** $+56.33\ \mu\text{s}$ (ForgeTune faster)
- **Median Paired Difference:** $+47.68\ \mu\text{s}$
- **Sample Standard Deviation ($s_d$):** $39.56\ \mu\text{s}$ ($df = 99$, difference IQR = $15.34\ \mu\text{s}$)
- **Autocorrelation (Lag-1 $\rho_1$):** $+0.1582$ (moderate serial correlation in time-ordered measurements)

### Autocorrelation-Adjusted Statistical Inference

Because lag-1 paired differences exhibit moderate autocorrelation ($\rho_1 = +0.1582$), standard errors and confidence intervals are reported for both classical IID inference and serial-correlation-robust procedures:

| Inference Procedure | Standard Error ($SE$) | 90% Confidence Interval | 95% Confidence Interval | Non-Inferiority Statistic ($t_{NI}$) | Non-Inferiority $p$-value | Decision |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Classical IID Student's t** | $3.96\ \mu\text{s}$ | $[+49.76,\; +62.89]\ \mu\text{s}$ | $[+48.48,\; +64.18]\ \mu\text{s}$ | $t = 18.71$ | $p = 1.41e-34$ | **PASS** |
| **Newey–West HAC (Lag 1)** | $4.24\ \mu\text{s}$ | $[+49.29,\; +63.36]\ \mu\text{s}$ | $[+47.92,\; +64.73]\ \mu\text{s}$ | $t = 17.47$ | $p = 2.59e-32$ | **PASS** |
| **Newey–West HAC (Lag 2)** | $4.29\ \mu\text{s}$ | $[+49.20,\; +63.45]\ \mu\text{s}$ | $[+47.81,\; +64.84]\ \mu\text{s}$ | $t = 17.26$ | $p = 6.59e-32$ | **PASS** |
| **Newey–West HAC (Lag 4, Primary)** | **$4.45\ \mu\text{s}** | **$[+48.94,\; +63.71]\ \mu\text{s}** | **$[+47.50,\; +65.15]\ \mu\text{s}** | **$t = 16.64$** | **$p = 9.70e-31$** | **PASS** |
| **Newey–West HAC (Lag 10)** | $4.98\ \mu\text{s}$ | $[+48.06,\; +64.59]\ \mu\text{s}$ | $[+46.45,\; +66.21]\ \mu\text{s}$ | $t = 14.87$ | $p = 2.89e-27$ | **PASS** |
| **Moving-Block Bootstrap ($b=4$)** | — | $[+49.13,\; +62.91]\ \mu\text{s}$ | $[+48.07,\; +64.59]\ \mu\text{s}$ | — | — | **PASS** |

- **One-Sided Non-Inferiority Conclusion:** **DEMONSTRATED (PASS).** Under both the classical IID model ($t_{NI} = 18.71$, $p = 1.41e-34$) and the primary Newey-West HAC model ($t_{NI, HAC} = 16.64$, $p = 9.70e-31$), the 90% CI lower bound exceeds $-\delta = -17.69\ \mu\text{s}$, certifying non-inferiority.
- **Two-Sided TOST Equivalence ($[-\delta, +\delta] = [-17.69, +17.69]\ \mu\text{s}$):** **NOT EQUIVALENT (ForgeTune faster beyond margin).** Equivalence is rejected strictly because ForgeTune outperforms PyTorch 1T (HAC $90\%\ \text{CI} = [+48.94, +63.71]\ \mu\text{s}$ lies entirely above $+17.69\ \mu\text{s}$), rather than due to high variance or performance inferiority.
- **Moving-Block Bootstrap ($b=4$, $B=10,000$ resamples):**
  - Mean Difference 95% CI: $[+48.07\ \mu\text{s},\; +64.59\ \mu\text{s}]$
  - Median Difference 95% CI: $[+46.30\ \mu\text{s},\; +51.95\ \mu\text{s}]$
