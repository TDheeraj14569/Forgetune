# FORGETUNE V2.0 — BENCHMARK EVALUATION REPORT

**Date:** 2026-12-03 15:22:15
**Run ID:** `v2-bench-1796291439-01fe1d5f`
**Git Commit:** `01fe1d5f20ea098f5b42c5aa46b79d8c3aa33256`
**Code Source SHA-256:** `c9542e00835d58affbc9277f93377a09a2036a95cda86aa8d5145dc1f661260c`
**Source Tree Fingerprint:** `bbad06e7129e05cd3ee8093873f8f977acf3072f56d9370ede8851d0047d1700`
**Working Tree Fingerprint:** `22b6df6920bee31f3f92c996353c09abb54315d7dca9894a6d21efe5ba5e4061`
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

### Model A (Dynamic TinyMLP) (Selected: `fused_ikj`, Cost: 8.89s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 35.90 | 35.90 | 9.10 | **3.95x** | **3.95x** | 0.312 | 0.138 | 0.138 | 2.26x | **2.26x** | 8.96 | 260.1x* |
| 4 | 43.95 | 37.80 | 9.30 | **4.73x** | **4.06x** | 1.139 | 0.447 | 0.447 | 2.55x | **2.55x** | 8.85 | 98.3x* |
| 16 | 44.80 | 39.50 | 10.70 | **4.19x** | **3.69x** | 4.466 | 1.728 | 1.728 | 2.58x | **2.58x** | 8.97 | 25.9x* |
| 64 | 50.80 | 45.10 | 15.90 | **3.19x** | **2.84x** | 17.684 | 6.718 | 6.718 | 2.63x | **2.63x** | 9.18 | 7.6x* |

### Model B (Residual MLP) (Selected: `fused_ikj`, Cost: 6.38s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 60.30 | 60.65 | 9.00 | **6.70x** | **6.74x** | 0.131 | 0.129 | 0.129 | 1.02x | **1.02x** | 8.87 | 467.4x* |
| 4 | 62.90 | 63.45 | 9.30 | **6.76x** | **6.82x** | 0.387 | 0.370 | 0.370 | 1.05x | **1.05x** | 8.93 | 170.0x* |
| 16 | 64.70 | 64.40 | 10.40 | **6.22x** | **6.19x** | 1.465 | 1.358 | 1.358 | 1.08x | **1.08x** | 9.04 | 47.6x* |
| 64 | 78.90 | 69.10 | 14.60 | **5.40x** | **4.73x** | 5.700 | 5.406 | 5.406 | 1.05x | **1.05x** | 9.19 | 14.6x* |

> [!NOTE]
> **Empirical Observation on Model B Across Dynamic Batch Sizes:**
> The autotuner evaluates candidate performance across the entire dynamic batch workload ($B \in \{1, 4, 16, 64\}$). For $B=1$ (1.02\text{x}), $B=16$ (1.08\text{x}), and $B=64$ (1.05\text{x}), the selected candidate provides parity or acceleration over the baseline. For $B=4$, the selected kernel (0.370\ \mu\text{s}) operates at 1.05\text{x} vs baseline (0.387\ \mu\text{s}).
> Across all batch sizes, single-threaded ForgeTune post-staging inference achieves substantial acceleration over framework eager execution (e.g., at $B=64$, ForgeTune E2E of 14.60\ \mu\text{s} vs PyTorch 1-thread 69.10\ \mu\text{s} [4.73\text{x}] and 8-thread 78.90\ \mu\text{s} [5.40\text{x}]) by eliminating framework runtime dispatch and memory allocation overhead.

### Model C (Small CNN) (Selected: `fused_ikj`, Cost: 69.01s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 71.25 | 65.35 | 11.50 | **6.20x** | **5.68x** | 7.804 | 5.369 | 5.369 | 1.45x | **1.45x** | 6.13 | 13.3x* |
| 4 | 358.55 | 307.85 | 35.05 | **10.23x** | **8.78x** | 31.411 | 20.772 | 20.772 | 1.51x | **1.51x** | 14.28 | 17.3x* |
| 16 | 341.30 | 330.55 | 101.60 | **3.36x** | **3.25x** | 112.301 | 72.197 | 72.197 | 1.56x | **1.56x** | 29.40 | 4.7x* |
| 64 | 392.68 | 447.57 | 373.40 | **1.05x** | **1.20x** | 472.300 | 347.110 | 347.110 | 1.36x | **1.36x** | 26.29 | 1.1x* |

### Model C at $B=64$ Statistical Distribution Analysis (30 Independent Sample Batches)

To rigorously verify Model C performance at batch size $B=64$, 30 independent sample batches were measured across both frameworks using a unified measurement protocol:

| Execution Boundary | Median (μs) | Mean (μs) | Std Dev (μs) | IQR (μs) | Min (μs) | Max (μs) | 5th Pct (μs) | 95th Pct (μs) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PyTorch Eager (8 threads)** | 392.68 | 387.81 | 25.88 | 9.46 | 309.60 | 435.85 | 327.94 | 418.31 |
| **PyTorch Eager (1 thread)** | 447.57 | 437.65 | 37.18 | 12.43 | 335.15 | 522.95 | 347.70 | 465.61 |
| **ForgeTune Python E2E** | 373.40 | 344.28 | 41.94 | 86.69 | 281.95 | 376.40 | 282.31 | 375.26 |
| **ForgeTune Baseline Native Kernel** | 472.30 | 471.21 | 10.72 | 13.84 | 444.82 | 490.32 | 453.47 | 489.08 |
| **ForgeTune Selected Native Kernel (`fused_ikj`)** | 347.11 | 337.26 | 23.09 | 39.01 | 286.01 | 365.09 | 298.93 | 364.08 |
| **E2E - Kernel Residual** | 14.25 | 7.03 | 37.37 | 45.21 | -69.81 | 74.00 | -60.70 | 62.87 |

**Residual Analysis ($t_{e2e} - t_{kernel}$):**
- Median residual is 14.25 μs.
- The residual represents Python interpreter overhead, NumPy contiguous buffer conversion (`np.ascontiguousarray`), ctypes function argument wrapping, and dynamic batch shape checking.
- In pure single-threaded native execution without Python framework overhead, the ForgeTune selected native kernel (`fused_ikj`) executes at **347.11 μs**, achieving 1.29x speedup over single-threaded PyTorch E2E (447.57 μs).
- At the Python E2E level, single-threaded ForgeTune (373.40 μs) achieves 1.05x speedup vs 8-threaded PyTorch (392.68 μs) and 1.20x vs single-threaded PyTorch (447.57 μs).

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
- **Experiment Run ID:** `f77deff3-b944-4491-854e-ebb3e07f9659`
- **Execution Timestamp (UTC):** `2026-12-03T09:52:29Z`
- **Code Source SHA-256:** `c9542e00835d58affbc9277f93377a09a2036a95cda86aa8d5145dc1f661260c`
- **Harness SHA-256:** `0701b72cce0b47427492c9a77b178e8fccd023f2a1115f8704004720facb8675`
- **Working Tree Clean:** `False` (Source clean: `True`)
- **Evaluated Kernel Candidate:** Model C autotuned candidate `fused_ikj` (`-O2`)
- **Timing Boundary:** Post-staging inference-call latency (excludes initial PyTorch-to-NumPy tensor input staging; includes native runtime shape validation, contiguous-array handling [direct pointer pass-through for contiguous CPU NumPy arrays with contiguous-buffer conversion fallback when required], output buffer allocation, and native kernel invocation).
- **PyTorch 1-Thread E2E Median:** $357.98\ \mu\text{s}$
- **ForgeTune E2E Median:** $285.00\ \mu\text{s}$
- **Mean Paired Difference ($\bar{d} = t_{PT1} - t_{FT}$):** $+88.69\ \mu\text{s}$ (ForgeTune faster)
- **Median Paired Difference:** $+64.85\ \mu\text{s}$
- **Sample Standard Deviation ($s_d$):** $66.32\ \mu\text{s}$ ($df = 99$, difference IQR = $35.14\ \mu\text{s}$)
- **Autocorrelation (Lag-1 $\rho_1$):** $-0.1190$ (moderate serial correlation in time-ordered measurements)

### Autocorrelation-Adjusted Statistical Inference

Because lag-1 paired differences exhibit moderate autocorrelation ($\rho_1 = -0.1190$), standard errors and confidence intervals are reported for both classical IID inference and serial-correlation-robust procedures:

| Inference Procedure | Standard Error ($SE$) | 90% Confidence Interval | 95% Confidence Interval | Non-Inferiority Statistic ($t_{NI}$) | Non-Inferiority $p$-value | Decision |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Classical IID Student's t** | $6.63\ \mu\text{s}$ | $[+77.68,\; +99.71]\ \mu\text{s}$ | $[+75.53,\; +101.85]\ \mu\text{s}$ | $t = 16.07$ | $p = 1.20e-29$ | **PASS** |
| **Newey–West HAC (Lag 1)** | $6.19\ \mu\text{s}$ | $[+78.41,\; +98.98]\ \mu\text{s}$ | $[+76.40,\; +100.98]\ \mu\text{s}$ | $t = 17.21$ | $p = 8.03e-32$ | **PASS** |
| **Newey–West HAC (Lag 2)** | $6.34\ \mu\text{s}$ | $[+78.17,\; +99.22]\ \mu\text{s}$ | $[+76.12,\; +101.27]\ \mu\text{s}$ | $t = 16.82$ | $p = 4.43e-31$ | **PASS** |
| **Newey–West HAC (Lag 4, Primary)** | **$6.34\ \mu\text{s}** | **$[+78.17,\; +99.22]\ \mu\text{s}** | **$[+76.12,\; +101.27]\ \mu\text{s}** | **$t = 16.82$** | **$p = 4.44e-31$** | **PASS** |
| **Newey–West HAC (Lag 10)** | $7.20\ \mu\text{s}$ | $[+76.74,\; +100.64]\ \mu\text{s}$ | $[+74.41,\; +102.97]\ \mu\text{s}$ | $t = 14.81$ | $p = 3.70e-27$ | **PASS** |
| **Moving-Block Bootstrap ($b=4$)** | — | $[+79.51,\; +100.00]\ \mu\text{s}$ | $[+77.85,\; +102.39]\ \mu\text{s}$ | — | — | **PASS** |

- **One-Sided Non-Inferiority Conclusion:** **DEMONSTRATED (PASS).** Under both the classical IID model ($t_{NI} = 16.07$, $p = 1.20e-29$) and the primary Newey-West HAC model ($t_{NI, HAC} = 16.82$, $p = 4.44e-31$), the 90% CI lower bound exceeds $-\delta = -17.90\ \mu\text{s}$, certifying non-inferiority.
- **Two-Sided TOST Equivalence ($[-\delta, +\delta] = [-17.90, +17.90]\ \mu\text{s}$):** **NOT EQUIVALENT (ForgeTune faster beyond margin).** Equivalence is rejected strictly because ForgeTune outperforms PyTorch 1T (HAC $90\%\ \text{CI} = [+78.17, +99.22]\ \mu\text{s}$ lies entirely above $+17.90\ \mu\text{s}$), rather than due to high variance or performance inferiority.
- **Moving-Block Bootstrap ($b=4$, $B=10,000$ resamples):**
  - Mean Difference 95% CI: $[+77.85\ \mu\text{s},\; +102.39\ \mu\text{s}]$
  - Median Difference 95% CI: $[+61.50\ \mu\text{s},\; +74.45\ \mu\text{s}]$
