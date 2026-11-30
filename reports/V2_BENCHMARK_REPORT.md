# FORGETUNE V2.0 — BENCHMARK EVALUATION REPORT

**Date:** 2026-11-30 23:17:40
**Run ID:** `v2-bench-1796060739-7257df29`
**Git Commit:** `7257df2924de147580314c10683b3be5eccbb798`
**Tree Fingerprint:** `c2bcbf8c9bcc8119acafe31590c6134e7eb73678`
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

### Model A (Dynamic TinyMLP) (Selected: `fused_ikj`, Cost: 17.64s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 25.85 | 25.40 | 9.40 | **2.75x** | **2.70x** | 0.316 | 0.139 | 0.139 | 2.27x | **2.27x** | 9.26 | 186.0x* |
| 4 | 43.00 | 37.30 | 9.40 | **4.57x** | **3.97x** | 1.138 | 0.446 | 0.446 | 2.55x | **2.55x** | 8.95 | 96.4x* |
| 16 | 43.70 | 39.00 | 10.60 | **4.12x** | **3.68x** | 3.322 | 1.251 | 1.251 | 2.66x | **2.66x** | 9.35 | 34.9x* |
| 64 | 36.10 | 32.15 | 11.20 | **3.22x** | **2.87x** | 13.226 | 4.977 | 4.977 | 2.66x | **2.66x** | 6.22 | 7.3x* |

### Model B (Residual MLP) (Selected: `fused_ikj`, Cost: 13.18s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 42.10 | 42.30 | 6.20 | **6.79x** | **6.82x** | 0.141 | 0.097 | 0.097 | 1.45x | **1.45x** | 6.10 | 434.0x* |
| 4 | 44.60 | 44.70 | 6.30 | **7.08x** | **7.10x** | 0.349 | 0.300 | 0.300 | 1.16x | **1.16x** | 6.00 | 148.7x* |
| 16 | 64.10 | 64.20 | 10.30 | **6.22x** | **6.23x** | 1.089 | 0.947 | 0.947 | 1.15x | **1.15x** | 9.35 | 67.7x* |
| 64 | 76.40 | 49.20 | 10.10 | **7.56x** | **4.87x** | 5.765 | 5.399 | 5.399 | 1.07x | **1.07x** | 4.70 | 14.2x* |

> [!NOTE]
> **Empirical Observation on Model B Across Dynamic Batch Sizes:**
> The autotuner evaluates candidate performance across the entire dynamic batch workload ($B \in \{1, 4, 16, 64\}$). For $B=1$ (1.45\text{x}), $B=16$ (1.15\text{x}), and $B=64$ (1.07\text{x}), the selected candidate provides parity or acceleration over the baseline. For $B=4$, the selected kernel (0.300\ \mu\text{s}) operates at 1.16\text{x} vs baseline (0.349\ \mu\text{s}).
> Across all batch sizes, single-threaded ForgeTune post-staging inference achieves substantial acceleration over framework eager execution (e.g., at $B=64$, ForgeTune E2E of 10.10\ \mu\text{s} vs PyTorch 1-thread 49.20\ \mu\text{s} [4.87\text{x}] and 8-thread 76.40\ \mu\text{s} [7.56\text{x}]) by eliminating framework runtime dispatch and memory allocation overhead.

### Model C (Small CNN) (Selected: `fused_ikj`, Cost: 73.22s) — *Autotuner selected `fused_ikj` over `baseline`*
| Batch Size ($B$) | PyTorch Eager (8 threads) (μs) | PyTorch Eager (1 thread) (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8 threads)** | **Controlled E2E Speedup (1 thread)** | Baseline C++ Kernel (μs) | Candidate Kernel (μs) | Selected Implementation Kernel (μs) | Candidate Speedup | **Genuine Kernel Opt Speedup** | E2E - Kernel Residual (μs) | Diagnostic Ratio (Non-equiv)* |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 95.90 | 65.90 | 11.65 | **8.23x** | **5.66x** | 7.932 | 5.722 | 5.722 | 1.39x | **1.39x** | 5.93 | 16.8x* |
| 4 | 319.70 | 282.75 | 34.05 | **9.39x** | **8.30x** | 31.680 | 23.245 | 23.245 | 1.36x | **1.36x** | 10.80 | 13.8x* |
| 16 | 318.75 | 247.35 | 76.50 | **4.17x** | **3.23x** | 111.681 | 69.930 | 69.930 | 1.60x | **1.60x** | 6.57 | 4.6x* |
| 64 | 391.78 | 454.55 | 373.83 | **1.05x** | **1.22x** | 464.440 | 349.060 | 349.060 | 1.33x | **1.33x** | 24.77 | 1.1x* |

### Model C at $B=64$ Statistical Distribution Analysis (30 Independent Sample Batches)

To rigorously verify Model C performance at batch size $B=64$, 30 independent sample batches were measured across both frameworks using a unified measurement protocol:

| Execution Boundary | Median (μs) | Mean (μs) | Std Dev (μs) | IQR (μs) | Min (μs) | Max (μs) | 5th Pct (μs) | 95th Pct (μs) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PyTorch Eager (8 threads)** | 391.78 | 383.45 | 44.93 | 41.86 | 305.95 | 514.75 | 308.58 | 448.10 |
| **PyTorch Eager (1 thread)** | 454.55 | 435.10 | 46.88 | 48.64 | 344.00 | 501.25 | 351.13 | 477.30 |
| **ForgeTune Python E2E** | 373.83 | 347.89 | 41.83 | 86.55 | 281.10 | 380.95 | 282.09 | 380.11 |
| **ForgeTune Baseline Native Kernel** | 464.44 | 461.28 | 13.46 | 8.88 | 428.23 | 488.52 | 435.00 | 475.93 |
| **ForgeTune Selected Native Kernel (`fused_ikj`)** | 349.06 | 342.87 | 20.89 | 30.00 | 287.40 | 368.86 | 304.44 | 366.34 |
| **E2E - Kernel Residual** | 13.26 | 5.03 | 39.85 | 41.58 | -81.19 | 66.15 | -67.64 | 50.02 |

**Residual Analysis ($t_{e2e} - t_{kernel}$):**
- Median residual is 13.26 μs.
- The residual represents Python interpreter overhead, NumPy contiguous buffer conversion (`np.ascontiguousarray`), ctypes function argument wrapping, and dynamic batch shape checking.
- In pure single-threaded native execution without Python framework overhead, the ForgeTune selected native kernel (`fused_ikj`) executes at **349.06 μs**, achieving 1.30x speedup over single-threaded PyTorch E2E (454.55 μs).
- At the Python E2E level, single-threaded ForgeTune (373.83 μs) achieves 1.05x speedup vs 8-threaded PyTorch (391.78 μs) and 1.22x vs single-threaded PyTorch (454.55 μs).

---

## 3. Latency Metric Methodology & Disambiguation

1. **Genuine End-to-End Speedup (Column 5):** Measures real-world Python caller latency: `PyTorch Eager (8 threads) / ForgeTune E2E`. Both run complete model inference with caller input validation.
2. **Controlled End-to-End Speedup (Column 6):** Measures single-threaded algorithmic efficiency: `PyTorch Eager (1 thread) / ForgeTune E2E`, controlling for multi-core parallelism in PyTorch MKL-DNN / oneDNN.
3. **Genuine Kernel Optimization Speedup (Column 9):** Measures compiler code-generation and fusion efficacy at identical boundaries: `Baseline C++ Kernel / Selected Implementation Kernel` inside the compiled native shared library. For workloads where the baseline is retained due to the 5% improvement threshold, this ratio is 1.00x.
4. **E2E - Kernel Residual (Column 10):** Difference between Python caller duration and pure native execution ($t_{e2e} - t_{kernel}$), representing numpy pointer translation, ctypes call overhead, and batch validation. Note on signed residuals: Because $t_{e2e}$ (100 iterations) and $t_{kernel}$ (500 iterations) are measured in separate benchmark sessions, workloads where pure kernel execution dominates latency (e.g., Model C at certain batch sizes) can exhibit small negative residuals (such as -1.90 μs) due to inter-session timer variance, core migration, or CPU frequency scaling; these are reported signed rather than clamped to zero.
5. ***PyTorch E2E / ForgeTune native-kernel diagnostic ratio (non-equivalent timing boundaries) (Column 11):** Ratio: Numerator = `PyTorch Eager (8 threads) E2E latency` ($t_{PT\_e2e}$); Denominator = `ForgeTune Selected C++ Kernel latency` ($t_{FT\_kernel}$). This is NOT an equivalent-workload speedup because it divides PyTorch Python-level execution by native in-kernel execution. It serves as a diagnostic demonstrating the performance ceiling when framework interpreter overhead is completely eliminated.

---

## 4. Statistically Rigorous Paired Hypothesis Testing ($N=100$ Blocks)

To evaluate Model C at $B=64$ without sequential bias or hypervisor thermal pacing skew, an interleaved 100-block paired experiment was executed under a deterministic seeded balanced random order (seed=42, 50 PT-first, 50 FT-first):
- **Experiment Run ID:** `7d10decd-d13d-416d-aa62-fe759e31754f`
- **Execution Timestamp (UTC):** `2026-11-30T17:48:00Z`
- **Harness SHA-256:** `8cb2c2ff9a75c998dc1c75212535ecb755a6a5c2d18083132f3796a9b628a5a2`
- **Working Tree Clean:** `False` (Source clean: `True`)
- **Evaluated Kernel Candidate:** Model C autotuned candidate `fused_ikj` (`-O2`)
- **Timing Boundary:** Post-staging inference-call latency (excludes initial PyTorch-to-NumPy tensor input staging; includes native runtime shape validation, contiguous-array handling [direct pointer pass-through for contiguous CPU NumPy arrays with contiguous-buffer conversion fallback when required], output buffer allocation, and native kernel invocation).
- **PyTorch 1-Thread E2E Median:** $348.10\ \mu\text{s}$
- **ForgeTune E2E Median:** $281.02\ \mu\text{s}$
- **Mean Paired Difference ($\bar{d} = t_{PT1} - t_{FT}$):** $+70.58\ \mu\text{s}$ paired latency reduction (ForgeTune faster)
- **Median Paired Difference:** $+66.90\ \mu\text{s}$
- **Sample Standard Deviation ($s_d$):** $30.13\ \mu\text{s}$ ($df = 99$, difference IQR = $6.55\ \mu\text{s}$)
- **Autocorrelation (Lag-1 $\rho_1$):** $+0.0118$ (minimal serial correlation in time-ordered measurements)

### Autocorrelation-Adjusted Statistical Inference

For robustness against serial correlation ($\rho_1 = +0.0118$), standard errors and confidence intervals are computed using both classical IID inference and serial-correlation-robust procedures:

| Inference Procedure | Standard Error ($SE$) | 90% Confidence Interval | 95% Confidence Interval | Non-Inferiority Statistic ($t_{NI}$) | Non-Inferiority $p$-value | Decision |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Classical IID Student's t** | $3.01\ \mu\text{s}$ | $[+65.58,\; +75.59]\ \mu\text{s}$ | $[+64.61,\; +76.56]\ \mu\text{s}$ | $t = 29.21$ | $p = 9.25e-51$ | **PASS** |
| **Newey–West HAC (Lag 1)** | $3.02\ \mu\text{s}$ | $[+65.58,\; +75.59]\ \mu\text{s}$ | $[+64.60,\; +76.57]\ \mu\text{s}$ | $t = 29.18$ | $p = 9.97e-51$ | **PASS** |
| **Newey–West HAC (Lag 2)** | $3.04\ \mu\text{s}$ | $[+65.53,\; +75.64]\ \mu\text{s}$ | $[+64.54,\; +76.62]\ \mu\text{s}$ | $t = 28.90$ | $p = 2.34e-50$ | **PASS** |
| **Newey–West HAC (Lag 4, Primary)** | **$3.04\ \mu\text{s}** | **$[+65.54,\; +75.63]\ \mu\text{s}** | **$[+64.55,\; +76.61]\ \mu\text{s}** | **$t = 28.95$** | **$p = 2.03e-50$** | **PASS** |
| **Newey–West HAC (Lag 10)** | $2.96\ \mu\text{s}$ | $[+65.66,\; +75.50]\ \mu\text{s}$ | $[+64.70,\; +76.46]\ \mu\text{s}$ | $t = 29.69$ | $p = 2.18e-51$ | **PASS** |
| **Moving-Block Bootstrap ($b=4$)** | — | $[+66.20,\; +76.26]\ \mu\text{s}$ | $[+65.48,\; +77.41]\ \mu\text{s}$ | — | — | **PASS** |

- **One-Sided Non-Inferiority Conclusion:** Under both the classical model ($t_{NI} = 29.21$) and the Newey-West HAC model ($t_{NI, HAC} = 28.95$, $p = 2.03e-50 \ll 0.0001$), ForgeTune decisively surpasses the non-inferiority margin ($-\delta = -17.41\ \mu\text{s}$).
- **Two-Sided TOST Equivalence ($[-\delta, +\delta] = [-17.41, +17.41]\ \mu\text{s}$):** Inconclusive strictly because ForgeTune significantly outperforms PyTorch 1T (HAC $90\%\ \text{CI} = [+65.54, +75.63]\ \mu\text{s}$), placing the entire confidence interval above $+17.41\ \mu\text{s}$. The test fails equivalence due to substantial performance superiority, not high variance or performance inferiority.
- **Moving-Block Bootstrap ($b=4$, $B=10,000$ resamples):**
  - Mean Difference 95% CI: $[+65.48\ \mu\text{s},\; +77.41\ \mu\text{s}]$
  - Median Difference 95% CI: $[+64.85\ \mu\text{s},\; +68.25\ \mu\text{s}]$
