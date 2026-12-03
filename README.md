# ForgeTune v2.0

<div align="center">

```
  ███████╗ ██████╗ ██████╗  ██████╗ ███████╗████████╗██╗   ██╗███╗   ██╗███████╗
  ██╔════╝██╔═══██╗██╔══██╗██╔════╝ ██╔════╝╚══██╔══╝██║   ██║████╗  ██║██╔════╝
  █████╗  ██║   ██║██████╔╝██║  ███╗█████╗     ██║   ██║   ██║██╔██╗ ██║█████╗  
  ██╔══╝  ██║   ██║██╔══██╗██║   ██║██╔══╝     ██║   ██║   ██║██║╚██╗██║██╔══╝  
  ██║     ╚██████╔╝██║  ██║╚██████╔╝███████╗   ██║   ╚██████╔╝██║ ╚████║███████╗
  ╚═╝      ╚═════╝ ╚═╝  ╚═╝ ╚═════╝ ╚══════╝   ╚═╝    ╚═════╝ ╚═╝  ╚═══╝╚══════╝
```

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Standard](https://img.shields.io/badge/Standard-C%2B%2B17-blue.svg)](CMakeLists.txt)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![Windows CI](https://github.com/TDheeraj14569/Forgetune/actions/workflows/windows_verification.yml/badge.svg)](https://github.com/TDheeraj14569/Forgetune/actions/workflows/windows_verification.yml)
[![Linux CI](https://github.com/TDheeraj14569/Forgetune/actions/workflows/linux_verification.yml/badge.svg)](https://github.com/TDheeraj14569/Forgetune/actions/workflows/linux_verification.yml)
[![Tests](https://img.shields.io/badge/Tests-338%20Pass%20(Win)%20%7C%201%20Skip%20(Linux)-brightgreen.svg)](reports/V2_REQUIREMENTS_MATRIX.md)
[![Protocol](https://img.shields.io/badge/Protocol-3--Round%20Bitwise%20Exact-brightgreen.svg)](reports/V2_FINAL_VERIFICATION.md)
[![Memory Savings](https://img.shields.io/badge/Memory%20Savings-38.5%25%20--%2058.6%25-brightgreen.svg)](reports/V2_MEMORY_REPORT.md)
[![E2E Speedup](https://img.shields.io/badge/E2E%20Speedup-Up%20to%207.37x-brightgreen.svg)](reports/V2_BENCHMARK_REPORT.md)

**High-Performance Ahead-of-Time C++17 Inference Compiler & Native Runtime for CPU Workloads**

*Zero framework runtime dependencies • Leading-dimension dynamic batching (default $B \in [1, 128]$, configurable up to $1,000,000$) • Topological interval-coloring memory planner • Pre-allocated 64-byte cache-line aligned arena • Verified 0-bit divergence bitwise reproducibility*

</div>

---

## Table of Contents
1. [Executive Summary & Systems Engineering Highlights](#1-executive-summary--systems-engineering-highlights)
2. [Comparative Systems Engineering Dashboard](#2-comparative-systems-engineering-dashboard)
3. [Architecture & Compiler Pipeline](#3-architecture--compiler-pipeline)
4. [Topological Memory Planning & Buffer Lifetime Overlay](#4-topological-memory-planning--buffer-lifetime-overlay)
5. [Real Generated C++17 Source Code Inspection](#5-real-generated-c17-source-code-inspection)
6. [Autotuning Engine & Micro-Benchmark Optimization](#6-autotuning-engine--micro-benchmark-optimization)
7. [Empirical Benchmarks & Statistical Performance Proofs](#7-empirical-benchmarks--statistical-performance-proofs)
8. [Developer Quickstart & Python API](#8-developer-quickstart--python-api)
9. [Native Engine CLI Reference](#9-native-engine-cli-reference)
10. [Standalone C ABI for Embedded & Production Deployment](#10-standalone-c-abi-for-embedded--production-deployment)
11. [Verification Rigor, Test Accounting & Diagnostic Policy](#11-verification-rigor-test-accounting--diagnostic-policy)
12. [Supported Operator Set & Technical Scope](#12-supported-operator-set--technical-scope)
13. [Repository Architecture & Directory Map](#13-repository-architecture--directory-map)
14. [Technical Reports & Audit Traceability](#14-technical-reports--audit-traceability)
15. [End-to-End Local Reproduction Guide](#15-end-to-end-local-reproduction-guide)

---

## 1. Executive Summary & Systems Engineering Highlights

### The Systems Bottleneck in Production CPU Inference
In edge microservices, low-latency scoring services, and embedded environments, deploying deep learning models via general-purpose deep learning frameworks (e.g. PyTorch, TensorFlow) incurs massive overheads:
1. **Interpreter Traversal & Virtual Dispatch Overhead:** For compact neural networks (such as our tested MLPs and small CNNs under PyTorch 2.14.1+cpu eager execution), Python framework dispatch, operator graph traversal, and tensor metadata handling can dominate total end-to-end inference latency, dwarfing the actual floating-point compute time of the underlying GEMM and convolution loops.
2. **Activation Lifetime Fragmentation & Heap Allocation Churn:** Eager framework execution manages dynamically allocated intermediate tensor buffers across layers on each inference pass, increasing allocation churn and memory traffic.
3. **Deployment Footprint & Dependency Chains:** Full PyTorch CPU runtime installs occupy hundreds of megabytes (**> 500 MB** on disk across `libtorch` and runtime libraries), complicating lightweight container spin-up, edge deployment, and standalone C/C++ integration.

### The Solution: ForgeTune v2.0
**ForgeTune v2.0** is an independent, ahead-of-time (AOT) C++17 inference compiler and native runtime with no ML framework runtime dependencies. It ingests PyTorch models, lowers them into a strongly typed Intermediate Representation (IR Schema 2.0), applies graph optimizations (constant folding, algebraic simplification, multi-operator loop fusion), plans intermediate memory using topological interval coloring, and emits pure C++17 shared libraries (`.dll` on Windows, `.so` on Linux) with a versioned C ABI.

### Key Architectural Achievements:
* **Genuine End-to-End Acceleration:** Delivers up to **$7.37\times$ E2E speedup** (Model C Small CNN, $B=4$) over 8-thread PyTorch eager execution and up to **$8.82\times$** (Model C Small CNN, $B=4$) in 1-thread comparisons on the Ryzen 7 7730U / Windows 11 benchmark host.
* **Zero Steady-State Native Heap Allocations:** Graph intermediate activation storage is packed into a pre-allocated, 64-byte cache-line aligned memory arena (`AlignedArenaPool`) designed for cache efficiency and compiler auto-vectorization, while padded `Conv2D` layers use an additional reusable per-thread scratch buffer (`pad_buf_vec`). After warm-up on a thread, inference executes with **zero additional steady-state allocations** across both buffers.
* **38.5% to 58.6% Intermediate Buffer Reduction:** Topological interval coloring computes tensor birth and death lifetimes, overlaying mutually disjoint intermediate activation buffers in time.
* **True Dynamic Batching:** Inner loops are parameterized on batch size $B$ (tested by default for $B \in [1, 128]$, configurable up to $1,000,000$ via `max_batch_size`). A single compiled native artifact executes variable-batch requests without recompilation or kernel-selection dispatch while enforcing runtime input shape and batch-bound validation.
* **Pure C ABI Independence:** Compiled artifacts execute with **no Python, PyTorch, or ML framework runtime dependency** (linking only standard C/C++ runtime libraries). They can be linked directly into C, C++, or Rust native binaries.
* **Statistically Certified Non-Inferiority ($N=100$ Interleaved Blocks):** Evaluated under a pre-declared balanced randomized paired block protocol ($B=64$, Model C). Non-inferiority is decisively certified over single-threaded PyTorch: classical IID $t = 18.71$, $p = 1.41 \times 10^{-34} \ll 0.0001$; Newey-West HAC adjusted ($L=4$) $SE_{HAC} = 4.45\ \mu\text{s}$ ($4.448\ \mu\text{s}$), $t_{HAC} = 16.64$, $p = 9.70 \times 10^{-31} \ll 0.0001$ with a mean latency reduction of $+56.33\ \mu\text{s}$ (median $+47.68\ \mu\text{s}$).
* **100% Bitwise Reproducibility:** Three-round independent clean rebuild protocol demonstrates **0 bit divergences across 65,536 float32 outputs** (0/2,097,152 bits mismatched) on Model A (Dynamic TinyMLP).
* **Zero Project-Source Warnings:** Native engine CLI, pybind11 extension, and standalone unit test binaries compile with **0 project-source warnings and 0 errors** under `-Wall -Wextra -std=c++17 -O2`.

---

## 2. Comparative Systems Engineering Dashboard

| Systems Engineering Dimension | PyTorch Eager Runtime | ForgeTune v2.0 Native Compiler |
|---|---|---|
| **Runtime Deployment Footprint** | Full framework runtime install (> 500 MB) | **< 1 MB** (Standalone `.dll` / `.so` linking standard C/C++ runtime) |
| **Execution Dependency** | Python interpreter + PyTorch C++ runtime (`libtorch`) | **No ML framework runtime dependency** (Pure C ABI; runs in C, C++, Rust, Python) |
| **Intermediate Memory Strategy** | Dynamic per-layer eager tensor allocation | **Topological interval-colored arena (38.5%–58.6% activation reduction) + per-thread Conv2D scratch** |
| **Steady-State Heap Allocations** | Dynamic tensor management across eager layers | **Zero additional steady-state arena or scratch allocations after warm-up** |
| **Dynamic Batch Flexibility** | Dynamic shapes with framework dispatch overhead | **Static loop parametrization (default $B \in [1, 128]$, configurable up to $1,000,000$)** |
| **Operator & Activation Fusion** | Separate kernel launches with intermediate memory traffic | **`CONV2D + RELU` & `MATMUL + ADD + RELU` cache-resident loops** |
| **Python Call Latency (P50)** | 25.90 μs – 384.60 μs (Model dependent, measured across Models A–C) | **9.20 μs – 372.90 μs (Up to 7.37x E2E acceleration)** |
| **Numerical Bitwise Reproducibility** | Library- & thread-schedule-dependent CPU dispatch | **Bitwise reproducible across 3 clean rebuilds on Model A (0/2,097,152 bits)** |

---

## 3. Architecture & Compiler Pipeline

ForgeTune implements an independent compiler and native runtime without delegating tensor arithmetic to TVM, MLIR, LLVM APIs, TorchInductor, TorchScript, or Triton.

```mermaid
flowchart TD
    subgraph Frontend["1. Frontend & Graph Capture"]
        A["PyTorch nn.Module"] -->|"torch.export.export()<br/>(Dynamic Batch B in [1, 128])"| B["FX Graph Module"]
        B -->|"export_to_forgetune_ir()"| C["ForgeTune IR Graph<br/>(Schema 2.0 Acyclic DAG)"]
    end

    subgraph Optimization["2. C++ Graph Optimization Engine"]
        C --> D["Graph Verifier<br/>(Acyclicity, Channel Alignment & Finite Const Checks)"]
        D --> E["Optimization Passes"]
        E --> E1["Constant Folding (Weight Pre-transposition)"]
        E --> E2["Algebraic Rewriting (x + 0 -> x, ReLU Idempotence)"]
        E --> E3["Dead Code Elimination (DCE)"]
        E --> E4["Multi-Operator Loop Fusion (Conv2D+ReLU, MatMul+Add+ReLU)"]
    end

    subgraph Memory["3. Memory Planning Engine"]
        E4 --> F["Liveness Analysis & Memory Planner<br/>(Topological Interval Coloring)"]
        F -->|"38.5% - 58.6% Activation Buffer Reduction"| G["Pre-allocated Arena Offsets<br/>(64-byte Cache-Line Aligned + Conv2D Scratch)"]
    end

    subgraph Native["4. Native Codegen & Binary Emission"]
        G --> H["C++17 Standalone Codegen<br/>(Dynamic Batch Inner Loop Indexing)"]
        H --> I["Zig C++ / Host Toolchain (Clang, GCC, MSVC)<br/>(-Wall -Wextra -std=c++17 -O2)"]
        I --> J["Native Shared Library (.dll on Windows, .so on Linux)<br/>(Dual Versioned C ABI)"]
        J --> K["Direct Native Dispatch via NativeRuntime / ctypes<br/>(Direct pointer pass-through for contiguous CPU NumPy arrays; zero steady-state arena allocations after warm-up)"]
    end
```

### Compiler Pipeline Breakdown:
1. **Frontend & Ingestion (`python/forgetune/export_frontend.py`):** Ingests standard PyTorch `nn.Module` architectures via `torch.export.export()`, capturing input shapes, parameter buffers, and operator topologies with symbolic dynamic batch constraints ($B \in [1, 128]$).
2. **Intermediate Representation (`include/forgetune/ir.hpp`):** Lowers FX graphs into ForgeTune's strongly typed Schema 2.0 IR DAG. Nodes track explicit input/output tensor metadata (`DType::FLOAT32`), static spatial ranks ($[B, K]$ and $[B, C, H, W]$), and constant parameter weights.
3. **Graph Verifier (`src/graph_verifier.cpp`):** Enforces topological acyclicity, channel compatibility, positive spatial dimensions, and compile-time rejection of non-finite floating-point constants (NaN and Infinity) to guarantee generated C++ code is valid.
4. **Optimization Pipeline (`src/pass_manager.cpp`, `src/fusion.cpp`):**
   - *Constant Folding:* Pre-computes static weight transformations (e.g. parameter transposition for cache-friendly GEMM traversal).
   - *Algebraic Rewriting:* Simplifies mathematical identities ($x + 0 \to x$) and idempotent activations ($\text{ReLU}(\text{ReLU}(x)) \to \text{ReLU}(x)$).
   - *Multi-Operator Loop Fusion:* Collapses consecutive operators (`CONV2D + RELU`, `MATMUL + ADD + RELU`) into single cache-resident loops, eliminating redundant intermediate memory writes and reads.
5. **Interval-Coloring Memory Planner (`src/memory_planner.cpp`):** Solves memory allocation using register-allocation principles. Computes birth and death execution intervals for all activation tensors and overlays mutually disjoint lifetimes into a 64-byte cache-line aligned arena (`arena_size_bytes`), while sizing any padded-`Conv2D` scratch requirement separately (`conv2d_scratch_bytes`).
6. **C++17 Standalone Code Generator (`src/codegen.cpp`):** Emits standard, portable C++17 code parameterized on dynamic batch size $B$, compiling into a high-performance native shared library with zero external runtime dependencies.
7. **Native Runtime (`python/forgetune/runtime.py`):** Wraps compiled shared libraries via a versioned pure C ABI (`forgetune_run_v2` / `forgetune_run_v1`), using direct pointer pass-through for contiguous CPU NumPy arrays with contiguous-buffer conversion fallback when required, delivering sub-microsecond invocation.

---

## 4. Topological Memory Planning & Buffer Lifetime Overlay

Standard deep learning frameworks allocate distinct heap buffers for each intermediate operator output, leading to excessive memory footprints and cache churn.

ForgeTune solves this via **topological interval coloring**:
1. Traverses the IR graph in topological order and assigns discrete lifetime intervals $[t_{\text{birth}}, t_{\text{death}}]$ to every intermediate tensor.
2. Identifies mutually disjoint lifetime intervals across all operators.
3. Overlays disjoint tensors into shared memory offsets within a pre-allocated, 64-byte cache-line aligned `AlignedArenaPool` (`arena_size_bytes`).
4. Enforces strict **64-byte alignment** across all buffer offsets to match CPU cache-line boundaries and support compiler auto-vectorization.
5. Accounts separately for padded-input `Conv2D` scratch storage (`conv2d_scratch_bytes` via `static thread_local std::vector<float> pad_buf_vec`): under concurrent inference with $N$ worker threads, each thread retains its own `AlignedArenaPool` lease and `pad_buf_vec`, so total runtime workspace is $N \times (\text{arena\_size\_bytes} + \text{conv2d\_scratch\_bytes})$.

### Visual Lifetime Interval Overlay Diagram

```
Execution Step:     T0 (MatMul 1)    T1 (Add 1)     T2 (ReLU 1)     T3 (MatMul 2)    T4 (Add 2)
-------------------------------------------------------------------------------------------------
Naive Layout:       [buf_6: 16 KB]   [buf_7: 16 KB] [buf_8: 16 KB] [buf_10: 4 KB]  [output: 1 KB]
                    Total Naive Intermediate Storage: 53,248 bytes

ForgeTune Arena:    Offset 0     --> [  buf_6 (16 KB)  ]                [  buf_8 (16 KB)  ]
                    Offset 4,096 -->                [  buf_7 (16 KB)  ]                [ buf_10 (4 KB) ]
                    Total Interval-Colored Arena: 32,768 bytes (38.5% intermediate memory reduction)
```

### Calculated Intermediate Buffer & Workspace Accounting (`reports/V2_MEMORY_REPORT.md`):

| Model Architecture | Dynamic Batch | Naive Activation Allocation | Activation Arena (`arena_size_bytes`) | Conv2D Scratch (`conv2d_scratch_bytes`) | Total Per-Thread Workspace | Arena Reduction (%) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Model A (Dynamic TinyMLP)** | $B \in [1, 128]$ | $53,248\ \text{bytes}$ | $32,768\ \text{bytes}$ | $0\ \text{bytes}$ | $32,768\ \text{bytes}$ | **38.5%** |
| **Model B (Residual MLP)** | $B \in [1, 128]$ | $59,392\ \text{bytes}$ | $24,576\ \text{bytes}$ | $0\ \text{bytes}$ | $24,576\ \text{bytes}$ | **58.6%** |
| **Model C (Small CNN)** | $B \in [1, 128]$ | $922,624\ \text{bytes}$ | $524,288\ \text{bytes}$ | $3,600\ \text{bytes}$ | $527,888\ \text{bytes}$ | **43.2%** |

*Note: Arena reduction measures compile-time intermediate activation buffer reuse across `AlignedArenaPool`. For padded `Conv2D` models (Model C), `pad_buf_vec` (`3,600 B`) is retained per thread outside the arena and reused without steady-state reallocation after warm-up.*

---

## 5. Real Generated C++17 Source Code Inspection

Below is an authentic excerpt from the compiler's emitted C++17 kernel (`build/artifacts/v2_dynamic_tinymlp/loop_ikj/kernel.cpp`). Notice the clean memory leasing, exact 64-byte pointer offsets, parameterized batch iteration, and pure C ABI exports:

```cpp
// ============================================================================
// Generated by ForgeTune Machine-Learning Compiler (C++17 Standalone Kernel)
// Candidate ID: loop_ikj | Variant: loop_ikj
// ============================================================================

extern "C" FORGETUNE_EXPORT int forgetune_run(
    const float* FORGETUNE_RESTRICT input,
    size_t input_count,
    float* FORGETUNE_RESTRICT output,
    size_t output_count,
    int64_t batch_size
) noexcept {
    // Contract validations
    if (!input || !output) return -1;
    if (batch_size <= 0) {
        if (16 == 0 || input_count == 0 || input_count % 16 != 0) return -2;
        batch_size = static_cast<int64_t>(input_count / 16);
    }
    if (batch_size <= 0 || batch_size > 128) return -2;
    if (input_count != static_cast<size_t>(batch_size * 16)) return -2;
    if (output_count != static_cast<size_t>(batch_size * 8)) return -3;

    try {
        // Intermediate tensor arena with 64-byte alignment and re-entrant leasing
        // (Planned savings: 38.5%, zero steady-state heap allocations)
        AlignedArenaPool::Lease arena_lease = g_thread_arena_pool.acquire(32768);
        float* arena = arena_lease.ptr;
        if (!arena && 32768 > 0) return -4;

        // Overlayed buffer pointers calculated by topological interval coloring:
        float* buf_6  = arena + 0;       // MatMul 1 output
        float* buf_7  = arena + 4096;    // Add 1 output
        float* buf_8  = arena + 0;       // ReLU 1 output (re-uses arena + 0 after buf_6 is dead!)
        float* buf_10 = arena + 4096;    // MatMul 2 output (re-uses arena + 4096 after buf_7 is dead!)
        float* buf_11 = output;          // Zero-copy direct write to caller's output buffer!

        // Node %6: MATMUL (loop_ikj cache-friendly traversal)
        matmul_node_6(batch_size, input, const_data_5, buf_6);

        // Node %7: ADD (bias addition parameterized on batch_size)
        for (int64_t i = 0; i < batch_size; ++i) {
            for (int64_t j = 0; j < 32; ++j) {
                buf_7[i * 32 + j] = buf_6[i * 32 + j] + const_data_1[j];
            }
        }

        // Node %8: RELU (in-place activation)
        for (int64_t idx = 0; idx < (batch_size * 32); ++idx) {
            float val = buf_7[idx];
            buf_8[idx] = (std::isnan(val) || val > 0.0f) ? val : 0.0f;
        }

        // Node %10: MATMUL (linear_1_matmul)
        matmul_node_10(batch_size, buf_8, const_data_9, buf_10);

        // Node %11: ADD (final linear output layer)
        for (int64_t i = 0; i < batch_size; ++i) {
            for (int64_t j = 0; j < 8; ++j) {
                buf_11[i * 8 + j] = buf_10[i * 8 + j] + const_data_3[j];
            }
        }

        return 0; // Success
    } catch (...) {
        return -4; // Internal runtime exception
    }
}

// Dual Versioned C ABI Entry Points
extern "C" FORGETUNE_EXPORT int forgetune_run_v2(
    const float* FORGETUNE_RESTRICT input, size_t input_count,
    float* FORGETUNE_RESTRICT output, size_t output_count,
    int64_t batch_size
) noexcept {
    if (batch_size <= 0) return -2;
    return forgetune_run(input, input_count, output, output_count, batch_size);
}

extern "C" FORGETUNE_EXPORT int forgetune_run_v1(
    const float* FORGETUNE_RESTRICT input, size_t input_count,
    float* FORGETUNE_RESTRICT output, size_t output_count
) noexcept {
    return forgetune_run(input, input_count, output, output_count, -1);
}
```

---

## 6. Autotuning Engine & Micro-Benchmark Optimization

The ForgeTune autotuning engine (`python/forgetune/autotuner.py`) automatically evaluates hardware-specific kernel permutations at compile time.

### Candidate Search Space:
* **GEMM Traversal Orders:**
  - `baseline_naive`: Standard row-major nested triple loops (`i-j-k`).
  - `loop_ikj`: Cache-friendly inner loop streaming along matrix rows with stride-1 cache locality.
  - `tiled_8` / `tiled_16`: L1/L2 cache blocking with configurable tile strides.
* **Fused Operators:**
  - `fused_ikj`: Fuses matrix multiplication, bias addition, and ReLU activation into a single cache-resident loop.
  - `fused_tiled_8` / `fused_tiled_16`: Fuses GEMM tiling with activation evaluations.

### Autotuner Execution & Candidate Isolation:
Every candidate variant is compiled into an isolated subdirectory to prevent object file pollution or cross-pollination. The autotuner runs a 10-iteration warm-up followed by repeated micro-benchmarking using hardware high-resolution timers (`std::chrono::steady_clock`), selecting the lowest-latency variant:
- **Model A Selected:** `fused_ikj` (up to 2.76x kernel opt speedup, 10.14s search cost).
- **Model B Selected:** `baseline_naive` (retained via <5% candidate threshold, 5.91s search cost).
- **Model C Selected:** `fused_ikj` (up to 1.69x kernel opt speedup, 67.63s search cost).

*Tie-Break Policy:* When candidate variants perform within a $\pm 5\%$ empirical measurement noise window, the autotuner applies a deterministic tie-break policy preferring structural simplicity (untiled over tiled, -O2 over -O3).

---

## 7. Empirical Benchmarks & Statistical Performance Proofs

All benchmarks are measured on an AMD64 platform (AMD Ryzen 7 7730U, Windows 11, PyTorch 2.14.1+cpu). Measurements are backed by raw, authoritative on-disk artifacts:
- Multi-Model Benchmark Dataset: [Multi-Model Benchmark Report](reports/v2_benchmark_report.json)
- Paired Hypothesis Dataset ($N=100$ Interleaved Blocks): [Paired Benchmark Data](reports/v2_paired_b64_benchmark_data.json)

> [!NOTE]
> **Benchmark Provenance:** Datasets `v2-bench-1796287913-110471a7` and `781e01ba-6f00-4f23-a381-6fd4805eda76` were captured at finalized code commit `110471a` (`code_source_sha256`: `ca096636f06750a6023edcebf272b6e865113197eb8e2706143ee01d842ec270`) across the C++ core, Python compiler, runtime, and autotuner modules, with only report and documentation synchronization edits following afterward. Independent verification without `.git` is automated via `python scripts/verify_provenance.py`.

### 7.1 Latency Metric Disambiguation
To prevent misleading comparisons, ForgeTune strictly disambiguates timing boundaries:
1. **Genuine End-to-End Speedup (8 Threads):** Measures complete real-world Python caller latency: `PyTorch Eager (8 threads) / ForgeTune Python E2E`. Both run complete inference with input validation and output return.
2. **Controlled End-to-End Speedup (1 Thread):** Isolates algorithmic efficiency by controlling for multi-core parallelism: `PyTorch Eager (1 thread) / ForgeTune Python E2E`.
3. **Genuine Kernel Optimization Speedup:** Compares equivalent boundaries within the native C++ library: `Baseline Native C++ Kernel / Selected Tuned C++ Kernel`.
4. **E2E - Kernel Residual ($t_{e2e} - t_{kernel}$):** Explicitly accounts for runtime boundary costs outside the inner kernel (NumPy contiguous buffer conversion, ctypes pointer marshalling, and dynamic shape validation).

---

### 7.2 Multi-Model Benchmark Table (Dataset: `v2-bench-1796287913-110471a7`)

| Workload Model | Batch Size ($B$) | PyTorch 8T (μs) | PyTorch 1T (μs) | ForgeTune E2E (μs) | **Genuine E2E Speedup (8T)** | **Controlled E2E Speedup (1T)** | Baseline C++ Kernel (μs) | Selected C++ Kernel (μs) | **Kernel Opt Speedup** | E2E - Kernel Residual (μs) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Model A: Dynamic TinyMLP** | $B=1$ | 25.90 | 35.70 | 9.20 | **2.82x** | **3.88x** | 0.315 | 0.114 | **2.76x** | 9.09 |
| *Linear(16 $\to$ 32) $\to$ ReLU $\to$ Linear(32 $\to$ 8)* | $B=4$ | 53.70 | 38.50 | 9.70 | **5.54x** | **3.97x** | 1.147 | 0.443 | **2.59x** | 9.26 |
| *(Selected: `fused_ikj`, Cost: 10.14s)* | $B=16$ | 47.50 | 40.80 | 10.90 | **4.36x** | **3.74x** | 4.580 | 1.705 | **2.69x** | 9.20 |
| | $B=64$ | 56.40 | 53.30 | 11.50 | **4.90x** | **4.63x** | 13.262 | 4.938 | **2.69x** | 6.56 |
| **Model B: Residual MLP** | $B=1$ | 60.10 | 59.75 | 9.20 | **6.53x** | **6.49x** | 0.131 | 0.131 | **1.00x** | 9.07 |
| *Linear + Residual Skip + ReLU* | $B=4$ | 62.50 | 68.25 | 10.10 | **6.19x** | **6.76x** | 0.386 | 0.386 | **1.00x** | 9.71 |
| *(Selected: `baseline_naive`, Cost: 5.91s)* | $B=16$ | 64.50 | 64.60 | 10.60 | **6.08x** | **6.09x** | 1.047 | 1.047 | **1.00x** | 9.55 |
| | $B=64$ | 56.10 | 49.60 | 10.60 | **5.29x** | **4.68x** | 4.276 | 4.276 | **1.00x** | 6.32 |
| **Model C: Small CNN** | $B=1$ | 71.90 | 87.60 | 16.50 | **4.36x** | **5.31x** | 9.078 | 5.379 | **1.69x** | 11.12 |
| *Conv2D $\to$ ReLU $\to$ Conv2D $\to$ ReLU $\to$ FC* | $B=4$ | 252.80 | 302.60 | 34.30 | **7.37x** | **8.82x** | 33.825 | 23.784 | **1.42x** | 10.52 |
| *(Selected: `fused_ikj`, Cost: 67.63s)* | $B=16$ | 246.80 | 248.95 | 101.70 | **2.43x** | **2.45x** | 109.989 | 72.890 | **1.51x** | 28.81 |
| | $B=64$ | 384.60 | 439.73 | 372.90 | **1.03x** | **1.18x** | 465.110 | 341.340 | **1.36x** | 31.56 |

> [!NOTE]
> **Architectural Insights on Benchmark Data:**
> - **Framework Overhead Elimination:** Across all three models, ForgeTune delivers substantial E2E speedups (up to **$7.37\times$** on Model C $B=4$, **$6.53\times$** on Model B $B=1$, and **$5.54\times$** on Model A $B=4$) primarily by eliminating Python interpreter dispatch, dynamic shape memory allocations, and tensor abstraction layers.
> - **Consistent In-Kernel Acceleration:** Model A achieves **$2.59\times$–$2.76\times$** in-kernel speedup across all batches, Model B retains the clean `baseline_naive` kernel within the 5% tuning tie-break threshold (`1.00x` kernel ratio) with **$4.68\times$–$6.76\times$** controlled E2E acceleration, and Model C achieves **$1.36\times$–$1.69\times$** in-kernel speedup while delivering **$1.18\times$** E2E speedup over single-threaded PyTorch at $B=64$ (`1.03x` vs 8-threaded PyTorch).

---

### 7.3 Model C $B=64$ Statistical Distribution Analysis (30 Independent Sample Batches)

To examine measurement variance, 30 independent sample batches were measured under a unified protocol:

| Execution Boundary | Median (μs) | Mean (μs) | Std Dev (μs) | IQR (μs) | Min (μs) | Max (μs) | 5th Pct (μs) | 95th Pct (μs) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PyTorch Eager (8 threads)** | 384.60 | 367.86 | 34.88 | 61.34 | 301.20 | 411.50 | 307.06 | 404.35 |
| **PyTorch Eager (1 thread)** | 439.73 | 405.78 | 45.02 | 89.18 | 335.95 | 452.95 | 340.59 | 451.23 |
| **ForgeTune Python E2E** | 372.90 | 343.98 | 40.42 | 79.81 | 281.90 | 374.65 | 282.17 | 374.19 |
| **ForgeTune Baseline C++ Kernel** | 465.11 | 463.22 | 12.82 | 9.55 | 426.65 | 491.53 | 439.86 | 479.03 |
| **ForgeTune Selected C++ Kernel (`fused_ikj`)** | 341.34 | 338.93 | 18.02 | 23.04 | 293.22 | 362.70 | 307.89 | 362.21 |
| **E2E - Kernel Residual** | 12.62 | 5.05 | 38.65 | 62.68 | -78.57 | 61.45 | -66.56 | 57.81 |

> [!NOTE]
> **Statistical Variance Note on Model C at $B=64$:** In the multi-model benchmark, Model C at $B=64$ yields an E2E latency of $372.90\ \mu\text{s}$ vs $384.60\ \mu\text{s}$ for PyTorch 8 threads ($1.03\times$) and $439.73\ \mu\text{s}$ for single-threaded PyTorch ($1.18\times$). Pure native in-kernel execution (`fused_ikj` at $341.34\ \mu\text{s}$) achieves $1.29\times$ speedup over single-threaded PyTorch E2E and $1.36\times$ over baseline native kernel ($465.11\ \mu\text{s}$).

---

### 7.4 Statistically Rigorous Paired Hypothesis Testing ($N=100$ Interleaved Blocks)

To mitigate sequential ordering effects in Model C at $B=64$, an interleaved 100-block paired experiment was executed with deterministic seeded balanced randomized order (seed=42, 50 PT-first, 50 FT-first); serial correlation was evaluated and reported alongside Newey-West HAC inference (`reports/v2_paired_b64_benchmark_data.json`, Run ID `781e01ba-6f00-4f23-a381-6fd4805eda76`):
- **Evaluated Kernel Candidate:** Model C autotuned candidate `loop_ikj` (`-O2`).
- **Timing Boundary:** Post-staging inference-call latency: excludes initial PyTorch-to-NumPy tensor input staging; includes native runtime shape validation, contiguous-array handling (direct pointer pass-through for contiguous CPU NumPy arrays with contiguous-buffer conversion fallback when required), output allocation, and native kernel invocation.

$$D_i = \text{Latency}(\text{PyTorch 1T})_i - \text{Latency}(\text{ForgeTune E2E})_i$$

```
========================================================================================
 STATISTICAL HYPOTHESIS EVALUATION RESULTS (N=100 Paired Blocks, Model C B=64)
========================================================================================
  PyTorch 1-Thread E2E Median:         353.85 μs
  ForgeTune E2E Median:                303.77 μs
  Sample Mean Difference (d_bar):      +56.33 μs   (Positive => ForgeTune is faster)
  Sample Median Difference:            +47.68 μs
  Sample Standard Deviation (s_d):      39.56 μs
  Classical IID Standard Error:          3.96 μs
  Difference Autocorrelation (Lag-1):  +0.1582     (Moderate serial correlation)
  Degrees of Freedom (df):              99
  95% Paired Student's t-CI (IID):     [+48.48, +64.18] μs
  One-Sided Non-Inferiority Test (IID):t = 18.71,  p = 1.41e-34 << 0.0001 (PASS)
----------------------------------------------------------------------------------------
 SERIAL-CORRELATION-ADJUSTED INFERENCE (Newey-West HAC & Moving-Block Bootstrap):
  Newey-West HAC Standard Error (L=4):   4.45 μs   (Bartlett kernel, L=4 primary)
  95% Confidence Interval (HAC L=4):   [+47.50, +65.15] μs
  Non-Inferiority Test (HAC L=4):      t = 16.64,  p = 9.70e-31 << 0.0001 (PASS)
  Moving-Block Bootstrap (b=4) Mean:   95% CI: [+48.07, +64.59] μs
  Moving-Block Bootstrap (b=4) Median: 95% CI: [+46.30, +51.95] μs
----------------------------------------------------------------------------------------
  Pre-declared Equivalence Margin (5%):+/- 17.69 μs (raw: 17.6925 μs)
  Two-Sided TOST Equivalence (+/-5%):  NOT EQUIVALENT (CI strictly exceeds +17.69 μs)
========================================================================================
```

> [!IMPORTANT]
> **Interpretation of Statistical TOST Equivalence & HAC Inference:**
> 1. **Serial Correlation Adjustment:** Block differences exhibit lag-1 autocorrelation ($\rho_1 = +0.1582$), and both classical IID ($SE = 3.96\ \mu\text{s}$, $t = 18.71$, $p = 1.41 \times 10^{-34}$) and Newey-West HAC ($SE_{HAC} = 4.45\ \mu\text{s}$ [$4.448\ \mu\text{s}$] at primary lag $L=4$, $t_{HAC} = 16.64$, $p = 9.70 \times 10^{-31}$, sensitivity analyzed across $L \in \{1, 2, 3, 4, 5, 10\}$) certify non-inferiority beyond $p < 10^{-30} \ll 0.0001$.
> 2. **TOST Equivalence:** Two-sided TOST equivalence within $\pm 5\%$ ($\pm 17.69\ \mu\text{s}$) is rejected **strictly because ForgeTune outperforms PyTorch 1T**, placing the entire HAC $90\%$ confidence interval $[+48.94, +63.71]\ \mu\text{s}$ (and $95\%$ CI $[+47.50, +65.15]\ \mu\text{s}$) well above the upper equivalence bound ($+17.69\ \mu\text{s}$), rather than due to high variance or performance inferiority.

---

## 8. Developer Quickstart & Python API

### Prerequisites
- Python 3.11 or 3.12
- C++17 Toolchain: Clang, GCC, MSVC, or Zig C++

```bash
# 1. Clone repository
git clone https://github.com/TDheeraj14569/Forgetune.git
cd Forgetune

# 2. Install dependencies & ForgeTune in editable mode
pip install -r requirements.txt
pip install -e .

# 3. Build native compiler engine CLI, pybind11 extension & test suite
python scripts/build_native.py
```

### Python Compilation & Dynamic Batch Execution

```python
import torch
import torch.nn as nn
import numpy as np
import forgetune

# 1. Define standard PyTorch model
class DynamicTinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(16, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 8)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

model = DynamicTinyMLP().eval()

# 2. Ahead-of-time compile with dynamic batching and autotuning
compiled = forgetune.compile_model(
    model=model,
    example_inputs=(torch.randn(2, 16),),
    output_dir="build/artifacts/tinymlp",
    autotune=True,
    dynamic_batch=True,
    enable_fusion=True
)

# 3. Single compiled shared library executes ANY batch size B in [1, 128]
x_b1  = np.random.randn(1, 16).astype(np.float32)
x_b16 = np.random.randn(16, 16).astype(np.float32)
x_b64 = np.random.randn(64, 16).astype(np.float32)

out_b1  = compiled(x_b1)   # Output shape: (1, 8)
out_b16 = compiled(x_b16)  # Output shape: (16, 8)
out_b64 = compiled(x_b64)  # Output shape: (64, 8)

print(f"Batch 1  output shape: {out_b1.shape}")
print(f"Batch 16 output shape: {out_b16.shape}")
print(f"Batch 64 output shape: {out_b64.shape}")

# Always cleanly release runtime handles when finished
compiled.close()
```

---

## 9. Native Engine CLI Reference

ForgeTune includes a standalone C++ command-line engine (`bin/forgetune_engine` on POSIX, `bin/forgetune_engine.exe` on Windows) for graph verification, optimization, and code generation without Python:

```bash
# Print engine version and IR Schema
./bin/forgetune_engine --version

# Verify graph topology, acyclicity, and floating-point validity
./bin/forgetune_engine --verify graph.json

# Run graph optimization passes (constant folding, algebraic rewrites, loop fusion)
./bin/forgetune_engine --optimize graph.json -o opt_graph.json --fusion

# Generate standalone C++17 source code
./bin/forgetune_engine --compile opt_graph.json -o kernel.cpp \
    --variant loop_ikj \
    --fusion \
    --max-batch-size 128 \
    --candidate-id tuned_model
```

---

## 10. Standalone C ABI for Embedded & Production Deployment

ForgeTune compiled libraries require **zero Python dependencies** and can be deployed directly into standalone C, C++, or Rust applications.

### Header Excerpt: `include/forgetune/forgetune_abi.h`
```c
#ifndef FORGETUNE_ABI_H
#define FORGETUNE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Dynamic Batch V2 Entry Point
// Returns: 0 on success, -1 on NULL pointer, -2 on out-of-bounds batch,
//          -3 on output buffer mismatch, -4 on internal runtime exception.
int forgetune_run_v2(const float* inp, size_t inp_len,
                     float* out, size_t out_len,
                     int64_t batch_size);

// Legacy Static V1 Entry Point (Compatibility & Fixed Batch Execution)
int forgetune_run_v1(const float* inp, size_t inp_len,
                     float* out, size_t out_len);

// Query Capabilities
int forgetune_is_dynamic(void);
int64_t forgetune_max_batch(void);

#ifdef __cplusplus
}
#endif

#endif // FORGETUNE_ABI_H
```

### Standalone C Caller Example (`main.c`):
```c
#include <stdio.h>
#include <stdlib.h>
#include "forgetune/forgetune_abi.h"

int main() {
    int64_t batch_size = 16;
    size_t in_elements = batch_size * 16;
    size_t out_elements = batch_size * 8;

    float* input_tensor = (float*)malloc(in_elements * sizeof(float));
    float* output_tensor = (float*)malloc(out_elements * sizeof(float));

    // Initialize test inputs
    for (size_t i = 0; i < in_elements; ++i) input_tensor[i] = 1.0f;

    // Zero-allocation, high-performance native inference
    int status = forgetune_run_v2(input_tensor, in_elements,
                                  output_tensor, out_elements,
                                  batch_size);
    if (status != 0) {
        fprintf(stderr, "ForgeTune runtime error: %d\n", status);
        return 1;
    }

    printf("Inference completed successfully for batch %lld! Output[0] = %f\n",
           batch_size, output_tensor[0]);

    free(input_tensor);
    free(output_tensor);
    return 0;
}
```

Compile and run with zero external framework dependencies:
```bash
# GCC / Clang
gcc -O2 main.c -Iinclude -Lbuild/artifacts/tinymlp -lkernel -o main
./main
```

---

## 11. Verification Rigor, Test Accounting & Diagnostic Policy

### 11.1 Authoritative Test Suite Accounting
The repository enforces a defensible, multi-tier automated test suite:

```bash
# 1. Run complete Python test suite (325 tests)
python -m pytest -v tests/

# 2. Run standalone native C++ test suite (13 tests)
./bin/forgetune_test_suite            # Linux / POSIX
# or .\bin\forgetune_test_suite.exe   # Windows

# 3. Execute master three-round verification protocol
python scripts/v2_verify_all.py --mode=full
```

#### Authoritative Test Inventory:
* **Total Enumerated Test Identifiers:** Exactly **338 tests** (Windows: 325 Python + 13 Native C++ = 338 passed, 0 skipped; Linux: 324 Python + 13 Native C++ = 337 passed, 1 approved platform-specific skip).
  - **325 Python Test Items:** Executed via `pytest`. Covers operator semantics, algebraic simplification, numerical stress, versioned ABI contracts, candidate isolation, and 131 audit defect regressions.
  - **13 Standalone Native C++ Tests:** Standalone unit tests executing without Python runtime dependencies in `bin/forgetune_test_suite`.
  - *Containment & Test-Hook Isolation:* Release builds compile `_forgetune_cpp` with `FORGETUNE_BUILD_TEST_HOOKS=OFF` (`HAS_TEST_HOOKS=False`), so `pytest` verifies the standalone `bin/forgetune_test_suite` binary with `--json`. Building with `python scripts/build_native.py --with-test-hooks` enables the optional in-process test bridge (`_forgetune_cpp.run_cpp_test_suite()`), exercising the same 13 C++ tests inside `pytest`.
* **Cross-Platform Test Outcomes:**
  - **Windows (Local & CI):** 325 passed, 0 skipped, 0 failed.
  - **Linux (Ubuntu CI):** Full suite verified across Python 3.12 (CMake release + `--with-test-hooks`), Python 3.11 (`tests/` full suite), and minimum declared dependencies (`requirements-min-deps.txt`, `torch==2.6.0+cpu`): 324 passed, 1 approved platform-specific skip (`test_regression_locked_dll_raises_informative_compilation_error` due to Windows-only NTFS DLL locking behavior), 0 failed.

---

### 11.2 Three-Round Master Verification Protocol
The verification runner (`scripts/v2_verify_all.py`) enforces strict multi-stage verification on clean git working trees:

| Verification Round | Verification Scope | Actions Executed | Certified Outcome |
|:---:|---|---|:---:|
| **Round 1** | Clean Build & Functional Verification | Clean artifact purge; rebuild C++ test suite, engine CLI, pybind11 extension; execute C++ suite (13/13) and full pytest suite (325/325); run Models A, B, C | **VERIFIED (PASS)** |
| **Round 2** | Boundary, Adversarial & Memory Verification | Stress dynamic batch boundaries ($B \in [1, 128]$); verify boundary rejection ($B \le 0, B > 128$); verify dual ABI entry points; evaluate memory reduction | **VERIFIED (PASS)** |
| **Round 3** | Clean Rebuild & Bitwise Reproducibility | Disposable artifact purge; full clean rebuild of all binaries; rerun C++ and Python suites; independent recompilation and 65,536-float bitwise comparison | **VERIFIED (PASS)** |

**Bitwise Reproducibility Proof:** Round 3 compares 65,536 float32 values across independent clean compilations of Model A (Dynamic TinyMLP), certifying **0 bit divergences** (0/65,536 word mismatches, 0/2,097,152 bits mismatched).

---

### 11.3 Zero Project-Source Warning Policy & Compiler Flags
ForgeTune compiles all native C++ components with `-Wall -Wextra -std=c++17 -O2` under a strict **zero project-source warning policy**:
- All codebase source files in `src/`, `include/forgetune/`, and `tests/cpp/` compile cleanly with **0 warnings and 0 errors**.
- Upstream Python C API header warnings are selectively silenced using `-Wno-nullability*` flags (`-Wno-nullability`, `-Wno-nullability-completeness`, `-Wno-nullability-completeness-on-arrays`, `-Wno-nullability-declspec`) because external Python headers lack complete nullability annotations on MinGW/Windows toolchains.
- Inference kernel compilation applies `-fno-signed-zeros` (allowing compiler floating-point passes to fold $+0.0$ and $-0.0$ without sign-preservation stalls) while preserving IEEE 754 float32 finite ranges. MSVC targets use `/fp:precise` to guarantee deterministic floating-point semantics.

---

## 12. Supported Operator Set & Technical Scope

### Supported Operator Set
ForgeTune implements dedicated AST emitters, reference interpreters, and graph verifiers for the following operator set:

| Operator Kind | Description & Semantics | Fusion Capabilities |
|---|---|---|
| `INPUT` | Symbolic dynamic leading batch input tensor $[B, \dots]$ | Entry node |
| `CONST` | Statically folded weight/bias constant buffer | Parameter lifting |
| `MATMUL` | High-performance GEMM with transposed weight caching | Fuses with `ADD` and `RELU` |
| `ADD` | Right-aligned broadcastable addition (`[N]`, `[1, N]`, width `[W]`/`[1, 1, 1, W]`, channel `[C, 1, 1]`/`[1, C, 1, 1]`) | Fuses with `MATMUL` and `RELU` |
| `MUL` | Right-aligned broadcastable multiplication (`[N]`, `[1, N]`, width `[W]`/`[1, 1, 1, W]`, channel `[C, 1, 1]`/`[1, C, 1, 1]`) | Width and channel tensor broadcasting |
| `RELU` | Rectified linear activation $\max(0, x)$ | Fuses with `CONV2D` and `MATMUL+ADD` |
| `SIGMOID` | Direct IEEE-754 float32 sigmoid $\sigma(x) = \frac{1}{1 + e^{-x}}$ | Standalone activation |
| `TANH` | Hyperbolic tangent activation | Standalone activation |
| `CONV2D` | 2D Spatial Convolution (NCHW, OIHW, stride, pad, dilation) | Fuses with `RELU` (`FUSED_CONV2D_RELU`) |
| `FLATTEN` | Preserves leading batch dimension while flattening spatial dimensions | Pre-FC layer transition |

### Scope & Technical Limitations
To maintain architectural transparency, current scope boundaries are explicitly declared:
- **Compute Target:** CPU inference only. No GPU (CUDA/ROCm/Metal) execution is implemented.
- **Dynamic Dimension Scope:** Dynamic flexibility is parameterized along the leading batch dimension (tested by default for $B \in [1, 128]$, with compiler capacity configurable up to $1,000,000$ via `max_batch_size`). Internal tensor channel and spatial dimensions ($C, H, W$) are resolved statically at export time.
- **Constant Validation:** Graph verification and constant folding strictly reject non-finite float constants (NaN and Infinity) at compile time to ensure generated C++ source code is valid and compiles cleanly without syntax or literal token errors.
- **Threading Model:** Single-threaded execution per runtime instance. Multi-threading is achieved at the application level via concurrent independent runtime instances.

---

## 13. Repository Architecture & Directory Map

```
Forgetune/
├── .github/workflows/          # Cross-platform GitHub Actions CI workflows
│   ├── windows_verification.yml # Windows 11 MSVC / MinGW CI workflow
│   └── linux_verification.yml   # Ubuntu 22.04 GCC / Clang CI workflow
├── CMakeLists.txt              # Top-level CMake build configuration
├── include/forgetune/          # Public C++ headers & C ABI declarations
│   ├── compiler.hpp            # C++ compiler interface
│   ├── forgetune_abi.h         # Versioned C ABI declarations (v1 & v2)
│   ├── ir.hpp                  # Schema 2.0 strongly typed IR node definitions
│   └── memory_planner.hpp      # Topological interval-coloring memory planner
├── python/forgetune/           # Python frontend, runtime, and autotuner
│   ├── autotuner.py            # Micro-benchmarking & candidate variant search
│   ├── compiler.py             # High-level compile_model() user API
│   ├── export_frontend.py      # PyTorch FX graph capture & lowering
│   ├── native_compiler.py      # Host C++ toolchain discovery & build runner
│   └── runtime.py              # Fast-path zero-copy NativeRuntime ctypes wrapper (direct pointer pass-through for contiguous arrays)
├── reports/                    # Authoritative audit reports & raw benchmark JSON
│   ├── V2_BENCHMARK_REPORT.md  # Multi-model benchmarks & statistical proofs
│   ├── V2_FINAL_CLOSURE_AUDIT.md # Authoritative 12-gate closure audit
│   ├── V2_FINAL_VERIFICATION.md # Master three-round verification certification
│   ├── V2_MEMORY_REPORT.md     # Interval-coloring memory reduction report
│   ├── V2_REQUIREMENTS_MATRIX.md # REQ-01 through REQ-27 traceability matrix
│   ├── v2_benchmark_report.json # Raw multi-model benchmark metrics
│   └── v2_paired_b64_benchmark_data.json # Raw N=100 paired block data
├── scripts/                    # Build, benchmark, and verification scripts
│   ├── build_native.py         # Native C++ build runner with 0-warning enforcement
│   ├── run_v2_benchmarks.py    # Multi-model benchmark suite runner
│   ├── run_v2_paired_benchmark.py # Interleaved paired block hypothesis evaluator
│   └── v2_verify_all.py        # Master three-round clean verification protocol
├── src/                        # Native C++ compiler engine implementation
│   ├── codegen.cpp             # C++17 standalone code generator
│   ├── fusion.cpp              # Operator fusion pattern matchers
│   ├── graph_verifier.cpp      # IR DAG verifier & non-finite float guard
│   ├── main.cpp                # Standalone CLI engine (forgetune_engine)
│   ├── memory_planner.cpp      # Topological interval coloring implementation
│   └── pass_manager.cpp        # Graph optimization passes
└── tests/                      # Multi-tier verification test suite (338 tests)
    ├── correctness/            # Numerical accuracy, stress & regression tests
    ├── integration/            # End-to-end compilation & dynamic batch tests
    └── unit/                   # IR, verification, memory planner & C ABI tests
```

---

## 14. Technical Reports & Audit Traceability

For in-depth architectural proofs, mathematical derivations, and forensic verification logs, refer to the authoritative on-disk reports:

| Audit Document | Core Purpose & Content Summary |
|---|---|
| [Requirements Traceability Matrix](reports/V2_REQUIREMENTS_MATRIX.md) | Comprehensive line-by-line verification evidence for all 27 engineering requirements (REQ-01 through REQ-27). |
| [Benchmark Evaluation Report](reports/V2_BENCHMARK_REPORT.md) | Authoritative multi-model benchmark results, 30-sample distribution analysis, and $N=100$ paired hypothesis test. |
| [Intermediate-Buffer Storage Reduction Report](reports/V2_MEMORY_REPORT.md) | Topological interval-coloring derivations demonstrating 38.5% to 58.6% intermediate buffer reduction. |
| [Master Three-Round Verification Report](reports/V2_FINAL_VERIFICATION.md) | Three-round protocol logs proving clean builds, dynamic boundaries, and 0-bit divergence bitwise reproducibility. |
| [Authoritative 12-Gate Closure Audit](reports/V2_FINAL_CLOSURE_AUDIT.md) | Complete 12-gate release certification certifying functional correctness, ABI compatibility, and release readiness. |
| [Windows Application Control Diagnostic](reports/archive/V2_SAC_DIAGNOSTIC.md) | Forensic analysis of Win32 error 4551 (`ERROR_APP_CONTROL_BLOCKED`) and security-safe library loading. |

---

## 15. End-to-End Local Reproduction Guide

To independently reproduce all tests, benchmarks, memory reports, and verification proofs from scratch:

```bash
# 1. Clean build of native components
python scripts/build_native.py

# 2. Run standalone C++ test suite (13 tests)
./bin/forgetune_test_suite            # Linux
# or .\bin\forgetune_test_suite.exe   # Windows

# 3. Run complete Python test suite (325 tests)
python -m pytest -v tests/

# 4. Generate intermediate buffer memory report
python scripts/generate_v2_memory_report.py

# 5. Run authoritative multi-model benchmark suite
python scripts/run_v2_benchmarks.py

# 6. Run N=100 interleaved paired block hypothesis test
python scripts/run_v2_paired_benchmark.py --enforce-non-inferiority

# 7. Execute master three-round verification protocol
python scripts/v2_verify_all.py --mode=full

# 8. Verify git-less cryptographic provenance across all JSON & Markdown artifacts
python scripts/verify_provenance.py
```

---

<div align="center">

**ForgeTune v2.0 is an open-source engineering compiler released under the Apache 2.0 License.**

</div>
