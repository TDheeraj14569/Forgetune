"""
ForgeTune v2.0 Isolated Code-Generation and Compilation Latency Benchmark.
Measures and records 30 paired samples across all 8 pipeline timing boundaries:
  Stage 1: Canonical IR Preparation (torch.export + IR translation)
  Stage 2: Pass Manager / Optimizer passes
  Stage 3: C++ Source Emission via CodeGenerator.generate()
  Stage 4: Combined In-Process Compilation via Compiler.compile()
  Stage 5: Standalone CLI Compilation via forgetune_engine.exe --compile
  Stage 6: Toolchain Native Linking via zig c++
  Stage 7: Dynamic Library Loading via ctypes.CDLL
  Stage 8: Warmed Inference Latency: Model A (B=64, ~19.1 us) vs Model C (B=64, ~443 us)
"""

import os
import sys
import time
import json
import subprocess
import ctypes
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))

from forgetune import export_to_forgetune_ir, _forgetune_cpp as cpp, NativeRuntime, compile_model
from forgetune.native_compiler import NativeCompiler
from examples.v2_dynamic_tinymlp import DynamicTinyMLP
from examples.v2_small_cnn import SmallCNN

def compute_stats(samples):
    arr = np.asarray(samples, dtype=np.float64)
    p0, p5, p25, p50, p75, p95, p100 = np.percentile(arr, [0, 5, 25, 50, 75, 95, 100])
    ddof = 1 if len(arr) > 1 else 0
    return {
        "median": float(p50),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=ddof)),
        "std_ddof": ddof,
        "iqr": float(p75 - p25),
        "min": float(p0),
        "max": float(p100),
        "p5": float(p5),
        "p95": float(p95),
        "sample_count": int(len(arr)),
    }


def _unload_cdll(lib) -> None:
    handle = getattr(lib, "_handle", None)
    if not handle:
        return
    import _ctypes
    if sys.platform == "win32":
        _ctypes.FreeLibrary(handle)
    else:
        _ctypes.dlclose(handle)

def main():
    print("=================================================================")
    print(" ForgeTune v2.0 Isolated Pipeline & Codegen Latency Benchmark")
    print("=================================================================")

    # 1. Prepare canonical test models
    model_a = DynamicTinyMLP().eval()
    ex_a = torch.randn(2, 16)
    
    # Stage 1: IR Preparation
    ir_samples = []
    for _ in range(30):
        t0 = time.perf_counter()
        export_to_forgetune_ir(model_a, (ex_a,), dynamic_batch=True)
        t1 = time.perf_counter()
        ir_samples.append((t1 - t0) * 1000.0)
    ir_stats = compute_stats(ir_samples)
    print(f"Stage 1 (IR Prep):           median={ir_stats['median']:.3f} ms, mean={ir_stats['mean']:.3f} ms")

    # Canonical 4-node canonical graph for isolated codegen comparison
    g_canon = cpp.IRGraph()
    x = g_canon.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [],
        cpp.TensorMeta(cpp.TensorShape([-1, 16]), cpp.DType.FLOAT32)))
    w_node = cpp.IRNode(1, cpp.OpKind.CONST, "w", [],
        cpp.TensorMeta(cpp.TensorShape([16, 32]), cpp.DType.FLOAT32))
    w_node.const_data = [0.05] * 512
    w = g_canon.add_node(w_node)
    mm = g_canon.add_node(cpp.IRNode(2, cpp.OpKind.MATMUL, "mm", [x, w],
        cpp.TensorMeta(cpp.TensorShape([-1, 32]), cpp.DType.FLOAT32)))
    g_canon.set_inputs([x])
    g_canon.set_outputs([mm])
    json_canon = cpp.graph_to_json(g_canon)

    cfg = cpp.KernelConfig()
    cfg.matmul_variant = cpp.MatMulVariant.LOOP_IKJ
    cfg.enable_fusion = True

    # Warmup
    for _ in range(5):
        g_w = cpp.json_to_graph(json_canon)
        cpp.Compiler(cfg).compile(g_w)

    # Stage 2: Optimizer passes
    opt_samples = []
    for _ in range(30):
        g = cpp.json_to_graph(json_canon)
        opt = cpp.Optimizer()
        t0 = time.perf_counter()
        opt.optimize(g, True)
        t1 = time.perf_counter()
        opt_samples.append((t1 - t0) * 1000.0)
    opt_stats = compute_stats(opt_samples)
    print(f"Stage 2 (Optimizer Passes):  median={opt_stats['median']:.3f} ms, mean={opt_stats['mean']:.3f} ms")

    # Stage 3: Source emission (CodeGenerator.generate)
    cg_samples = []
    for _ in range(30):
        g = cpp.json_to_graph(json_canon)
        cg = cpp.CodeGenerator(cfg)
        t0 = time.perf_counter()
        cg.generate(g)
        t1 = time.perf_counter()
        cg_samples.append((t1 - t0) * 1000.0)
    cg_stats = compute_stats(cg_samples)
    print(f"Stage 3 (Source Emission):   median={cg_stats['median']:.3f} ms, mean={cg_stats['mean']:.3f} ms")

    # Stage 4: Combined in-process compilation (Compiler.compile)
    comp_samples = []
    for _ in range(30):
        g = cpp.json_to_graph(json_canon)
        comp = cpp.Compiler(cfg)
        t0 = time.perf_counter()
        comp.compile(g)
        t1 = time.perf_counter()
        comp_samples.append((t1 - t0) * 1000.0)
    comp_stats = compute_stats(comp_samples)
    print(f"Stage 4 (Combined In-Proc):  median={comp_stats['median']:.3f} ms, mean={comp_stats['mean']:.3f} ms")

    # Stage 5: CLI subprocess compilation
    exe_name = "forgetune_engine.exe" if sys.platform == "win32" else "forgetune_engine"
    cli_exe = os.path.abspath(os.path.join("bin", exe_name))
    os.makedirs("build/benchmarks", exist_ok=True)
    temp_json = os.path.abspath("build/benchmarks/canon.json")
    temp_cpp = os.path.abspath("build/benchmarks/canon_cli.cpp")
    with open(temp_json, "w", encoding="utf-8") as f:
        f.write(json_canon)

    cli_samples = []
    for _ in range(15):
        t0 = time.perf_counter()
        subprocess.run([cli_exe, "--compile", temp_json, "-o", temp_cpp, "--variant", "loop_ikj", "--fusion"],
                       capture_output=True, check=True)
        t1 = time.perf_counter()
        cli_samples.append((t1 - t0) * 1000.0)
    cli_stats = compute_stats(cli_samples)
    print(f"Stage 5 (CLI Subprocess):    median={cli_stats['median']:.3f} ms, mean={cli_stats['mean']:.3f} ms")

    # Stage 6: Toolchain native linking (cross-platform NativeCompiler)
    lib_ext = ".dll" if sys.platform == "win32" else ".so"
    nc = NativeCompiler()
    temp_dll = os.path.abspath(f"build/benchmarks/canon_compiled{lib_ext}")
    toolchain_samples = []
    for _ in range(5):
        t0 = time.perf_counter()
        nc.compile_shared_library(temp_cpp, temp_dll, opt_level="-O2")
        t1 = time.perf_counter()
        toolchain_samples.append((t1 - t0) * 1000.0)
    toolchain_stats = compute_stats(toolchain_samples)
    print(f"Stage 6 (Toolchain Linking): median={toolchain_stats['median']:.3f} ms, mean={toolchain_stats['mean']:.3f} ms")

    # Prepare self-contained artifacts for Stages 7 & 8
    compiled_a = compile_model(
        model_a,
        (ex_a,),
        output_dir="build/benchmarks/codegen_model_a",
        autotune=False,
        kernel_variant="naive_ijk",
        dynamic_batch=True,
        enable_fusion=False,
    )
    dll_a_path = compiled_a.manifest()["artifacts"]["shared_library"]
    compiled_a.close()

    model_c = SmallCNN().eval()
    ex_c = torch.randn(2, 1, 8, 8)
    compiled_c = compile_model(
        model_c,
        (ex_c,),
        output_dir="build/benchmarks/codegen_model_c",
        autotune=False,
        kernel_variant="loop_ikj",
        dynamic_batch=True,
        enable_fusion=True,
    )
    dll_c_path = compiled_c.manifest()["artifacts"]["shared_library"]
    compiled_c.close()

    # Stage 7: Repeated fresh-handle library loading (with explicit unload between loads)
    load_samples = []
    for _ in range(30):
        t0 = time.perf_counter()
        lib = ctypes.CDLL(dll_a_path)
        t1 = time.perf_counter()
        _unload_cdll(lib)
        del lib
        load_samples.append((t1 - t0) * 1000.0)
    load_stats = compute_stats(load_samples)
    print(f"Stage 7 (Repeated Load+Unload): median={load_stats['median']:.3f} ms, mean={load_stats['mean']:.3f} ms")

    # Stage 8: Model A B=64 vs Model C B=64 Warmed Inference Disambiguation
    print("\n--- Stage 8 Disambiguation: Model A vs Model C at B=64 ---")
    with NativeRuntime(dll_a_path, (-1, 16), (-1, 8)) as runtime_a:
        x_a_64 = np.random.randn(64, 16).astype(np.float32)
        for _ in range(20):
            runtime_a.run(x_a_64)
        model_a_inf_samples = []
        for _ in range(100):
            t0 = time.perf_counter()
            runtime_a.run(x_a_64)
            t1 = time.perf_counter()
            model_a_inf_samples.append((t1 - t0) * 1e6)
        m_a_stats = compute_stats(model_a_inf_samples)
        print(f"Model A (Dynamic TinyMLP) B=64 Warmed E2E: median={m_a_stats['median']:.2f} us, mean={m_a_stats['mean']:.2f} us")

    with NativeRuntime(dll_c_path, (-1, 1, 8, 8), (-1, 10)) as runtime_c:
        x_c_64 = np.random.randn(64, 1, 8, 8).astype(np.float32)
        for _ in range(10):
            runtime_c.run(x_c_64)
        model_c_inf_samples = []
        for _ in range(50):
            t0 = time.perf_counter()
            runtime_c.run(x_c_64)
            t1 = time.perf_counter()
            model_c_inf_samples.append((t1 - t0) * 1e6)
        m_c_stats = compute_stats(model_c_inf_samples)
        print(f"Model C (Small CNN)       B=64 Warmed E2E: median={m_c_stats['median']:.2f} us, mean={m_c_stats['mean']:.2f} us")

    # Record to JSON artifact
    out_record = {
        "stage_1_ir_prep_ms": ir_stats,
        "stage_2_optimizer_passes_ms": opt_stats,
        "stage_3_source_emission_ms": cg_stats,
        "stage_4_combined_in_process_ms": comp_stats,
        "stage_5_cli_subprocess_ms": cli_stats,
        "stage_6_toolchain_linking_ms": toolchain_stats,
        "stage_7_library_loading_ms": load_stats,
        "stage_8_model_a_b64_e2e_us": m_a_stats,
        "stage_8_model_c_b64_e2e_us": m_c_stats,
    }
    with open("reports/v2_codegen_latency_breakdown.json", "w", encoding="utf-8") as f:
        json.dump(out_record, f, indent=2)
    print("\n[+] Successfully saved reports/v2_codegen_latency_breakdown.json")

if __name__ == "__main__":
    main()
