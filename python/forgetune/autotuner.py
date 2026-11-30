"""
Correctness-gated autotuning engine for ForgeTune.
Generates candidate kernel configurations, compiles them, validates them against
independent reference outputs via strict numerical correctness gates, benchmarks
passing candidates on the host machine, and selects the optimal plan with caching.
"""

import os
import sys
import platform
import hashlib
import json
import numpy as np
from typing import List, Dict, Any, Optional, Tuple

from .graph_adapter import Graph
from .native_compiler import NativeCompiler
from .runtime import NativeRuntime
from .benchmark import benchmark_function, get_machine_metadata
from .manifest import write_atomic_json
from .errors import CorrectnessError, AutotuningError, InvalidShapeError

class KernelCandidate:
    def __init__(
        self,
        candidate_id: str,
        variant: str,
        enable_fusion: bool = False,
        tile_m: Optional[int] = None,
        tile_n: Optional[int] = None,
        tile_k: Optional[int] = None,
        opt_level: str = "-O2",
        tile_sizes: Optional[Any] = None
    ):
        if not isinstance(candidate_id, str):
            raise TypeError(f"candidate_id must be a str, got {type(candidate_id).__name__}")
        if not isinstance(variant, str):
            raise TypeError(f"variant must be a str, got {type(variant).__name__}")
        if type(enable_fusion) is not bool:
            raise TypeError(f"enable_fusion must be a bool, got {type(enable_fusion).__name__}")
        if not isinstance(opt_level, str):
            raise TypeError(f"opt_level must be a str, got {type(opt_level).__name__}")
        self.candidate_id = candidate_id
        self.variant = variant
        self.enable_fusion = enable_fusion
        self.opt_level = opt_level
        if variant in ("tiled", "fused_tiled"):
            if tile_sizes is not None and tile_m is None:
                if not isinstance(tile_sizes, (list, tuple)) or len(tile_sizes) != 3:
                    raise ValueError(f"tile_sizes must be a 3-tuple/list, got {tile_sizes}")
                tile_m, tile_n, tile_k = tile_sizes
            provided = [tile_m is not None, tile_n is not None, tile_k is not None]
            if any(provided) and not all(provided):
                raise ValueError(
                    f"Partial tile dimensions provided for variant '{variant}': "
                    f"tile_m={tile_m}, tile_n={tile_n}, tile_k={tile_k}. Provide all three or none."
                )
            self.tile_m = tile_m
            self.tile_n = tile_n
            self.tile_k = tile_k
        else:
            self.tile_m = None
            self.tile_n = None
            self.tile_k = None

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "candidate_id": self.candidate_id,
            "variant": self.variant,
            "enable_fusion": self.enable_fusion,
            "opt_level": self.opt_level
        }
        if self.variant in ("tiled", "fused_tiled") and self.tile_m is not None:
            d["tile_m"] = self.tile_m
            d["tile_n"] = self.tile_n
            d["tile_k"] = self.tile_k
            d["tile_sizes"] = (self.tile_m, self.tile_n, self.tile_k)
        else:
            d["tile_m"] = None
            d["tile_n"] = None
            d["tile_k"] = None
            d["tile_sizes"] = None
        return d

class Autotuner:
    def __init__(
        self,
        native_compiler: Optional[NativeCompiler] = None,
        cache_dir: Optional[str] = None,
        atol: float = 1e-4,
        rtol: float = 1e-4
    ):
        self.compiler = native_compiler or NativeCompiler()
        self.cache_dir = cache_dir or os.path.join(os.getcwd(), "build", "tuning_cache")
        self.atol = atol
        self.rtol = rtol

    def get_candidate_space(
        self,
        max_budget: int = 8,
        force_fusion: bool = False,
        enable_fusion: Optional[bool] = None
    ) -> List[KernelCandidate]:
        """
        Defines a bounded, deterministic search space of kernel configurations.
        Contract:
          - enable_fusion=None (default): permits both unfused and fused candidates ("auto" mode).
          - enable_fusion=True: permits fused candidates ("enabled" mode).
          - enable_fusion=False: strictly excludes all fused candidates ("disabled" mode).
          - force_fusion=True: strictly requires fused candidates ("forced" mode).
        """
        if type(max_budget) is not int or isinstance(max_budget, bool) or not (1 <= max_budget <= 8):
            raise ValueError(f"max_budget must be an integer between 1 and 8, got {max_budget} ({type(max_budget).__name__})")
        if enable_fusion is False and force_fusion:
            raise ValueError("Contradictory autotuner options: enable_fusion cannot be False when force_fusion is True")
        candidates = [
            # 1. Baseline Naive (unfused)
            KernelCandidate("baseline_naive", "naive_ijk", enable_fusion=False, opt_level="-O2"),
            # 2. Alternate loop ordering (unfused IKJ)
            KernelCandidate("loop_ikj", "loop_ikj", enable_fusion=False, opt_level="-O2"),
            # 3. Fused kernel (IKJ) - covers fusion at budget >= 3
            KernelCandidate("fused_ikj", "fused_ikj", enable_fusion=True, opt_level="-O2"),
            # 4. Tiled execution (tile 8) - covers tiling at budget >= 4
            KernelCandidate("tiled_8", "tiled", enable_fusion=False, tile_m=8, tile_n=8, tile_k=8, opt_level="-O2"),
            # 5. Fused kernel (Tiled 8) - covers fused tiling at budget >= 5
            KernelCandidate("fused_tiled_8", "fused_tiled", enable_fusion=True, tile_m=8, tile_n=8, tile_k=8, opt_level="-O2"),
            # 6. Tiled execution (tile 16)
            KernelCandidate("tiled_16", "tiled", enable_fusion=False, tile_m=16, tile_n=16, tile_k=16, opt_level="-O2"),
            # 7. Fused kernel (Tiled 16)
            KernelCandidate("fused_tiled_16", "fused_tiled", enable_fusion=True, tile_m=16, tile_n=16, tile_k=16, opt_level="-O2"),
            # 8. Fused kernel with -O3
            KernelCandidate("fused_ikj_o3", "fused_ikj", enable_fusion=True, opt_level="-O3"),
        ]
        if enable_fusion is False:
            candidates = [c for c in candidates if not c.enable_fusion]
        elif force_fusion:
            candidates = [c for c in candidates if c.enable_fusion]
        return candidates[:max_budget]

    def _get_compiler_sources_fingerprint(self) -> str:
        from .compiler import get_compiler_sources_fingerprint
        return get_compiler_sources_fingerprint()

    def _compute_cache_key(
        self,
        graph_json: str,
        input_shape: Tuple[int, ...],
        max_budget: int = 8,
        force_fusion: bool = False,
        enable_fusion: Optional[bool] = None,
        max_workspace_bytes: Optional[int] = None,
        tuning_batch_sizes: Optional[List[int]] = None
    ) -> str:
        h = hashlib.sha256()
        h.update(b"forgetune_v8_complete_provenance_2.0_")
        h.update(graph_json.encode("utf-8"))
        h.update(str(input_shape).encode("utf-8"))
        h.update(str(max_budget).encode("utf-8"))
        h.update(str(force_fusion).encode("utf-8"))
        h.update(str(enable_fusion).encode("utf-8"))
        h.update(str(max_workspace_bytes).encode("utf-8"))
        h.update(str(tuning_batch_sizes).encode("utf-8"))
        h.update(f"atol_{self.atol:.1e}_rtol_{self.rtol:.1e}".encode("utf-8"))
        h.update(self._get_compiler_sources_fingerprint().encode("utf-8"))
        h.update(sys.platform.encode("utf-8"))
        h.update(platform.machine().encode("utf-8"))
        compiler_info = self.compiler.get_compiler_info()
        h.update(str(compiler_info.get("type", "")).encode("utf-8"))
        h.update(str(compiler_info.get("version", "")).encode("utf-8"))
        h.update(str(compiler_info.get("path", "")).encode("utf-8"))
        machine_meta = get_machine_metadata()
        h.update(str(machine_meta.get("processor", "")).encode("utf-8"))
        h.update(str(machine_meta.get("machine", "")).encode("utf-8"))
        cands = self.get_candidate_space(max_budget, force_fusion=force_fusion, enable_fusion=enable_fusion)
        cand_list_str = json.dumps([c.to_dict() for c in cands], sort_keys=True)
        h.update(cand_list_str.encode("utf-8"))
        return h.hexdigest()

    def select_best_candidate(
        self,
        verified_candidates: List[Tuple[KernelCandidate, Any, Dict[str, Any]]]
    ) -> Tuple[KernelCandidate, float, str]:
        """
        Applies deterministic candidate selection and tie-breaking:
        1. Filters candidates that demonstrate at least a 5% in-kernel speed improvement over baseline.
        2. Applies an end-to-end degradation safeguard: rejects candidates whose end-to-end latency regresses
           by > 15% and > max(2.0, base_iqr).
        3. Identifies the fastest surviving in-kernel candidate and groups candidates within 5% (tie band).
        4. Breaks ties within the tie band by structural simplicity: prefers -O2 over -O3, and untiled over tiled.
        5. If no candidate achieves >= 5% in-kernel improvement, retains the baseline candidate.
        """
        if not verified_candidates:
            raise AutotuningError("Cannot select candidate from empty verified candidate list.")

        baseline_entry = next((cr for cr in verified_candidates if cr[0].candidate_id == "baseline_naive"), None)
        ref_entry = baseline_entry if baseline_entry else verified_candidates[0]
        baseline_cand = ref_entry[0]
        base_bench = ref_entry[2].get("benchmark") or {}
        base_median = base_bench.get("median_latency_us", 0.0)
        base_kernel = ref_entry[2].get("in_kernel_latency_us")
        base_iqr = base_bench.get("iqr_us", 1.0)

        best_candidate = baseline_cand
        best_latency = base_median
        selection_rationale = "Baseline candidate retained"

        candidates_with_kernel = [
            c for c in verified_candidates
            if c[2].get("in_kernel_latency_us") is not None and c[2]["in_kernel_latency_us"] > 0
        ]

        if candidates_with_kernel and base_kernel and base_kernel > 0:
            # Enforce that candidates must show genuine >= 5% in-kernel speedup over baseline
            improving = [
                c for c in candidates_with_kernel
                if (base_kernel / c[2]["in_kernel_latency_us"]) >= 1.05
            ]

            # Degradation safeguard: reject candidates whose end-to-end latency regresses significantly
            # across either the workload aggregate or any individual batch size in the tuning profile.
            non_degraded = []
            base_per_batch_e2e = base_bench.get("per_batch_e2e_latencies_us") or {}
            base_per_batch_iqr = base_bench.get("per_batch_e2e_iqr_us") or {}
            for c in improving:
                cand_bench = c[2].get("benchmark") or {}
                cand_e2e = cand_bench.get("median_latency_us")
                degraded_reason = None
                if cand_e2e is not None and base_median > 0:
                    e2e_ratio = cand_e2e / base_median
                    e2e_delta = cand_e2e - base_median
                    if e2e_ratio > 1.15 and e2e_delta > max(2.0, base_iqr):
                        degraded_reason = (
                            f"aggregate E2E degraded (+{e2e_delta:.2f} us / {e2e_ratio:.2f}x reference)"
                        )
                if degraded_reason is None and base_per_batch_e2e:
                    cand_per_batch_e2e = cand_bench.get("per_batch_e2e_latencies_us") or {}
                    for b_key, cand_b_lat in cand_per_batch_e2e.items():
                        base_b_lat = base_per_batch_e2e.get(b_key)
                        b_iqr = base_per_batch_iqr.get(b_key, base_iqr)
                        if base_b_lat is not None and base_b_lat > 0:
                            b_ratio = cand_b_lat / base_b_lat
                            b_delta = cand_b_lat - base_b_lat
                            if b_ratio > 1.15 and b_delta > max(2.0, b_iqr):
                                degraded_reason = (
                                    f"batch B={b_key} E2E degraded (+{b_delta:.2f} us / {b_ratio:.2f}x reference)"
                                )
                                break
                if degraded_reason is not None:
                    c[2]["degradation_warning"] = (
                        f"Disqualified from winning: in-kernel speedup was accompanied by significant "
                        f"end-to-end degradation ({degraded_reason})"
                    )
                    continue
                non_degraded.append(c)

            if non_degraded:
                non_degraded.sort(key=lambda x: x[2]["in_kernel_latency_us"])
                fastest_k = non_degraded[0][2]["in_kernel_latency_us"]

                # Group candidates within 5% of the fastest candidate (tie band)
                top_tier = [
                    c for c in non_degraded
                    if (c[2]["in_kernel_latency_us"] <= fastest_k * 1.05)
                ]

                def candidate_simplicity_rank(cand_tuple):
                    cand, rt, res_entry = cand_tuple
                    opt_score = 0 if cand.opt_level == "-O2" else 1
                    tile_score = 0 if cand.tile_m is None else 1
                    return (opt_score, tile_score, res_entry["in_kernel_latency_us"])

                top_tier.sort(key=candidate_simplicity_rank)
                best_cand_tuple = top_tier[0]
                best_candidate = best_cand_tuple[0]
                best_k_res = best_cand_tuple[2]
                best_latency = (
                    best_k_res.get("benchmark", {}).get("median_latency_us", base_median)
                    if best_k_res.get("benchmark")
                    else base_median
                )
                k_ratio = base_kernel / best_k_res["in_kernel_latency_us"]

                simplicity_note = ""
                if best_candidate.opt_level == "-O2":
                    simplicity_note = "; simpler -O2 candidate selected over -O3 (no defensible -O3 advantage)"

                selection_rationale = (
                    f"selected {best_candidate.candidate_id} ({best_candidate.opt_level}) based on genuine {k_ratio:.2f}x in-kernel speedup "
                    f"({best_k_res['in_kernel_latency_us']*1000:.1f} ns vs {base_kernel*1000:.1f} ns baseline){simplicity_note}"
                )
            else:
                best_candidate = baseline_cand
                best_latency = base_median
                selection_rationale = "All candidate in-kernel differences within measurement noise (<5% speedup) or slower; simpler baseline preferred"
        else:
            # Fallback when in-kernel timings are not available (e.g. mock runtimes)
            candidates_by_e2e = sorted(
                verified_candidates,
                key=lambda x: x[2].get("benchmark", {}).get("median_latency_us", float("inf"))
                if x[2].get("benchmark")
                else float("inf")
            )
            fastest_e2e_cand, fastest_e2e_rt, fastest_e2e_res = candidates_by_e2e[0]
            fastest_e2e_lat = (
                fastest_e2e_res.get("benchmark", {}).get("median_latency_us", base_median)
                if fastest_e2e_res.get("benchmark")
                else base_median
            )
            e2e_diff = base_median - fastest_e2e_lat
            if base_median > 0 and fastest_e2e_lat > 0 and (base_median / fastest_e2e_lat) >= 1.05 and e2e_diff > max(2.0, base_iqr):
                best_candidate = fastest_e2e_cand
                best_latency = fastest_e2e_lat
                selection_rationale = f"Significant end-to-end latency reduction ({e2e_diff:.2f} us delta exceeds noise window)"
            else:
                best_candidate = baseline_cand
                best_latency = base_median
                selection_rationale = "Differences within measurement noise; simpler baseline preferred"

        return best_candidate, best_latency, selection_rationale

    def tune(
        self,
        graph: Graph,
        example_input: np.ndarray,
        reference_output: np.ndarray,
        artifacts_dir: str,
        max_budget: int = 8,
        use_cache: bool = True,
        oracle: Optional[Any] = None,
        force_fusion: bool = False,
        enable_fusion: Optional[bool] = None,
        max_workspace_bytes: Optional[int] = None,
        tuning_batch_sizes: Optional[List[int]] = None,
        max_tuning_batch_bytes: int = 32 * 1024 * 1024
    ) -> Tuple[KernelCandidate, Dict[str, Any]]:
        """
        Runs correctness-gated autotuning across candidate configurations.
        Returns the winning KernelCandidate and the full tuning report.
        """
        if type(max_budget) is not int or isinstance(max_budget, bool) or not (1 <= max_budget <= 8):
            raise ValueError(f"max_budget must be an integer between 1 and 8, got {max_budget} ({type(max_budget).__name__})")

        if type(force_fusion) is not bool:
            raise TypeError(f"force_fusion must be a bool, got {force_fusion} ({type(force_fusion).__name__})")

        if enable_fusion is not None and type(enable_fusion) is not bool:
            raise TypeError(f"enable_fusion must be a bool or None, got {enable_fusion} ({type(enable_fusion).__name__})")

        if force_fusion and enable_fusion is False:
            raise ValueError("Contradictory options: force_fusion=True but enable_fusion=False")

        if max_workspace_bytes is not None:
            if type(max_workspace_bytes) is not int or isinstance(max_workspace_bytes, bool) or max_workspace_bytes <= 0:
                raise TypeError(f"max_workspace_bytes must be a strictly positive non-boolean integer, got {max_workspace_bytes} ({type(max_workspace_bytes).__name__})")

        if type(max_tuning_batch_bytes) is not int or isinstance(max_tuning_batch_bytes, bool) or max_tuning_batch_bytes <= 0:
            raise ValueError(f"max_tuning_batch_bytes must be a strictly positive integer, got {max_tuning_batch_bytes} ({type(max_tuning_batch_bytes).__name__})")

        is_dyn = graph.has_dynamic_batch()
        max_b = getattr(graph, "max_batch_size", 128)
        if max_b <= 0:
            max_b = 128

        input_shape = tuple(example_input.shape)
        elem_per_sample = int(np.prod(input_shape[1:])) if len(input_shape) > 1 else 1
        bytes_per_sample = max(1, elem_per_sample * 4)

        validated_tuning_batches = None
        if tuning_batch_sizes is not None:
            if not is_dyn:
                raise ValueError(
                    "Cannot specify 'tuning_batch_sizes' on a static-batch graph. "
                    "Custom tuning batch profiles require dynamic_batch=True."
                )
            if not isinstance(tuning_batch_sizes, (list, tuple)) or not tuning_batch_sizes:
                raise ValueError("tuning_batch_sizes must be a non-empty list of positive integers")
            validated_batches = []
            for b in tuning_batch_sizes:
                if type(b) is bool or type(b) is not int or b <= 0:
                    raise ValueError(f"Invalid tuning batch size: {b}")
                if b > max_b:
                    raise ValueError(f"tuning batch size {b} exceeds max_batch_size {max_b}")
                req_bytes = b * bytes_per_sample
                if req_bytes > max_tuning_batch_bytes:
                    raise InvalidShapeError(
                        f"Custom tuning batch size {b} ({req_bytes / (1024*1024):.2f} MB input buffer) exceeds "
                        f"max_tuning_batch_bytes ({max_tuning_batch_bytes / (1024*1024):.1f} MB). "
                        f"Pass an explicit max_tuning_batch_bytes limit to override."
                    )
                validated_batches.append(b)
            validated_tuning_batches = sorted(set(validated_batches))

        os.makedirs(artifacts_dir, exist_ok=True)
        graph_json = graph.to_json()
        output_shape = tuple(reference_output.shape)

        cache_key = self._compute_cache_key(
            graph_json, input_shape, max_budget=max_budget, force_fusion=force_fusion, enable_fusion=enable_fusion, max_workspace_bytes=max_workspace_bytes, tuning_batch_sizes=validated_tuning_batches
        )
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.json")

        if use_cache and os.path.isfile(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    cached_report = json.load(f)
                if cached_report.get("max_workspace_bytes") != max_workspace_bytes:
                    raise ValueError("Cache workspace limit mismatch")
                cand_data = cached_report["selected_candidate"]
                if not isinstance(cand_data, dict):
                    raise ValueError("Invalid cache: selected_candidate must be a dict")
                if not isinstance(cand_data.get("candidate_id"), str):
                    raise ValueError("Invalid cache: candidate_id must be a string")
                if not isinstance(cand_data.get("variant"), str):
                    raise ValueError("Invalid cache: variant must be a string")
                if not isinstance(cand_data.get("enable_fusion"), bool):
                    raise ValueError("Invalid cache: enable_fusion must be a boolean")
                if not isinstance(cand_data.get("opt_level"), str):
                    raise ValueError("Invalid cache: opt_level must be a string")
                for t in ("tile_m", "tile_n", "tile_k"):
                    val = cand_data.get(t)
                    if val is not None:
                        if type(val) is not int or isinstance(val, bool) or val <= 0:
                            raise ValueError(f"Invalid cache: {t} must be a positive int or None")
                selected = KernelCandidate(**cand_data)
                valid_candidates = {c.candidate_id: c for c in self.get_candidate_space(max_budget, force_fusion=force_fusion, enable_fusion=enable_fusion)}
                if selected.candidate_id in valid_candidates:
                    expected_cand = valid_candidates[selected.candidate_id]
                    # Verify complete configuration matches expected candidate definition
                    if selected.to_dict() == expected_cand.to_dict():
                        if (isinstance(cached_report.get("selected_candidate"), dict) and
                            isinstance(cached_report.get("candidate_evaluations"), list) and
                            "best_median_latency_us" in cached_report):
                            report_path = os.path.join(artifacts_dir, "autotuning_report.json")
                            write_atomic_json(report_path, cached_report)
                            return selected, cached_report
            except Exception:
                pass # Cache invalid/corrupted -> re-tune

        candidates = self.get_candidate_space(max_budget, force_fusion=force_fusion, enable_fusion=enable_fusion)
        candidate_results = []
        verified_candidates = []
        best_candidate = None
        best_latency = float("inf")

        # Create validation test inputs across representative memory-bounded batch sizes
        from .compiler import get_bounded_test_batches

        b_example = input_shape[0] if len(input_shape) > 0 and input_shape[0] > 0 else 1
        if is_dyn:
            if validated_tuning_batches is not None:
                test_batches = validated_tuning_batches
            else:
                in_node_id = graph.inputs[0] if len(graph.inputs) > 0 else None
                if in_node_id is not None and in_node_id in graph.nodes:
                    symbolic_shape = tuple(graph.nodes[in_node_id].shape)
                else:
                    symbolic_shape = (-1, *input_shape[1:])
                test_batches = get_bounded_test_batches(symbolic_shape, max_b, example_batch=b_example)
        else:
            test_batches = [b_example]

        # Strict differential check: Verify interpreter ground truth matches PyTorch reference output on example_input
        ref_dict = graph.evaluate({graph.inputs[0]: example_input})
        interp_example_out = ref_dict[graph.outputs[0]]
        if not np.allclose(interp_example_out, reference_output, atol=self.atol, rtol=self.rtol):
            diff = float(np.max(np.abs(interp_example_out - reference_output)))
            raise CorrectnessError(f"Interpreter ground truth diverged from PyTorch reference output: max_abs={diff}")

        if oracle is not None:
            pt_out = oracle(example_input)
            if not np.allclose(interp_example_out, pt_out, atol=self.atol, rtol=self.rtol):
                diff = float(np.max(np.abs(interp_example_out - pt_out)))
                raise CorrectnessError(f"Interpreter ground truth diverged from PyTorch oracle at example input: max_abs={diff}")

        from .compiler import get_engine_executable
        engine_exe = get_engine_executable()

        import subprocess

        for cand in candidates:
            res_entry = {
                "candidate": cand.to_dict(),
                "status": "pending",
                "rejection_reason": None,
                "benchmark": None
            }

            cand_dir = os.path.join(artifacts_dir, cand.candidate_id)
            os.makedirs(cand_dir, exist_ok=True)
            lib_ext = ".dll" if sys.platform == "win32" else ".so"
            cand_json = os.path.join(cand_dir, "graph.json")
            cand_cpp = os.path.join(cand_dir, "kernel.cpp")
            cand_dll = os.path.join(cand_dir, f"kernel{lib_ext}")

            with open(cand_json, "w", encoding="utf-8") as f:
                f.write(graph_json)

            # 1. Code Generation: Try in-process C++ compiler first, fallback to CLI
            codegen_done = False
            try:
                from . import _forgetune_cpp as cpp
                g_cpp = cpp.json_to_graph(graph_json)
                cfg = cpp.KernelConfig()
                cfg.candidate_id = cand.candidate_id
                cfg.max_batch_size = g_cpp.max_batch_size()
                if max_workspace_bytes is not None:
                    cfg.max_workspace_bytes = int(max_workspace_bytes)
                variant_map = {
                    "naive_ijk": cpp.MatMulVariant.NAIVE_IJK,
                    "loop_ikj": cpp.MatMulVariant.LOOP_IKJ,
                    "tiled": cpp.MatMulVariant.TILED,
                    "fused_ikj": cpp.MatMulVariant.FUSED_IKJ,
                    "fused_tiled": cpp.MatMulVariant.FUSED_TILED
                }
                if cand.variant not in variant_map:
                    raise ValueError(f"Unknown candidate variant: {cand.variant}")
                cfg.matmul_variant = variant_map[cand.variant]
                cfg.enable_fusion = bool(cand.enable_fusion)
                if cand.tile_m is not None:
                    cfg.tile_m = int(cand.tile_m)
                    cfg.tile_n = int(cand.tile_n)
                    cfg.tile_k = int(cand.tile_k)
                compiler = cpp.Compiler(cfg)
                res = compiler.compile(g_cpp)
                if res.success:
                    with open(cand_cpp, "w", encoding="utf-8") as f:
                        f.write(res.generated_cpp_source)
                    codegen_done = True
                else:
                    res_entry["status"] = "codegen_failed"
                    res_entry["rejection_reason"] = res.error_message
                    candidate_results.append(res_entry)
                    continue
            except Exception as e:
                res_entry["fallback_diagnostic"] = f"In-process bridge error ({type(e).__name__}): {e}"

            if not codegen_done:
                engine_cmd = [
                    engine_exe,
                    "--compile", cand_json,
                    "-o", cand_cpp,
                    "--variant", cand.variant,
                    "--candidate-id", cand.candidate_id,
                    "--max-batch-size", str(getattr(graph, "max_batch_size", 128))
                ]
                if max_workspace_bytes is not None:
                    engine_cmd.extend(["--max-workspace-bytes", str(max_workspace_bytes)])
                if cand.tile_m is not None:
                    engine_cmd.extend([
                        "--tile-m", str(cand.tile_m),
                        "--tile-n", str(cand.tile_n),
                        "--tile-k", str(cand.tile_k)
                    ])
                if cand.enable_fusion:
                    engine_cmd.append("--fusion")

                try:
                    p = subprocess.run(engine_cmd, capture_output=True, text=True, timeout=15)
                    if p.returncode != 0:
                        res_entry["status"] = "codegen_failed"
                        reason = p.stderr.strip()
                        if "fallback_diagnostic" in res_entry:
                            reason = f"{reason} | {res_entry['fallback_diagnostic']}"
                        res_entry["rejection_reason"] = reason
                        candidate_results.append(res_entry)
                        continue
                except Exception as e:
                    res_entry["status"] = "codegen_error"
                    res_entry["rejection_reason"] = str(e)
                    candidate_results.append(res_entry)
                    continue

            # 2. Compile shared library
            try:
                self.compiler.compile_shared_library(
                    cand_cpp, cand_dll, opt_level=cand.opt_level
                )
            except Exception as e:
                res_entry["status"] = "compilation_failed"
                res_entry["rejection_reason"] = str(e)
                candidate_results.append(res_entry)
                continue

            # 3. Correctness Gate
            runtime = None
            try:
                is_dyn = graph.has_dynamic_batch()
                rt_in_shape = tuple(-1 if (is_dyn and i == 0) else s for i, s in enumerate(input_shape))
                out_node = graph.nodes[graph.outputs[0]]
                out_dyn = (len(out_node.shape) > 0 and out_node.shape[0] == -1)
                rt_out_shape = tuple(-1 if (out_dyn and i == 0) else s for i, s in enumerate(output_shape))
                runtime = NativeRuntime(cand_dll, rt_in_shape, rt_out_shape)
                # 1. Verify example_input directly against reference output and interpreter
                actual_example = runtime.run(example_input)
                if actual_example.shape != interp_example_out.shape or not np.allclose(actual_example, interp_example_out, atol=self.atol, rtol=self.rtol):
                    diff = float(np.max(np.abs(actual_example - interp_example_out)))
                    raise CorrectnessError(f"Numerical mismatch vs IR interpreter on example input: max_abs={diff}")
                if not np.allclose(actual_example, reference_output, atol=self.atol, rtol=self.rtol):
                    diff_pt = float(np.max(np.abs(actual_example - reference_output)))
                    raise CorrectnessError(f"Numerical mismatch vs PyTorch reference: max_abs={diff_pt}")
                if oracle is not None:
                    pt_exp = oracle(example_input)
                    if not np.allclose(actual_example, pt_exp, atol=self.atol, rtol=self.rtol):
                        diff_pt = float(np.max(np.abs(actual_example - pt_exp)))
                        raise CorrectnessError(f"Numerical mismatch vs PyTorch oracle on example input: max_abs={diff_pt}")

                # 2. Incrementally generate and evaluate bounded test batches one by one (low peak memory)
                cand_rng = np.random.default_rng(42)
                for b in test_batches:
                    shape_b = (b, *input_shape[1:])
                    def _gen_test_cases(rng, shape):
                        yield rng.standard_normal(shape).astype(np.float32)
                        yield np.zeros(shape, dtype=np.float32)
                        yield -np.abs(rng.standard_normal(shape).astype(np.float32))
                        yield rng.uniform(-5.0, 5.0, size=shape).astype(np.float32)

                    for tin in _gen_test_cases(cand_rng, shape_b):
                        expected = graph.evaluate({graph.inputs[0]: tin})[graph.outputs[0]]
                        actual = runtime.run(tin)
                        if actual.shape != expected.shape:
                            raise CorrectnessError(
                                f"Output shape mismatch for candidate {cand.candidate_id} at batch {tin.shape[0]}: "
                                f"expected {expected.shape}, got {actual.shape}"
                            )
                        max_abs = float(np.max(np.abs(actual - expected)))
                        max_rel = float(np.max(np.abs((actual - expected) / (np.abs(expected) + 1e-7))))
                        if not np.allclose(actual, expected, atol=self.atol, rtol=self.rtol):
                            raise CorrectnessError(
                                f"Numerical mismatch vs IR interpreter at batch {tin.shape[0]}: max_abs={max_abs}, max_rel={max_rel}",
                                max_abs_diff=max_abs,
                                max_rel_diff=max_rel
                            )
                        if oracle is not None:
                            pt_exp = oracle(tin)
                            if actual.shape != pt_exp.shape or not np.allclose(actual, pt_exp, atol=self.atol, rtol=self.rtol):
                                diff_pt = float(np.max(np.abs(actual - pt_exp)))
                                raise CorrectnessError(f"Numerical mismatch vs PyTorch oracle at batch {tin.shape[0]}: max_abs={diff_pt}")
                        del tin
                res_entry["status"] = "passed"
                candidate_results.append(res_entry)
                verified_candidates.append((cand, runtime, res_entry))
            except Exception as e:
                if runtime is not None:
                    try:
                        runtime.close()
                    except Exception:
                        pass
                res_entry["status"] = "correctness_failed"
                res_entry["rejection_reason"] = str(e)
                candidate_results.append(res_entry)
                continue

        if not verified_candidates:
            raise AutotuningError("Autotuner failed: no candidate passed compilation and correctness gate.")

        eval_inputs_by_b = {}
        try:
            # Phase 2: Interleaved Multi-Round Benchmarking Across All Verified Candidates
            # Pre-stage contiguous inputs per profile batch size so benchmarking reflects inference latency cleanly
            eval_batches = test_batches
            for b in eval_batches:
                if b == example_input.shape[0]:
                    eval_inputs_by_b[b] = np.ascontiguousarray(example_input)
                else:
                    eval_inputs_by_b[b] = np.ascontiguousarray(
                        np.tile(example_input[:1], (b, *([1] * (example_input.ndim - 1))))
                    )

            # 1. Warm-up all passing candidates equally across profile batch sizes
            for _, rt, _ in verified_candidates:
                for b in eval_batches:
                    inp_b = eval_inputs_by_b[b]
                    for _ in range(10):
                        rt.run(inp_b)

            # 2. Pure in-kernel isolated execution timing (3 interleaved rounds inside C++ via steady_clock)
            k_iters = 2000 if is_dyn else 10000

            k_samples = {cand.candidate_id: [] for cand, _, _ in verified_candidates}
            per_batch_latencies = {cand.candidate_id: {b: [] for b in eval_batches} for cand, _, _ in verified_candidates}
            round_exec_orders = []

            for round_idx in range(3):
                # Eliminate sequence bias by pseudo-randomizing candidate execution order per round
                round_rng = np.random.default_rng(2000 + round_idx)
                round_order = list(verified_candidates)
                round_rng.shuffle(round_order)
                round_exec_orders.append([c[0].candidate_id for c in round_order])

                for cand, rt, res_entry in round_order:
                    try:
                        total_k_lat = 0.0
                        valid_round = True
                        for b in eval_batches:
                            lat = rt.benchmark_kernel(eval_inputs_by_b[b], iters=k_iters)
                            if lat <= 0:
                                valid_round = False
                                break
                            per_batch_latencies[cand.candidate_id][b].append(lat)
                            total_k_lat += lat
                        if valid_round and total_k_lat > 0:
                            # Workload profile: average kernel latency across tested batch sizes
                            k_samples[cand.candidate_id].append(total_k_lat / len(eval_batches))
                        else:
                            if not res_entry.get("benchmark_warning"):
                                res_entry["benchmark_warning"] = "Non-positive kernel latency measured"
                    except Exception as e:
                        res_entry["benchmark_warning"] = str(e)

            for cand, rt, res_entry in verified_candidates:
                samples = k_samples.get(cand.candidate_id, [])
                res_entry["per_batch_kernel_latencies_us"] = {
                    str(b): float(np.median(per_batch_latencies[cand.candidate_id][b]))
                    for b in eval_batches if per_batch_latencies[cand.candidate_id][b]
                }
                if len(samples) == 3:
                    res_entry["in_kernel_latency_us"] = float(np.median(samples))
                else:
                    res_entry["in_kernel_latency_us"] = None
                    if not res_entry.get("benchmark_warning"):
                        res_entry["benchmark_warning"] = f"Incomplete benchmark rounds: {len(samples)}/3 succeeded"

            # 3. Interleaved end-to-end Python invocation measurements across EVERY profile batch size
            NUM_ROUNDS = 5
            ITERS_PER_ROUND = 20
            e2e_samples_by_batch = {
                cand.candidate_id: {b: [] for b in eval_batches} for cand, _, _ in verified_candidates
            }
            for round_idx in range(NUM_ROUNDS):
                round_rng = np.random.default_rng(3000 + round_idx)
                round_order = list(verified_candidates)
                round_rng.shuffle(round_order)
                round_exec_orders.append([c[0].candidate_id for c in round_order])
                for cand, rt, _ in round_order:
                    for b in eval_batches:
                        inp_b = eval_inputs_by_b[b]
                        bm = benchmark_function(lambda x=inp_b: rt.run(x), warmup_iters=3, measure_iters=ITERS_PER_ROUND)
                        e2e_samples_by_batch[cand.candidate_id][b].extend(bm["raw_samples_us"])

            # Record rigorous summary metrics for each candidate using documented aggregation policy
            for cand, rt, res_entry in verified_candidates:
                per_batch_e2e_meds = {}
                per_batch_e2e_iqrs = {}
                pooled_samples = []
                for b in eval_batches:
                    b_arr = np.array(e2e_samples_by_batch[cand.candidate_id][b], dtype=np.float64)
                    bq25, bq75 = float(np.percentile(b_arr, 25)), float(np.percentile(b_arr, 75))
                    per_batch_e2e_meds[str(b)] = float(np.median(b_arr))
                    per_batch_e2e_iqrs[str(b)] = float(bq75 - bq25)
                    pooled_samples.extend(e2e_samples_by_batch[cand.candidate_id][b])

                arr = np.array(pooled_samples, dtype=np.float64)
                agg_e2e_median = float(np.mean(list(per_batch_e2e_meds.values())))
                agg_e2e_iqr = float(np.mean(list(per_batch_e2e_iqrs.values())))
                res_entry["benchmark"] = {
                    "median_latency_us": agg_e2e_median,
                    "e2e_aggregation_policy": "mean_of_per_batch_medians",
                    "per_batch_e2e_latencies_us": per_batch_e2e_meds,
                    "per_batch_e2e_iqr_us": per_batch_e2e_iqrs,
                    "mean_latency_us": float(np.mean(arr)),
                    "min_latency_us": float(np.min(arr)),
                    "max_latency_us": float(np.max(arr)),
                    "std_dev_us": float(np.std(arr)),
                    "iqr_us": agg_e2e_iqr,
                    "measured_iterations": len(arr),
                    "in_kernel_latency_us": res_entry.get("in_kernel_latency_us")
                }

            # Phase 3: Statistically Defensible Candidate Selection
            best_candidate, best_latency, selection_rationale = self.select_best_candidate(verified_candidates)
            baseline_entry = next((cr for cr in verified_candidates if cr[0].candidate_id == "baseline_naive"), None)
            ref_entry = baseline_entry if baseline_entry else verified_candidates[0]
            ref_cand_id = ref_entry[0].candidate_id
            ref_median = ref_entry[2]["benchmark"]["median_latency_us"] if ref_entry[2].get("benchmark") else None

            if baseline_entry is not None:
                base_median = ref_median
                speedup = (base_median / best_latency) if (base_median and best_latency and best_latency > 0) else None
                rel_speedup = speedup
                baseline_cand_id = "baseline_naive"
            else:
                # No independent unfused baseline evaluated (e.g., force_fusion=True): do not fabricate 1.0x baseline speedup
                base_median = None
                speedup = None
                baseline_cand_id = None
                rel_speedup = (ref_median / best_latency) if (ref_median and best_latency and best_latency > 0) else None

            fusion_mode = (
                "forced" if force_fusion
                else ("auto" if enable_fusion is None else ("enabled" if enable_fusion else "disabled"))
            )
            has_fused_candidates = any(c.enable_fusion for c in candidates)

            tuning_report = {
                "schema_version": "2.0",
                "selected_candidate": best_candidate.to_dict(),
                "best_median_latency_us": best_latency,
                "baseline_candidate_id": baseline_cand_id,
                "baseline_median_latency_us": base_median,
                "measured_speedup": speedup,
                "reference_candidate_id": ref_cand_id,
                "reference_median_latency_us": ref_median,
                "relative_speedup_vs_reference": rel_speedup,
                "selection_rationale": selection_rationale,
                "machine_metadata": get_machine_metadata(),
                "round_execution_orders": round_exec_orders,
                "fusion_mode": fusion_mode,
                "fusion_candidates_enabled": bool(has_fused_candidates),
                "evaluated_candidates": [c.to_dict() for c in candidates],
                "max_workspace_bytes": max_workspace_bytes,
                "max_tuning_batch_bytes": max_tuning_batch_bytes,
                "e2e_aggregation_policy": "mean_of_per_batch_medians",
                "workload_batch_profile": test_batches,
                "candidate_evaluations": candidate_results
            }
        finally:
            eval_inputs_by_b.clear()
            for _, rt, _ in verified_candidates:
                try:
                    rt.close()
                except Exception:
                    pass

        # Save report and cache entry atomically
        if use_cache:
            os.makedirs(self.cache_dir, exist_ok=True)
            write_atomic_json(cache_file, tuning_report)

        report_path = os.path.join(artifacts_dir, "autotuning_report.json")
        write_atomic_json(report_path, tuning_report)

        return best_candidate, tuning_report
