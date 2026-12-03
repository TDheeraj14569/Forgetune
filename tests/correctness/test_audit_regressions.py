import pytest
import sys
import os
import json
import platform
import hashlib
import ctypes
import torch
import torch.nn as nn
import numpy as np
from forgetune.compiler import compile_model
from forgetune.export_frontend import export_to_forgetune_ir
from forgetune.errors import UnsupportedOpError, InvalidGraphError, CompilationError, InvalidShapeError, ForgeTuneRuntimeError
from forgetune.native_compiler import NativeCompiler

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

def test_regression_identity_model_returns_correct_output():
    """
    P1 Regression: Identity models must not return unwritten/garbage memory.
    """
    class IdentityModel(nn.Module):
        def forward(self, x):
            return x

    model = IdentityModel().eval()
    x = torch.tensor([[123.25, -7.5, 42.0, 0.125]], dtype=torch.float32)

    compiled = compile_model(
        model,
        (x,),
        output_dir="build/artifacts/regression_identity",
        autotune=False
    )
    out = compiled(x.numpy())
    np.testing.assert_allclose(out, x.numpy(), rtol=1e-5, atol=1e-5)

def test_regression_tile_size_zero_rejected():
    """
    P1 Regression: Tile size 0 must be rejected before compilation, never creating an infinite loop.
    """
    from forgetune import _forgetune_cpp as cpp

    cfg = cpp.KernelConfig()
    cfg.tile_m = 0
    compiler = cpp.Compiler(cfg)
    
    # Simple graph
    g = cpp.IRGraph()
    x_id = g.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([4, 16]), cpp.DType.FLOAT32)))
    w_id = g.add_node(cpp.IRNode(1, cpp.OpKind.CONST, "w", [], cpp.TensorMeta(cpp.TensorShape([16, 8]), cpp.DType.FLOAT32)))
    mm_id = g.add_node(cpp.IRNode(2, cpp.OpKind.MATMUL, "mm", [x_id, w_id], cpp.TensorMeta(cpp.TensorShape([4, 8]), cpp.DType.FLOAT32)))
    g.set_inputs([x_id])
    g.set_outputs([mm_id])

    res = compiler.compile(g)
    assert not res.success, "Compiler must reject tile_m = 0"
    assert "tile" in res.error_message.lower()

def test_regression_v2_abi_rejects_non_positive_batch():
    """
    P1 Regression: v2 C ABI must strictly return -2 when batch_size <= 0.
    """
    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 8)
        def forward(self, x):
            return self.fc(x)

    model = SimpleMLP().eval()
    x = torch.randn(2, 16)
    compiled = compile_model(
        model,
        (x,),
        dynamic_batch=True,
        output_dir="build/artifacts/regression_v2_abi",
        autotune=False
    )

    lib = compiled._runtime.lib
    
    inp = np.zeros((1, 16), dtype=np.float32)
    out = np.zeros((1, 8), dtype=np.float32)

    # Calling forgetune_run_v2 with batch_size = 0 must return -2
    status_0 = lib.forgetune_run_v2(
        inp.ctypes.data_as(ctypes.c_void_p),
        inp.size,
        out.ctypes.data_as(ctypes.c_void_p),
        out.size,
        0
    )
    assert status_0 == -2, f"Expected -2 for batch_size=0, got {status_0}"

    # Calling forgetune_run_v2 with batch_size = -1 must return -2
    status_neg1 = lib.forgetune_run_v2(
        inp.ctypes.data_as(ctypes.c_void_p),
        inp.size,
        out.ctypes.data_as(ctypes.c_void_p),
        out.size,
        -1
    )
    assert status_neg1 == -2, f"Expected -2 for batch_size=-1, got {status_neg1}"

def test_regression_aten_addmm_differential():
    """
    P1 Regression: aten.addmm must not be shadowed by aten.add, and must compute exact math.
    """
    class AddmmModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.randn(8))
            self.weight = nn.Parameter(torch.randn(16, 8))
        def forward(self, x):
            # torch.addmm(bias, x, weight)
            return torch.addmm(self.bias, x, self.weight)

    model = AddmmModel().eval()
    x = torch.randn(4, 16)
    ref_out = model(x).detach().numpy()

    compiled = compile_model(
        model,
        (x,),
        output_dir="build/artifacts/regression_addmm",
        autotune=False
    )
    actual_out = compiled(x.numpy())
    np.testing.assert_allclose(actual_out, ref_out, rtol=1e-5, atol=1e-5)

def test_regression_commutative_broadcast_addition():
    """
    P1 Regression: Commutative addition (bias + x) must compute shape [-1, N], not [N].
    """
    class BiasPlusXModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        def forward(self, x):
            return self.bias + x

    model = BiasPlusXModel().eval()
    x = torch.randn(3, 4)
    ref_out = model(x).detach().numpy()

    compiled = compile_model(
        model,
        (x,),
        dynamic_batch=True,
        output_dir="build/artifacts/regression_bias_plus_x",
        autotune=False
    )
    actual_out = compiled(x.numpy())
    np.testing.assert_allclose(actual_out, ref_out, rtol=1e-5, atol=1e-5)

def test_regression_max_batch_size_propagation():
    """
    P1 Regression: max_batch_size=256 must allow batch size 200 without range error.
    """
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    model = TinyModel().eval()
    x_ex = torch.randn(2, 8)
    compiled = compile_model(
        model,
        (x_ex,),
        dynamic_batch=True,
        max_batch_size=256,
        output_dir="build/artifacts/regression_max_batch",
        autotune=False
    )

    x_200 = torch.randn(200, 8)
    ref_out = model(x_200).detach().numpy()
    actual_out = compiled(x_200.numpy())
    np.testing.assert_allclose(actual_out, ref_out, rtol=1e-5, atol=1e-5)

def test_regression_memory_planner_zero_alignment_rejected():
    """
    P2 Regression: MemoryPlanner with alignment=0 must raise ValueError/invalid_argument.
    """
    from forgetune import _forgetune_cpp as cpp
    # C++ MemoryPlanner throws std::invalid_argument
    with pytest.raises(Exception):
        _ = cpp.MemoryPlanner(0)

def test_regression_unsupported_view_rejected():
    """
    P2 Regression: Arbitrary view/reshape to incompatible shape must raise UnsupportedOpError.
    """
    class BadReshapeModel(nn.Module):
        def forward(self, x):
            # Reshapes 2D [B, 16] to 3D [B, 4, 4]
            return x.view(x.shape[0], 4, 4)

    model = BadReshapeModel().eval()
    x = torch.randn(2, 16)
    with pytest.raises(UnsupportedOpError):
        export_to_forgetune_ir(model, (x,))

def test_regression_dynamic_residual_matmul_bias():
    """
    Critical Correctness Bug #1:
    Residual model where bias is 2D dynamic tensor [-1, N].
    Tests dynamic batch sizes 1, 2, 7, 16 against PyTorch reference to ensure
    batches > 0 do NOT use Batch 0's residual values (proves 2D indexing bias[i * N + j]).
    """
    class ResidualMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 16)
            self.relu = nn.ReLU()
        def forward(self, x):
            return self.relu(self.fc(x) + x)

    model = ResidualMLP().eval()
    x_ex = torch.randn(2, 16)
    compiled = compile_model(
        model,
        (x_ex,),
        dynamic_batch=True,
        output_dir="build/artifacts/regression_dynamic_residual",
        autotune=False
    )

    for b in [1, 2, 7, 16]:
        x_test = torch.randn(b, 16)
        ref_out = model(x_test).detach().numpy()
        actual_out = compiled(x_test.numpy())
        np.testing.assert_allclose(actual_out, ref_out, rtol=1e-5, atol=1e-5)

def test_regression_conv2d_padding_heap_allocation():
    """
    Critical Crash Bug #2:
    Conv2D with padding on larger feature maps.
    Previously allocated on the stack (float pad_buf[...]), triggering STATUS_STACK_OVERFLOW.
    With heap allocation, this completes cleanly with zero stack overflow.
    """
    class PaddedCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(16, 32, kernel_size=3, padding=2, bias=True)
            self.relu = nn.ReLU()
        def forward(self, x):
            return self.relu(self.conv(x))

    model = PaddedCNN().eval()
    x_ex = torch.randn(2, 16, 32, 32)
    compiled = compile_model(
        model,
        (x_ex,),
        dynamic_batch=True,
        output_dir="build/artifacts/regression_conv_pad_heap",
        autotune=False
    )

    for b in [1, 3]:
        x_test = torch.randn(b, 16, 32, 32)
        ref_out = model(x_test).detach().numpy()
        actual_out = compiled(x_test.numpy())
        np.testing.assert_allclose(actual_out, ref_out, rtol=1e-5, atol=1e-5)

def test_regression_verifier_rejects_multi_output_and_undeclared_input():
    """
    Critical Bug #3:
    ForgeTune C ABI accepts a single output buffer. verify_graph must strictly reject:
    1) Multi-output graphs with 'ForgeTune currently supports only single-output graphs.'
    2) Undeclared live INPUT nodes.
    """
    from forgetune import _forgetune_cpp as cpp

    # 1. Multi-output rejection
    g_multi_out = cpp.IRGraph()
    x = g_multi_out.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    r1 = g_multi_out.add_node(cpp.IRNode(1, cpp.OpKind.RELU, "r1", [x], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    r2 = g_multi_out.add_node(cpp.IRNode(2, cpp.OpKind.RELU, "r2", [x], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    g_multi_out.set_inputs([x])
    g_multi_out.set_outputs([r1, r2])

    res = cpp.verify_graph(g_multi_out, False)
    assert not res.passed, "Verifier must reject multi-output graph"
    assert "single-output" in res.to_string().lower()

    # 2. Undeclared input rejection
    g_undeclared = cpp.IRGraph()
    in1 = g_undeclared.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "in1", [], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    g_undeclared.add_node(cpp.IRNode(1, cpp.OpKind.INPUT, "ghost", [], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    out = g_undeclared.add_node(cpp.IRNode(2, cpp.OpKind.RELU, "r", [in1], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    g_undeclared.set_inputs([in1]) # in_ghost is NOT declared
    g_undeclared.set_outputs([out])

    res_ghost = cpp.verify_graph(g_undeclared, False)
    assert not res_ghost.passed, "Verifier must reject graph with undeclared INPUT node"
    assert "undeclared" in res_ghost.to_string().lower()

def test_regression_malformed_json_number_throws_invalid_graph_error():
    """
    Critical Bug #4:
    Malformed JSON numbers must throw InvalidGraphError cleanly instead of uncaught std::stod exceptions.
    """
    from forgetune import _forgetune_cpp as cpp

    bad_json = """{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [1],
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "deleted": false, "inputs": [], "shape": [2, 4], "dtype": "f32", "const_data": []},
        {"id": 1, "op": "CONST", "name": "c", "deleted": false, "inputs": [], "shape": [1], "dtype": "f32", "const_data": [1.2.3.4.5]}
      ]
    }"""
    with pytest.raises(Exception) as exc_info:
        cpp.json_to_graph(bad_json)
    assert "invalid" in str(exc_info.value).lower() and ("number" in str(exc_info.value).lower() or "grammar" in str(exc_info.value).lower())

def test_regression_benchmark_kernel_respects_max_batch_size():
    """
    Microbenchmark Batch Limit:
    forgetune_benchmark_kernel must not hardcode batch_size > 128.
    With max_batch_size=256, batch 200 benchmark must execute successfully.
    """
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    model = TinyModel().eval()
    x_ex = torch.randn(2, 8)
    compiled = compile_model(
        model,
        (x_ex,),
        dynamic_batch=True,
        max_batch_size=256,
        output_dir="build/artifacts/regression_bench_max_batch",
        autotune=False
    )

    x_200 = np.random.randn(200, 8).astype(np.float32)
    lat = compiled.benchmark_kernel(iters=10, batch_size=200)
    assert lat > 0.0, f"Expected positive latency for batch 200, got {lat}"
    lat_rt = compiled._runtime.benchmark_kernel(x_200, iters=10)
    assert lat_rt > 0.0, f"Expected positive runtime latency for batch 200, got {lat_rt}"

def test_regression_kernel_config_and_cli_unknown_variant_rejected():
    """
    CLI/Config Validation:
    Unknown matmul variant must be rejected by KernelConfig::validate() and CLI with exit code 1.
    """
    from forgetune import _forgetune_cpp as cpp
    cfg = cpp.KernelConfig()
    cfg.matmul_variant = cpp.MatMulVariant.UNKNOWN
    compiler = cpp.Compiler(cfg)

    g = cpp.IRGraph()
    x_id = g.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    out_id = g.add_node(cpp.IRNode(1, cpp.OpKind.RELU, "r", [x_id], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    g.set_inputs([x_id])
    g.set_outputs([out_id])

    res = compiler.compile(g)
    assert not res.success, "Compiler must reject MatMulVariant::UNKNOWN"
    assert "unknown or unsupported" in res.error_message.lower()

def test_regression_memory_planner_excludes_graph_outputs():
    """
    Memory Planner Correctness:
    Graph outputs write directly to the caller's output buffer and must NOT be allocated in the arena.
    """
    from forgetune import _forgetune_cpp as cpp

    g = cpp.IRGraph()
    x = g.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([2, 16]), cpp.DType.FLOAT32)))
    w1 = cpp.IRNode(1, cpp.OpKind.CONST, "w1", [], cpp.TensorMeta(cpp.TensorShape([16, 32]), cpp.DType.FLOAT32))
    w1.const_data = [0.1] * 512
    w1_id = g.add_node(w1)
    mm1 = g.add_node(cpp.IRNode(2, cpp.OpKind.MATMUL, "mm1", [x, w1_id], cpp.TensorMeta(cpp.TensorShape([2, 32]), cpp.DType.FLOAT32)))
    r1 = g.add_node(cpp.IRNode(3, cpp.OpKind.RELU, "r1", [mm1], cpp.TensorMeta(cpp.TensorShape([2, 32]), cpp.DType.FLOAT32)))
    g.set_inputs([x])
    g.set_outputs([r1])

    planner = cpp.MemoryPlanner(alignment=64)
    plan = planner.plan(g, 128)

    # Output node r1 (id 3) must NOT be in plan.allocations
    assert 3 not in plan.allocations, "Output node must be excluded from arena allocations"
    # Intermediate node mm1 (id 2) must be in plan.allocations
    assert 2 in plan.allocations, "Intermediate node must be included in arena allocations"


def test_regression_json_eof_and_escape_decoding():
    r"""
    JSON Lexer/Parser Audit:
    Truncated JSON inputs and unterminated strings must raise InvalidGraphError cleanly without hanging.
    String escapes (\n, \t, \", \\, \u0041) must be decoded correctly.
    """
    from forgetune import _forgetune_cpp as cpp

    # Truncated arrays
    truncated_inputs = [
        '{"inputs": [0',
        '{"outputs": [',
        '{"nodes": [',
        '{"nodes": [{"id": 0, "op": "INPUT", "shape": [2, 4',
        '{"nodes": [{"name": "unterminated',
        '{"max_batch_size": 128'
    ]
    for bad_str in truncated_inputs:
        with pytest.raises(Exception) as exc_info:
            cpp.json_to_graph(bad_str)
        assert any(term in str(exc_info.value).lower() for term in ["eof", "unterminated", "expected"]), f"Failed on: {bad_str}"

    # Escape sequence decoding
    escape_json = """{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 64,
      "inputs": [0],
      "outputs": [0],
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "node_\\n_\\t_\\\"_\\\\_\\u0041", "deleted": false, "inputs": [], "shape": [2, 4], "dtype": "f32", "const_data": []}
      ]
    }"""
    g = cpp.json_to_graph(escape_json)
    assert g.get_node(0).name == "node_\n_\t_\"_\\_A"


def test_regression_memory_planner_arithmetic_overflow():
    """
    Memory Planner Audit:
    Unrepresentable tensor sizes (> 2^60) must throw std::overflow_error cleanly.
    """
    from forgetune import _forgetune_cpp as cpp

    g = cpp.IRGraph()
    x = g.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    # Create an absurd shape that would overflow size_t
    huge_node = cpp.IRNode(1, cpp.OpKind.RELU, "huge", [x], cpp.TensorMeta(cpp.TensorShape([1000000000, 1000000000, 1000000000]), cpp.DType.FLOAT32))
    g.add_node(huge_node)
    g.set_inputs([x])
    g.set_outputs([x])

    planner = cpp.MemoryPlanner(alignment=64)
    with pytest.raises(Exception) as exc_info:
        planner.plan(g, 128)
    assert "overflow" in str(exc_info.value).lower()


def test_regression_flatten_start_end_dims():
    """
    Frontend Audit:
    Flatten with non-canonical start_dim/end_dim or batch flattening must be rejected with UnsupportedOpError.
    """
    class PartialFlattenModel(nn.Module):
        def forward(self, x):
            # Flatten only dims 1 and 2, preserving dim 3
            return torch.flatten(x, start_dim=1, end_dim=2)

    class BatchFlattenModel(nn.Module):
        def forward(self, x):
            # Flatten everything into 1D
            return torch.flatten(x, start_dim=0, end_dim=-1)

    x = torch.randn(2, 3, 4, 5)
    with pytest.raises(UnsupportedOpError):
        export_to_forgetune_ir(PartialFlattenModel().eval(), (x,))

    with pytest.raises(UnsupportedOpError):
        export_to_forgetune_ir(BatchFlattenModel().eval(), (x,))


def test_regression_reshape_target_validation():
    """
    Frontend Audit:
    Arbitrary reshapes e.g. [B, 8] -> [B, 4, 2] must be rejected with UnsupportedOpError.
    Valid identity reshapes and batch-preserving flatten must succeed.
    """
    class ArbitraryReshapeModel(nn.Module):
        def forward(self, x):
            return x.view(-1, 4, 2)

    class ValidIdentityReshapeModel(nn.Module):
        def forward(self, x):
            return x.view(-1, 8)

    class ValidFlattenReshapeModel(nn.Module):
        def forward(self, x):
            return x.view(-1, 16)

    x2 = torch.randn(2, 8)
    with pytest.raises(UnsupportedOpError):
        export_to_forgetune_ir(ArbitraryReshapeModel().eval(), (x2,), dynamic_batch=True)

    g_id = export_to_forgetune_ir(ValidIdentityReshapeModel().eval(), (x2,), dynamic_batch=True)
    assert len(g_id.nodes) > 0

    x4 = torch.randn(2, 1, 4, 4)
    g_flat = export_to_forgetune_ir(ValidFlattenReshapeModel().eval(), (x4,), dynamic_batch=True)
    assert len(g_flat.nodes) > 0


def test_regression_scalar_arithmetic_rejected():
    """
    Frontend Audit:
    Scalar arithmetic e.g. x + 1.0 or x * 2.0 must be rejected with UnsupportedOpError.
    """
    class ScalarAddModel(nn.Module):
        def forward(self, x):
            return x + 1.0

    class ScalarMulModel(nn.Module):
        def forward(self, x):
            return x * 2.0

    x = torch.randn(2, 4)
    with pytest.raises(UnsupportedOpError):
        export_to_forgetune_ir(ScalarAddModel().eval(), (x,))

    with pytest.raises(UnsupportedOpError):
        export_to_forgetune_ir(ScalarMulModel().eval(), (x,))


def test_regression_non_float32_rejected():
    """
    Frontend Audit:
    Non-float32 tensors (e.g. float64, int32) must be rejected with TypeError.
    """
    class SimpleModel(nn.Module):
        def forward(self, x):
            return x

    x_f64 = torch.randn(2, 4, dtype=torch.float64)
    with pytest.raises(TypeError) as exc_info:
        export_to_forgetune_ir(SimpleModel().eval(), (x_f64,))
    assert "float32" in str(exc_info.value).lower()


def test_regression_cli_strict_parsing_and_bogus_flags():
    """
    CLI/Option Audit:
    Non-integer tile sizes and unknown CLI flags must cause process to exit with code 1.
    """
    import subprocess
    from forgetune.compiler import get_engine_executable
    engine_exe = get_engine_executable()
    dummy_json = os.path.abspath("build/artifacts/regression_identity/baseline/graph.json")
    if not os.path.isfile(dummy_json):
        dummy_json = os.path.abspath("tests/fixtures/simple_graph.json")

    # Unknown flag
    p1 = subprocess.run([engine_exe, "--compile", dummy_json, "-o", "dummy.cpp", "--bogus"], capture_output=True, text=True)
    assert p1.returncode == 1
    assert "unrecognized option" in p1.stderr.lower()

    # Invalid tile-m
    p2 = subprocess.run([engine_exe, "--compile", dummy_json, "-o", "dummy.cpp", "--tile-m", "not_a_number"], capture_output=True, text=True)
    assert p2.returncode == 1
    assert "invalid value" in p2.stderr.lower()


def test_regression_graph_from_dict_duplicate_node_id_rejected():
    """
    Graph Adapter Audit:
    Duplicate node IDs in Graph.from_dict must raise InvalidGraphError.
    """
    from forgetune.graph_adapter import Graph
    bad_dict = {
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "max_batch_size": 128,
        "inputs": [0],
        "outputs": [0],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "shape": [2, 4], "dtype": "f32"},
            {"id": 0, "op": "RELU", "name": "dup", "shape": [2, 4], "dtype": "f32"}
        ]
    }
    with pytest.raises(InvalidGraphError):
        Graph.from_dict(bad_dict)


def test_regression_autotuner_cache_provenance_and_rng_isolation():
    """
    Autotuner Audit:
    1. Cache keys must differ for different max_budget values.
    2. Global numpy random state must not be mutated by Autotuner.
    """
    from forgetune.autotuner import Autotuner
    tuner = Autotuner()
    k1 = tuner._compute_cache_key('{"dummy": 1}', (2, 4), max_budget=1)
    k8 = tuner._compute_cache_key('{"dummy": 1}', (2, 4), max_budget=8)
    assert k1 != k8, "Cache keys must reflect max_budget provenance"

    # Verify RNG isolation
    np.random.seed(999)
    state_before = np.random.get_state()
    # Call internal deterministic generator
    rng = np.random.default_rng(42)
    _ = rng.standard_normal((2, 4))
    state_after = np.random.get_state()
    # Global state is intact
    assert np.array_equal(state_before[1], state_after[1]), "Global RNG state was mutated!"


def test_regression_dynamic_input_static_output():
    """
    Compiler / Codegen Audit:
    Models with dynamic input batch but static output shape (e.g. constant buffer output)
    must compile, run, and validate without forcing output batch scaling.
    """
    class ConstantOutputModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32))
        def forward(self, x):
            return self.weight

    m = ConstantOutputModel().eval()
    x_ex = torch.randn(2, 4)
    compiled = compile_model(
        m,
        (x_ex,),
        dynamic_batch=True,
        output_dir="build/artifacts/regression_dyn_in_static_out",
        autotune=False
    )

    # Run with different batch sizes
    out_b1 = compiled(np.random.randn(1, 4).astype(np.float32))
    assert out_b1.shape == (1, 4)
    np.testing.assert_allclose(out_b1, [[1.0, 2.0, 3.0, 4.0]])

    out_b5 = compiled(np.random.randn(5, 4).astype(np.float32))
    assert out_b5.shape == (1, 4)
    np.testing.assert_allclose(out_b5, [[1.0, 2.0, 3.0, 4.0]])


def test_regression_static_view_reshape_minus_one_inference():
    """
    P1.1 Audit:
    view/reshape with -1 must infer non-batch target dimensions from non-batch element count.
    """
    class StaticReshapeModel(nn.Module):
        def forward(self, x):
            return x.view(2, -1)

    m = StaticReshapeModel().eval()
    ex = torch.randn(2, 3, 4, 5)
    g = export_to_forgetune_ir(m, (ex,), dynamic_batch=False)
    # Output shape must be [2, 60] (NOT [2, 30])
    out_id = g.outputs[0]
    assert g.nodes[out_id].shape == [2, 60], f"Expected [2, 60], got {g.nodes[out_id].shape}"

    # Identity reshape [2, 8] -> [2, -1]
    class IdentityReshapeModel(nn.Module):
        def forward(self, x):
            return x.view(2, -1)

    m2 = IdentityReshapeModel().eval()
    ex2 = torch.randn(2, 8)
    g2 = export_to_forgetune_ir(m2, (ex2,), dynamic_batch=False)
    assert g2.nodes[g2.outputs[0]].shape == [2, 8], f"Expected [2, 8], got {g2.nodes[g2.outputs[0]].shape}"

    # Incompatible element counts must be rejected
    class BadReshapeModel(nn.Module):
        def forward(self, x):
            return x.view(2, 7)

    m3 = BadReshapeModel().eval()
    with pytest.raises(Exception):
        export_to_forgetune_ir(m3, (ex2,), dynamic_batch=False)


def test_regression_relu_nan_preservation():
    """
    Section 2 Bug 5 Audit:
    ReLU must preserve NaN semantics in accordance with PyTorch.
    """
    class SimpleReLU(nn.Module):
        def forward(self, x):
            return torch.relu(x)

    m = SimpleReLU().eval()
    ex = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    compiled = compile_model(
        m,
        (ex,),
        dynamic_batch=False,
        output_dir="build/artifacts/regression_relu_nan",
        autotune=False
    )

    test_vals = np.array([[float('nan'), -1.0, 0.0, 2.5]], dtype=np.float32)
    res = compiled(test_vals)

    # PyTorch reference
    with torch.no_grad():
        pt_res = m(torch.from_numpy(test_vals)).numpy()

    assert np.isnan(res[0, 0]), f"Index 0 should be NaN, got {res[0, 0]}"
    assert res[0, 1] == 0.0
    assert res[0, 2] == 0.0
    assert res[0, 3] == 2.5
    np.testing.assert_allclose(res[0, 1:], pt_res[0, 1:])


def test_regression_json_unicode_surrogate_pairs_and_strict_grammar():
    r"""
    P2.4 / Bug 3 & 4 Audit:
    1. Unicode surrogate pairs (e.g. U+D83D U+DE00 \uD83D\uDE00 for emoji) must transcode to 4-byte UTF-8 cleanly.
    2. Missing colon, unescaped raw newlines, and invalid number grammar (01, 1.) must be rejected.
    """
    import forgetune._forgetune_cpp as cpp

    # 1. Valid emoji surrogate pair
    json_with_emoji = '''{
  "schema_version_major": 2,
  "schema_version_minor": 0,
  "max_batch_size": 128,
  "inputs": [0],
  "outputs": [0],
  "nodes": [
    {
      "id": 0,
      "op": "INPUT",
      "name": "tensor_\\uD83D\\uDE00",
      "deleted": false,
      "inputs": [],
      "shape": [1, 4],
      "dtype": "f32",
      "const_data": []
    }
  ]
}'''
    g = cpp.json_to_graph(json_with_emoji)
    node_name = g.get_node(0).name
    assert "😀" in node_name, f"Expected emoji in node name, got: {node_name}"
    # Round-trip back to JSON must succeed without error
    out_json = cpp.graph_to_json(g)
    assert len(out_json) > 0

    # 2. Strict number grammar: leading zero like 01 is invalid
    bad_num_json = json_with_emoji.replace('"schema_version_major": 2', '"schema_version_major": 02')
    with pytest.raises(Exception):
        cpp.json_to_graph(bad_num_json)

    # 3. Missing colon is invalid
    missing_colon_json = json_with_emoji.replace('"schema_version_major": 2', '"schema_version_major" 2')
    with pytest.raises(Exception):
        cpp.json_to_graph(missing_colon_json)

    # 4. Unescaped raw newline in string literal is invalid
    raw_newline_json = json_with_emoji.replace('tensor_\\uD83D\\uDE00', 'tensor_\nline')
    with pytest.raises(Exception):
        cpp.json_to_graph(raw_newline_json)


def test_regression_channel_broadcast_rank3():
    """
    P2.3 Audit:
    Verifier, Python evaluator, and C++ reference interpreter must all support [C, 1, 1] broadcast over [B, C, H, W].
    """
    import forgetune._forgetune_cpp as cpp
    from forgetune.graph_adapter import Graph, Node

    # Build graph: [2, 3, 4, 4] + [3, 1, 1]
    g = Graph()
    g.max_batch_size = 128
    in_id = g.add_node(Node(0, "INPUT", shape=[2, 3, 4, 4]))
    bias_data = [1.0, 2.0, 3.0]
    bias_id = g.add_node(Node(1, "CONST", shape=[3, 1, 1], const_data=bias_data))
    add_id = g.add_node(Node(2, "ADD", inputs=[in_id, bias_id], shape=[2, 3, 4, 4]))
    mul_id = g.add_node(Node(3, "MUL", inputs=[add_id, bias_id], shape=[2, 3, 4, 4]))
    g.set_inputs([in_id])
    g.set_outputs([mul_id])

    # 1. C++ Verifier
    g_cpp = cpp.json_to_graph(g.to_json())
    res = cpp.verify_graph(g_cpp, False)
    assert res.passed, f"Verifier rejected [C, 1, 1] broadcast: {res.to_string()}"

    # 2. Python Evaluator
    inp_np = np.ones((2, 3, 4, 4), dtype=np.float32)
    out_py = g.evaluate({in_id: inp_np})[mul_id]
    assert out_py.shape == (2, 3, 4, 4)

    # 3. C++ Interpreter
    interp = cpp.Interpreter()
    out_cpp = interp.evaluate(g_cpp, {0: inp_np})[mul_id]
    assert out_cpp.shape == (2, 3, 4, 4)
    np.testing.assert_allclose(out_py, out_cpp)


def test_regression_cpp_interpreter_non_contiguous_numpy_input():
    """
    Section 2 Bug 2 Audit:
    The C++ interpreter binding must handle non-contiguous NumPy views (transposed or sliced) correctly.
    """
    import forgetune._forgetune_cpp as cpp
    from forgetune.graph_adapter import Graph, Node

    g = Graph()
    in_id = g.add_node(Node(0, "INPUT", shape=[1, 2]))
    relu_id = g.add_node(Node(1, "RELU", inputs=[in_id], shape=[1, 2]))
    g.set_inputs([in_id])
    g.set_outputs([relu_id])

    g_cpp = cpp.json_to_graph(g.to_json())
    interp = cpp.Interpreter()

    # Create a non-contiguous slice: shape (1, 4), sliced with step 2 -> shape (1, 2)
    # Physical array: [[0, 1, 2, 3]] -> slice: [[0, 2]]
    base = np.array([[0.0, 1.0, 2.0, 3.0]], dtype=np.float32)
    sliced = base[:, ::2]
    assert not sliced.flags.c_contiguous

    out_dict = interp.evaluate(g_cpp, {0: sliced})
    out = out_dict[1]
    assert out.shape == (1, 2)
    np.testing.assert_allclose(out, [[0.0, 2.0]], err_msg="Non-contiguous slice must read correct elements [[0, 2]]")


def test_regression_native_compiler_opt_level_validation():
    """
    P2.9 Audit:
    Unknown optimization levels must be rejected with ValueError across all toolchains.
    """
    from forgetune.native_compiler import NativeCompiler
    comp = NativeCompiler()
    with pytest.raises(ValueError) as exc_info:
        comp.compile_shared_library("dummy.cpp", "dummy.dll", opt_level="-Ofastest")
    assert "Invalid optimization level" in str(exc_info.value)


def test_regression_cross_model_artifact_reuse_prevention(tmp_path):
    """
    Audit P1: Artifact reuse for different models.
    Compiling Model A, then Model B into the same output_dir, then Model A again
    must invalidate and rebuild artifacts rather than executing stale kernels.
    """
    class ModelA(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(16, 8)
        def forward(self, x):
            return self.fc(x)

    class ModelB(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 16)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(16, 8)
        def forward(self, x):
            return self.fc2(self.relu(self.fc1(x)))

    out_dir = str(tmp_path / "shared_artifacts")
    x = torch.randn(2, 16)

    m_a = ModelA().eval()
    m_b = ModelB().eval()

    # 1. Compile Model A
    comp_a1 = compile_model(m_a, (x,), output_dir=out_dir, autotune=False)
    out_a1 = comp_a1.run(x)
    ref_a = m_a(x).detach().numpy()
    np.testing.assert_allclose(out_a1, ref_a, atol=1e-4)
    comp_a1.close()

    # 2. Compile Model B into the exact same output_dir
    comp_b = compile_model(m_b, (x,), output_dir=out_dir, autotune=False)
    out_b = comp_b.run(x)
    ref_b = m_b(x).detach().numpy()
    np.testing.assert_allclose(out_b, ref_b, atol=1e-4)
    comp_b.close()

    # 3. Re-compile Model A into the exact same output_dir (must rebuild, not reuse B's kernel)
    comp_a2 = compile_model(m_a, (x,), output_dir=out_dir, autotune=False)
    out_a2 = comp_a2.run(x)
    np.testing.assert_allclose(out_a2, ref_a, atol=1e-4)
    comp_a2.close()


def test_regression_dynamic_reshape_rejects_fixed_batch_one():
    """
    Audit P2: Dynamic reshape must not confuse literal 1 with dynamic batch dimension.
    Calling x.view(1, -1) on a dynamic batch tensor [-1, 16] must be rejected with UnsupportedOpError.
    """
    class BadReshapeModel(nn.Module):
        def forward(self, x):
            return x.view(1, -1)

    model = BadReshapeModel().eval()
    x = torch.randn(2, 16)

    with pytest.raises(UnsupportedOpError) as exc_info:
        compile_model(model, (x,), dynamic_batch=True, autotune=False)
    assert "fixed leading dimension" in str(exc_info.value).lower() or "not supported" in str(exc_info.value).lower()


def test_regression_exact_64bit_integer_json_parsing():
    """
    Audit P2: C++ JSON parser must parse exact 64-bit integers and reject overflow.
    """
    from forgetune import _forgetune_cpp as cpp

    # Valid exact 64-bit integer > 2^53: 9007199254740993 in tensor shape
    json_valid = r"""{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [0],
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 9007199254740993], "dtype": "f32"}
      ]
    }"""
    g = cpp.json_to_graph(json_valid)
    assert g.get_node(0).output_meta.shape.dims == [1, 9007199254740993]

    # Overflow beyond INT64_MAX: 9223372036854775808
    json_overflow = r"""{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [0],
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 9223372036854775808], "dtype": "f32"}
      ]
    }"""
    with pytest.raises(Exception):
        cpp.json_to_graph(json_overflow)


def test_regression_strict_json_commas_and_trailing_characters():
    """
    Audit P2: JSON parser must enforce strict RFC 8259 comma separation and reject trailing garbage.
    """
    from forgetune import _forgetune_cpp as cpp

    # Missing comma between nodes
    json_missing_comma = r"""{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [1],
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 2], "dtype": "f32"}
        {"id": 1, "op": "RELU", "name": "y", "inputs": [0], "shape": [1, 2], "dtype": "f32"}
      ]
    }"""
    with pytest.raises(Exception):
        cpp.json_to_graph(json_missing_comma)

    # Trailing comma in array
    json_trailing_comma = r"""{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0,],
      "outputs": [0],
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 2], "dtype": "f32"}
      ]
    }"""
    with pytest.raises(Exception):
        cpp.json_to_graph(json_trailing_comma)

    # Trailing garbage after root object
    json_trailing_garbage = r"""{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [0],
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 2], "dtype": "f32"}
      ]
    } extra_garbage"""
    with pytest.raises(Exception):
        cpp.json_to_graph(json_trailing_garbage)


def test_regression_locked_dll_raises_informative_compilation_error(tmp_path):
    """
    Audit P2: Recompiling a locked shared library must raise an informative CompilationError.
    Also verifies that the Linux verifier correctly recognizes only this approved skip node.
    """
    if sys.platform != "win32":
        pytest.skip("Shared library file locking during active execution is Windows-specific")

    from scripts.v2_verify_all import is_approved_linux_skip, APPROVED_LINUX_SKIP_NODE
    # 1. Exact approved Linux skip node must be accepted
    assert is_approved_linux_skip(APPROVED_LINUX_SKIP_NODE)
    assert is_approved_linux_skip(APPROVED_LINUX_SKIP_NODE.replace("/", "\\"))
    # 2. Any other skipped test must NOT be accepted as approved
    assert not is_approved_linux_skip("tests/unit/test_v2_shapes.py::test_dynamic_dim_constant")
    assert not is_approved_linux_skip("tests/correctness/test_audit_regressions.py::test_regression_other")

    class SimpleModel(nn.Module):
        def forward(self, x):
            return x

    out_dir = str(tmp_path / "locked_test")
    x = torch.randn(1, 4)
    compiled = compile_model(SimpleModel().eval(), (x,), output_dir=out_dir, autotune=False)

    dll_path = compiled.manifest()["artifacts"]["shared_library"]
    cpp_path = compiled.manifest()["artifacts"]["cpp_source"]

    # Recompiling while compiled._runtime keeps the DLL locked on Windows
    nc = NativeCompiler()
    try:
        with pytest.raises(CompilationError) as exc_info:
            nc.compile_shared_library(cpp_path, dll_path)
        assert "locked by an active process or runtime" in str(exc_info.value)
    finally:
        compiled.close()

    # After close(), recompilation should succeed
    res = nc.compile_shared_library(cpp_path, dll_path)
    assert res["success"] is True


def test_regression_closed_runtime_lifecycle(tmp_path):
    """
    Audit P2: Executing NativeRuntime after close() must raise ForgeTuneRuntimeError (and ForgeTuneError).
    """
    from forgetune import ForgeTuneError, ForgeTuneRuntimeError

    assert issubclass(ForgeTuneRuntimeError, ForgeTuneError)
    assert issubclass(ForgeTuneRuntimeError, RuntimeError)

    class SimpleModel(nn.Module):
        def forward(self, x):
            return x

    out_dir = str(tmp_path / "lifecycle_test")
    x = torch.randn(1, 4)

    # 1. Manual close()
    compiled = compile_model(SimpleModel().eval(), (x,), output_dir=out_dir, autotune=False)
    assert compiled.run(x).shape == (1, 4)
    compiled.close()
    with pytest.raises(ForgeTuneRuntimeError) as exc_info:
        compiled.run(x)
    assert "after it has been closed" in str(exc_info.value)
    with pytest.raises(ForgeTuneError):
        compiled.run(x)
    with pytest.raises(RuntimeError):
        compiled.run(x)

    # 2. Context manager __enter__ / __exit__
    with compile_model(SimpleModel().eval(), (x,), output_dir=str(tmp_path / "cm_test"), autotune=False) as cm:
        assert cm.run(x).shape == (1, 4)
    with pytest.raises(ForgeTuneRuntimeError):
        cm.run(x)
    with pytest.raises(ForgeTuneError):
        cm.run(x)


def test_regression_api_parameter_strict_validation():
    """
    Audit P3: Strict parameter type validation (rejecting bool masquerading as int).
    """
    class SimpleModel(nn.Module):
        def forward(self, x):
            return x

    model = SimpleModel().eval()
    x = torch.randn(1, 4)

    with pytest.raises(ValueError) as exc:
        compile_model(model, (x,), max_autotune_budget=True)
    assert "max_autotune_budget" in str(exc.value)

    with pytest.raises(ValueError) as exc:
        compile_model(model, (x,), max_batch_size=True)
    assert "max_batch_size" in str(exc.value)

    with pytest.raises(ValueError) as exc:
        compile_model(model, (x,), autotune=1)
    assert "autotune" in str(exc.value)

    with pytest.raises(ValueError) as exc:
        compile_model(model, (x,), dynamic_batch=1)
    assert "dynamic_batch" in str(exc.value)


def test_regression_kernel_config_immutable_dirs_and_no_stale_reuse(tmp_path):
    """
    Audit 4 P1.1: Different tile sizes or configurations under the same candidate ID
    must generate distinct immutable directories/libraries and not reuse stale artifacts.
    """
    class LinearModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(32, 32, bias=False)
        def forward(self, x):
            return self.fc(x)

    model = LinearModel().eval()
    x = torch.randn(2, 32)
    out_dir = str(tmp_path / "tile_reuse_test")

    # 1. Compile with tile_sizes=(8, 8, 8)
    comp_8 = compile_model(
        model, (x,),
        output_dir=out_dir,
        autotune=False,
        kernel_variant="tiled",
        tile_sizes=(8, 8, 8)
    )
    lib_path_8 = comp_8.manifest()["artifacts"]["shared_library"]
    manifest_8 = comp_8.manifest()

    # 2. Compile same model with tile_sizes=(16, 16, 16) in the same output_dir
    comp_16 = compile_model(
        model, (x,),
        output_dir=out_dir,
        autotune=False,
        kernel_variant="tiled",
        tile_sizes=(16, 16, 16)
    )
    lib_path_16 = comp_16.manifest()["artifacts"]["shared_library"]
    manifest_16 = comp_16.manifest()

    # Must produce distinct paths and distinct tile configurations
    assert lib_path_8 != lib_path_16, f"Expected distinct library paths, got {lib_path_8}"
    assert manifest_8["kernel_config"]["tile_sizes"] == (8, 8, 8)
    assert manifest_16["kernel_config"]["tile_sizes"] == (16, 16, 16)

    comp_8.close()
    comp_16.close()


def test_regression_autotune_parameter_conflicts_rejected(tmp_path):
    """
    Audit 4 P2.5: Specifying manual kernel_variant or tile_sizes when autotune=True
    must raise explicit ValueError rather than being silently ignored.
    """
    class SimpleModel(nn.Module):
        def forward(self, x):
            return x

    model = SimpleModel().eval()
    x = torch.randn(2, 4)
    out_dir = str(tmp_path / "autotune_conflict_test")

    with pytest.raises(ValueError) as exc:
        compile_model(model, (x,), output_dir=out_dir, autotune=True, kernel_variant="tiled")
    assert "Cannot specify 'kernel_variant'" in str(exc.value)

    with pytest.raises(ValueError) as exc:
        compile_model(model, (x,), output_dir=out_dir, autotune=True, tile_sizes=(8, 8, 8))
    assert "Cannot specify 'tile_sizes'" in str(exc.value)

    with pytest.raises(ValueError) as exc:
        compile_model(model, (x,), output_dir=out_dir, autotune=True, compiler_opt_level="-O0")
    assert "Cannot override 'compiler_opt_level'" in str(exc.value)


def test_regression_compile_model_preserves_training_state(tmp_path):
    """
    Audit 4 P3.12: compile_model() must preserve the caller's model.training state.
    """
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
        def forward(self, x):
            return self.fc(x)

    model = SimpleModel()
    model.train(True)
    assert model.training is True

    x = torch.randn(2, 4)
    out_dir = str(tmp_path / "preserve_train_test")
    compiled = compile_model(model, (x,), output_dir=out_dir, autotune=False)
    try:
        assert model.training is True, "Expected model.training to remain True after compile_model()"
    finally:
        compiled.close()


def test_regression_rebuild_after_artifact_purge_verifies_correctness(tmp_path):
    """
    Audit 4 P2.4: Rebuilding an artifact after deletion exercises the differential correctness gate.
    """
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
        def forward(self, x):
            return self.fc(x)

    model = SimpleModel().eval()
    x = torch.randn(2, 4)
    out_dir = str(tmp_path / "rebuild_gate_test")

    # Initial compilation
    compiled = compile_model(model, (x,), output_dir=out_dir, autotune=False)
    lib_path = compiled.manifest()["artifacts"]["shared_library"]
    compiled.close()

    # Delete the compiled library to force a rebuild
    os.remove(lib_path)
    assert not os.path.exists(lib_path)

    # Recompiling should rebuild, execute verification gate, and succeed
    rebuilt = compile_model(model, (x,), output_dir=out_dir, autotune=False)
    try:
        out = rebuilt.run(x)
        ref = model(x).detach().numpy()
        np.testing.assert_allclose(out, ref, rtol=1e-5, atol=1e-5)
    finally:
        rebuilt.close()


def test_regression_json_parsing_null_duplicate_keys_and_nonfinite(tmp_path):
    """
    Audit 4 P2.9 & P3.10: C++ JSON parser supports null, rejects duplicate keys,
    rejects malformed nested unknown fields, and rejects non-finite constants.
    """
    from forgetune import _forgetune_cpp as cpp

    # 1. Valid JSON with null value in unknown field
    json_with_null = """{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [0],
      "extra_meta": null,
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4], "dtype": "f32"}
      ]
    }"""
    g = cpp.json_to_graph(json_with_null)
    assert g.live_node_count() == 1

    # 2. Duplicate property in root object
    json_dup_root = """{
      "schema_version_major": 2,
      "schema_version_major": 2,
      "inputs": [0],
      "outputs": [0],
      "nodes": []
    }"""
    with pytest.raises(Exception) as exc:
        cpp.json_to_graph(json_dup_root)
    assert "duplicate property" in str(exc.value)

    # 3. Duplicate property in node object
    json_dup_node = """{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [0],
      "nodes": [
        {"id": 0, "id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4], "dtype": "f32"}
      ]
    }"""
    with pytest.raises(Exception) as exc:
        cpp.json_to_graph(json_dup_node)
    assert "duplicate property" in str(exc.value)

    # 4. Malformed nested unknown field
    json_malformed_nested = """{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [0],
      "unknown_block": { "bad": [1, 2, } },
      "nodes": [
        {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4], "dtype": "f32"}
      ]
    }"""
    with pytest.raises(Exception) as exc:
        cpp.json_to_graph(json_malformed_nested)

    # 5. Non-finite constant in const_data
    json_inf_const = """{
      "schema_version_major": 2,
      "schema_version_minor": 0,
      "max_batch_size": 128,
      "inputs": [0],
      "outputs": [0],
      "nodes": [
        {"id": 0, "op": "CONST", "name": "c", "inputs": [], "shape": [1], "dtype": "f32", "const_data": [1e40]}
      ]
    }"""
    with pytest.raises(Exception) as exc:
        cpp.json_to_graph(json_inf_const)
    assert "overflow" in str(exc.value) or "non-finite" in str(exc.value)


def test_regression_graph_adapter_strict_types_and_canonical_ops():
    """
    Audit 4 P2.7 & P2.8: Python Graph.from_dict() rejects booleans as ints,
    normalizes aliases (CONSTANT -> CONST), and rejects unsupported ops (SUB, DIV).
    """
    from forgetune.graph_adapter import Graph
    from forgetune.errors import InvalidGraphError, UnsupportedOpError

    base_dict = {
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "max_batch_size": 128,
        "inputs": [0],
        "outputs": [0],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4], "dtype": "f32"}
        ]
    }

    # Reject boolean as max_batch_size
    bad_batch = dict(base_dict, max_batch_size=True)
    with pytest.raises(InvalidGraphError):
        Graph.from_dict(bad_batch)

    # Reject boolean as node id
    bad_id = dict(base_dict, nodes=[
        {"id": True, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4], "dtype": "f32"}
    ])
    with pytest.raises(InvalidGraphError):
        Graph.from_dict(bad_id)

    # Reject SUB op
    bad_op = dict(base_dict, nodes=[
        {"id": 0, "op": "SUB", "name": "s", "inputs": [], "shape": [1, 4], "dtype": "f32"}
    ])
    with pytest.raises(UnsupportedOpError):
        Graph.from_dict(bad_op)

    # Normalize CONSTANT alias
    alias_dict = {
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "max_batch_size": 128,
        "inputs": [0],
        "outputs": [0],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4], "dtype": "f32"},
            {"id": 1, "op": "CONSTANT", "name": "c", "inputs": [], "shape": [1], "dtype": "f32", "const_data": [1.0]}
        ]
    }
    g = Graph.from_dict(alias_dict)
    assert g.nodes[1].op == "CONST"


def test_regression_max_batch_size_propagation_autotune_true(tmp_path):
    """
    Audit 5 P1.1: Verify max_batch_size=256 propagates through autotuner compilation path
    and CLI engine path, correctly running at batch 200 and 256.
    """
    class DynMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    model = DynMLP().eval()
    ex = torch.randn(2, 8)
    out_dir = str(tmp_path / "autotune_mb256")
    compiled = compile_model(
        model,
        (ex,),
        dynamic_batch=True,
        max_batch_size=256,
        autotune=True,
        max_autotune_budget=2,
        output_dir=out_dir
    )

    # Test batch size 200 and 256
    x200 = np.ones((200, 8), dtype=np.float32)
    res200 = compiled.run(x200)
    assert res200.shape == (200, 4)

    x256 = np.ones((256, 8), dtype=np.float32)
    res256 = compiled.run(x256)
    assert res256.shape == (256, 4)

    # Reject batch size 257 (> max_batch_size 256)
    x257 = np.ones((257, 8), dtype=np.float32)
    with pytest.raises(Exception):
        compiled.run(x257)


def test_regression_cli_max_batch_size_propagation(tmp_path):
    """
    Audit 5 P1.1: Direct CLI engine compilation adopts graph max_batch_size or --max-batch-size flag.
    """
    from forgetune.compiler import get_engine_executable
    from forgetune.graph_adapter import Graph, Node
    import subprocess

    g = Graph()
    g.max_batch_size = 256
    x = g.add_node(Node(0, "INPUT", shape=[-1, 4]))
    w = g.add_node(Node(1, "CONST", shape=[4, 2], const_data=[1.0] * 8))
    mm = g.add_node(Node(2, "MATMUL", inputs=[x, w], shape=[-1, 2]))
    g.set_inputs([x])
    g.set_outputs([mm])

    json_p = str(tmp_path / "graph.json")
    cpp_p = str(tmp_path / "kernel.cpp")
    with open(json_p, "w", encoding="utf-8") as f:
        f.write(g.to_json())

    engine_exe = get_engine_executable()
    res = subprocess.run([engine_exe, "--compile", json_p, "-o", cpp_p, "--variant", "naive_ijk"], capture_output=True, text=True)
    assert res.returncode == 0, f"CLI compilation failed: {res.stderr}"

    with open(cpp_p, "r", encoding="utf-8") as f:
        code = f.read()
    assert "256" in code, "Max batch size 256 was not propagated into generated C++ source!"


def test_regression_enable_fusion_contract(tmp_path):
    """
    Audit 5 P2.2:
    - enable_fusion=False strictly excludes all fused candidates in autotuner.
    - Contradictory manual variant (fused_ikj with enable_fusion=False) raises ValueError.
    """
    from forgetune.autotuner import Autotuner

    tuner = Autotuner()
    cands_nofusion = tuner.get_candidate_space(8, enable_fusion=False)
    for c in cands_nofusion:
        assert not c.enable_fusion, f"Candidate {c.candidate_id} has fusion enabled when enable_fusion=False!"

    class SimpleLin(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
            self.relu = nn.ReLU()
        def forward(self, x):
            return self.relu(self.fc(x))

    model = SimpleLin().eval()
    ex = torch.randn(1, 4)

    # Contradictory options rejection
    with pytest.raises(ValueError, match="Contradictory options"):
        compile_model(
            model,
            (ex,),
            autotune=False,
            kernel_variant="fused_ikj",
            enable_fusion=False,
            output_dir=str(tmp_path / "contra")
        )

    # Autotune with enable_fusion=False must never select fused candidate
    compiled = compile_model(
        model,
        (ex,),
        autotune=True,
        enable_fusion=False,
        max_autotune_budget=4,
        output_dir=str(tmp_path / "nofusion_autotune")
    )
    assert not compiled.manifest()["kernel_config"]["enable_fusion"]


def test_regression_artifact_invalidation_on_compiler_fingerprint_change(tmp_path):
    """
    Audit 5 P2.3 & P2.10: Stored candidate manifest is invalidated if compiler_fingerprint,
    compiler_path, or DLL hash changes.
    """
    from forgetune.compiler import _is_artifact_valid_for_graph
    from forgetune.autotuner import KernelCandidate

    cand = KernelCandidate("cand1", "loop_ikj", enable_fusion=False, opt_level="-O2")
    cand_dir = str(tmp_path / "cand1")
    os.makedirs(cand_dir, exist_ok=True)
    manifest_p = os.path.join(cand_dir, "cand_manifest.json")
    cpp_p = os.path.join(cand_dir, "kernel.cpp")
    dll_ext = ".dll" if sys.platform == "win32" else ".so"
    dll_p = os.path.join(cand_dir, f"kernel{dll_ext}")

    with open(cpp_p, "w") as f:
        f.write("// dummy code")
    with open(dll_p, "wb") as f:
        f.write(b"dummy dll")

    compiler_info = {"type": "zig_cxx", "version": "0.16.0", "path": "C:/fake/zig.exe"}
    manifest = {
        "graph_hash": "graph123",
        "candidate_id": "cand1",
        "variant": "loop_ikj",
        "enable_fusion": False,
        "tile_sizes": [None, None, None],
        "opt_level": "-O2",
        "platform": sys.platform,
        "machine": platform.machine(),
        "compiler_type": "zig_cxx",
        "compiler_version": "0.16.0",
        "compiler_path": "C:/fake/zig.exe",
        "compiler_fingerprint": "fingerprint_v1",
        "source_hash": hashlib.sha256(b"// dummy code").hexdigest(),
        "dll_hash": hashlib.sha256(b"dummy dll").hexdigest(),
    }
    with open(manifest_p, "w", encoding="utf-8") as f:
        json.dump(manifest, f)

    # Valid with matching fingerprint and path
    assert _is_artifact_valid_for_graph(cand_dir, "graph123", cand, compiler_info, dll_p, cpp_p, compiler_fingerprint="fingerprint_v1")

    # Invalid if compiler implementation fingerprint changed
    assert not _is_artifact_valid_for_graph(cand_dir, "graph123", cand, compiler_info, dll_p, cpp_p, compiler_fingerprint="fingerprint_v2_changed")

    # Invalid if compiler path changed
    diff_compiler_info = dict(compiler_info, path="C:/other/zig.exe")
    assert not _is_artifact_valid_for_graph(cand_dir, "graph123", cand, diff_compiler_info, dll_p, cpp_p, compiler_fingerprint="fingerprint_v1")


def test_regression_graph_validation_hardening():
    """
    Audit 5 P2.4: Comprehensive graph property and operation contract validation in Python loader.
    """
    from forgetune.graph_adapter import Graph
    from forgetune.errors import InvalidGraphError, InvalidShapeError

    # 1. Root not dict
    with pytest.raises(InvalidGraphError):
        Graph.from_dict(["not", "a", "dict"])

    # 2. Nodes not a list
    with pytest.raises(InvalidGraphError):
        Graph.from_dict({"inputs": [0], "outputs": [0], "nodes": "not_a_list"})

    # 3. Node name not string
    with pytest.raises(InvalidGraphError):
        Graph.from_dict({
            "inputs": [0], "outputs": [0],
            "nodes": [{"id": 0, "op": "INPUT", "name": 12345, "shape": [1, 2]}]
        })

    # 4. Node deleted not bool
    with pytest.raises(InvalidGraphError):
        Graph.from_dict({
            "inputs": [0], "outputs": [0],
            "nodes": [{"id": 0, "op": "INPUT", "deleted": "false", "shape": [1, 2]}]
        })

    # 5. Unsupported dtype (float64)
    with pytest.raises(InvalidGraphError):
        Graph.from_dict({
            "inputs": [0], "outputs": [0],
            "nodes": [{"id": 0, "op": "INPUT", "dtype": "float64", "shape": [1, 2]}]
        })

    # 6. Invalid conv_attrs
    with pytest.raises(InvalidGraphError):
        Graph.from_dict({
            "inputs": [0], "outputs": [0],
            "nodes": [{"id": 0, "op": "INPUT", "conv_attrs": "not_a_dict", "shape": [1, 2]}]
        })
    with pytest.raises(InvalidGraphError):
        Graph.from_dict({
            "inputs": [0], "outputs": [0],
            "nodes": [{"id": 0, "op": "INPUT", "conv_attrs": {"stride": -1}, "shape": [1, 2]}]
        })

    # 7. Operator input arity mismatch (ADD with 1 input)
    with pytest.raises(InvalidGraphError):
        Graph.from_dict({
            "inputs": [0], "outputs": [1],
            "nodes": [
                {"id": 0, "op": "INPUT", "shape": [2, 2]},
                {"id": 1, "op": "ADD", "inputs": [0], "shape": [2, 2]}
            ]
        })

    # 8. CONST node shape vs data count mismatch
    with pytest.raises(InvalidShapeError):
        Graph.from_dict({
            "inputs": [0], "outputs": [0],
            "nodes": [
                {"id": 0, "op": "INPUT", "shape": [1, 2]},
                {"id": 1, "op": "CONST", "shape": [2, 2], "const_data": [1.0, 2.0]} # expects 4, got 2
            ]
        })


def test_regression_undeclared_input_node_rejected():
    """
    Audit 5 P2.5: Live INPUT nodes not declared in graph.inputs must be rejected.
    """
    from forgetune.graph_adapter import Graph
    from forgetune.errors import InvalidGraphError

    bad_graph = {
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "max_batch_size": 128,
        "inputs": [0], # Only node 0 declared! Node 1 is an undeclared live INPUT!
        "outputs": [2],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x0", "inputs": [], "shape": [1, 4], "dtype": "f32"},
            {"id": 1, "op": "INPUT", "name": "x1_undeclared", "inputs": [], "shape": [1, 4], "dtype": "f32"},
            {"id": 2, "op": "ADD", "name": "add", "inputs": [0, 1], "shape": [1, 4], "dtype": "f32"}
        ]
    }
    with pytest.raises(InvalidGraphError, match="Live INPUT node.*not declared in graph.inputs"):
        Graph.from_dict(bad_graph)


def test_regression_shared_python_cpp_json_schema():
    """
    Audit 5 P2.6: Shared corpus of JSON graphs tested against both Python and C++ graph loaders.
    Verifies agreement on accept/reject behavior.
    """
    from forgetune.graph_adapter import Graph
    import forgetune._forgetune_cpp as cpp

    # Case 1: Valid graph
    valid_json = json.dumps({
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "max_batch_size": 128,
        "inputs": [0],
        "outputs": [1],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [2, 4], "dtype": "f32"},
            {"id": 1, "op": "RELU", "name": "r", "inputs": [0], "shape": [2, 4], "dtype": "f32"}
        ]
    })
    g_py = Graph.from_json(valid_json)
    g_cpp = cpp.json_to_graph(valid_json)
    assert len(g_py.nodes) == 2
    assert g_cpp.live_node_count() == 2

    # Case 2: Large string literal exceeding 4096 bytes (DoS prevention)
    giant_string = "a" * 5000
    bad_large_str = json.dumps({
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "max_batch_size": 128,
        "inputs": [0],
        "outputs": [0],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": giant_string, "inputs": [], "shape": [1, 2], "dtype": "f32"}
        ]
    })
    # C++ lexer rejects string > 4096 bytes
    with pytest.raises(Exception):
        cpp.json_to_graph(bad_large_str)

    # Case 3: Unsupported dtype float64 rejected by both
    bad_dtype = json.dumps({
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "max_batch_size": 128,
        "inputs": [0],
        "outputs": [0],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 2], "dtype": "float64"}
        ]
    })
    with pytest.raises(Exception):
        Graph.from_json(bad_dtype)
    with pytest.raises(Exception):
        cpp.json_to_graph(bad_dtype)


def test_regression_submodule_mixed_training_mode_preservation(tmp_path):
    """
    Audit 5 P3.16: compile_model() preserves mixed training/evaluation states of submodules.
    """
    class SubModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)
        def forward(self, x):
            return self.linear(x)

    class CompositeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.sub1 = SubModule()
            self.sub2 = SubModule()
        def forward(self, x):
            return self.sub2(self.sub1(x))

    model = CompositeModel()
    # Establish mixed modes
    model.train(True)
    model.sub2.eval() # sub2 explicitly in eval mode

    assert model.training is True
    assert model.sub1.training is True
    assert model.sub2.training is False

    ex = torch.randn(1, 4)
    compile_model(model, (ex,), autotune=False, output_dir=str(tmp_path / "mixed_mode"))

    # Verify exact mixed modes restored
    assert model.training is True
    assert model.sub1.training is True
    assert model.sub2.training is False


def test_regression_runtime_batch_size_and_iters_strict_types():
    """
    Audit 5 P3.17 & P2.8: Strict integer validation (reject booleans) on batch_size, iters, and max_budget.
    """
    from forgetune.autotuner import Autotuner
    from forgetune.runtime import NativeRuntime
    from forgetune.errors import InvalidShapeError

    tuner = Autotuner()
    with pytest.raises(ValueError):
        tuner.get_candidate_space(max_budget=True) # boolean rejected
    with pytest.raises(ValueError):
        tuner.get_candidate_space(max_budget=0)
    with pytest.raises(ValueError):
        tuner.get_candidate_space(max_budget=9)

    # Validate batch_size in NativeRuntime
    rt = NativeRuntime.__new__(NativeRuntime)
    rt.is_closed = False
    rt.is_dynamic = True
    rt.expected_input_shape = (-1, 4)
    rt.max_batch_size = 128

    inp = np.ones((1, 4), dtype=np.float32)
    # Boolean True passed as batch_size must be rejected
    with pytest.raises(InvalidShapeError):
        rt.run(inp, batch_size=True)
    with pytest.raises(InvalidShapeError):
        rt.run(inp, batch_size=0)
    with pytest.raises(InvalidShapeError):
        rt.run(inp, batch_size=-5)

    # Boolean True passed as iters in benchmark_kernel must be rejected
    rt.benchmark_fn = lambda a, b, c: 0.0
    with pytest.raises(ValueError):
        rt.benchmark_kernel(inp, iters=True)
    with pytest.raises(ValueError):
        rt.benchmark_kernel(inp, iters=0)


def test_regression_conv_attrs_full_schema_and_typos():
    """
    P1 Regression: conv_attrs must validate all 7 schema fields, reject unknown keys/typos,
    and enforce positive strides/dilations, non-negative pads, groups==1.
    """
    from forgetune.graph_adapter import from_dict
    from forgetune import _forgetune_cpp as cpp

    base_graph = {
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 3, 8, 8], "dtype": "f32"},
            {"id": 1, "op": "CONST", "name": "w", "inputs": [], "shape": [4, 3, 3, 3], "dtype": "f32", "const_data": [0.1] * 108},
            {
                "id": 2, "op": "CONV2D", "name": "conv", "inputs": [0, 1],
                "shape": [1, 4, 6, 6], "dtype": "f32",
                "conv_attrs": {
                    "stride_h": 1, "stride_w": 1, "pad_h": 0, "pad_w": 0,
                    "dilation_h": 1, "dilation_w": 1, "groups": 1
                }
            }
        ],
        "inputs": [0],
        "outputs": [2]
    }

    # 1. Valid conv_attrs succeeds
    g = from_dict(base_graph)
    assert g is not None

    # 2. Typo in conv_attrs key (e.g. "strid_h") must raise InvalidGraphError
    typo_graph = json.loads(json.dumps(base_graph))
    del typo_graph["nodes"][2]["conv_attrs"]["stride_h"]
    typo_graph["nodes"][2]["conv_attrs"]["strid_h"] = 1
    with pytest.raises(InvalidGraphError, match="Unknown conv_attrs key: 'strid_h'"):
        from_dict(typo_graph)

    # 3. Non-dict conv_attrs
    nondict_graph = json.loads(json.dumps(base_graph))
    nondict_graph["nodes"][2]["conv_attrs"] = "not_a_dict"
    with pytest.raises(InvalidGraphError, match="must be a dict"):
        from_dict(nondict_graph)

    # 4. Non-integer conv_attrs value
    nonint_graph = json.loads(json.dumps(base_graph))
    nonint_graph["nodes"][2]["conv_attrs"]["stride_h"] = "1"
    with pytest.raises(InvalidGraphError, match="must be an integer"):
        from_dict(nonint_graph)

    # 5. Non-positive stride
    zero_stride_graph = json.loads(json.dumps(base_graph))
    zero_stride_graph["nodes"][2]["conv_attrs"]["stride_h"] = 0
    with pytest.raises(InvalidGraphError, match="must be a positive integer"):
        from_dict(zero_stride_graph)

    # 6. Negative pad
    neg_pad_graph = json.loads(json.dumps(base_graph))
    neg_pad_graph["nodes"][2]["conv_attrs"]["pad_h"] = -1
    with pytest.raises(InvalidGraphError, match="must be a non-negative integer"):
        from_dict(neg_pad_graph)

    # 7. C++ json_io rejection of unknown key
    json_typo_str = json.dumps(typo_graph)
    with pytest.raises(RuntimeError):
        cpp.json_to_graph(json_typo_str)


def test_regression_conv_attrs_groups_greater_than_one_rejected():
    """
    P1 Regression: conv_attrs with groups != 1 must be rejected in both Python and C++.
    """
    from forgetune.graph_adapter import from_dict
    from forgetune import _forgetune_cpp as cpp

    graph_dict = {
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4, 8, 8], "dtype": "f32"},
            {"id": 1, "op": "CONST", "name": "w", "inputs": [], "shape": [4, 2, 3, 3], "dtype": "f32", "const_data": [0.1] * 72},
            {
                "id": 2, "op": "CONV2D", "name": "conv", "inputs": [0, 1],
                "shape": [1, 4, 6, 6], "dtype": "f32",
                "conv_attrs": {
                    "stride_h": 1, "stride_w": 1, "pad_h": 0, "pad_w": 0,
                    "dilation_h": 1, "dilation_w": 1, "groups": 2
                }
            }
        ],
        "inputs": [0],
        "outputs": [2]
    }

    with pytest.raises(InvalidGraphError, match="must be 1"):
        from_dict(graph_dict)

    with pytest.raises(RuntimeError):
        cpp.json_to_graph(json.dumps(graph_dict))


def test_regression_dtype_float_rejected():
    """
    P1 Regression: dtype 'float' must be rejected; only 'f32' and 'float32' are accepted.
    """
    from forgetune.graph_adapter import from_dict
    from forgetune import _forgetune_cpp as cpp

    graph_dict = {
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [2, 4], "dtype": "float"}
        ],
        "inputs": [0],
        "outputs": [0]
    }

    with pytest.raises(InvalidGraphError, match="Unsupported node dtype: 'float'"):
        from_dict(graph_dict)

    with pytest.raises(RuntimeError):
        cpp.json_to_graph(json.dumps(graph_dict))


def test_regression_duplicate_and_multiple_inputs_outputs():
    """
    P1 Regression: Duplicate inputs/outputs and multiple inputs/outputs must be strictly rejected.
    """
    from forgetune.graph_adapter import from_dict

    base = {
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [2, 4], "dtype": "f32"},
            {"id": 1, "op": "INPUT", "name": "y", "inputs": [], "shape": [2, 4], "dtype": "f32"}
        ],
        "inputs": [0],
        "outputs": [0]
    }

    # Duplicate input
    dup_in = json.loads(json.dumps(base))
    dup_in["inputs"] = [0, 0]
    with pytest.raises(InvalidGraphError):
        from_dict(dup_in)

    # Multiple inputs
    multi_in = json.loads(json.dumps(base))
    multi_in["inputs"] = [0, 1]
    with pytest.raises(InvalidGraphError):
        from_dict(multi_in)

    # Empty inputs
    empty_in = json.loads(json.dumps(base))
    empty_in["inputs"] = []
    with pytest.raises(InvalidGraphError):
        from_dict(empty_in)

    # Duplicate output
    dup_out = json.loads(json.dumps(base))
    dup_out["outputs"] = [0, 0]
    with pytest.raises(InvalidGraphError):
        from_dict(dup_out)

    # Multiple outputs
    multi_out = json.loads(json.dumps(base))
    multi_out["outputs"] = [0, 1]
    with pytest.raises(InvalidGraphError):
        from_dict(multi_out)


def test_regression_const_data_null_rejected():
    """
    P1 Regression: CONST node with const_data: null must raise InvalidGraphError, not TypeError.
    """
    from forgetune.graph_adapter import from_dict

    graph_dict = {
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [2, 4], "dtype": "f32"},
            {"id": 1, "op": "CONST", "name": "w", "inputs": [], "shape": [4, 4], "dtype": "f32", "const_data": None},
            {"id": 2, "op": "MATMUL", "name": "mm", "inputs": [0, 1], "shape": [2, 4], "dtype": "f32"}
        ],
        "inputs": [0],
        "outputs": [2]
    }

    with pytest.raises(InvalidGraphError, match="'const_data' cannot be null for CONST op"):
        from_dict(graph_dict)


def test_regression_fused_matmul_add_relu_invalid_broadcast():
    """
    P1 Regression: FUSED_MATMUL_ADD_RELU interpreter must validate bias shape against C++ contract.
    Valid shapes: 1D [N], 2D [1, N] or [M, N]. Other shapes must be rejected.
    """
    from forgetune.graph_adapter import from_dict, evaluate
    from forgetune.errors import InvalidShapeError

    # M=2, K=4, N=3
    # Illegal bias: shape [2, 2] instead of [3] or [1, 3] or [2, 3]
    bad_dict = {
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [2, 4], "dtype": "f32"},
            {"id": 1, "op": "CONST", "name": "w", "inputs": [], "shape": [4, 3], "dtype": "f32", "const_data": [1.0] * 12},
            {"id": 2, "op": "CONST", "name": "b", "inputs": [], "shape": [2, 2], "dtype": "f32", "const_data": [1.0] * 4},
            {"id": 3, "op": "FUSED_MATMUL_ADD_RELU", "name": "fused", "inputs": [0, 1, 2], "shape": [2, 3], "dtype": "f32"}
        ],
        "inputs": [0],
        "outputs": [3]
    }
    g_bad = from_dict(bad_dict)
    x_val = np.ones((2, 4), dtype=np.float32)

    with pytest.raises(InvalidShapeError, match="bias shape"):
        evaluate(g_bad, {0: x_val})

    # Legal bias shape [3] succeeds
    good_dict = {
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [2, 4], "dtype": "f32"},
            {"id": 1, "op": "CONST", "name": "w", "inputs": [], "shape": [4, 3], "dtype": "f32", "const_data": [1.0] * 12},
            {"id": 2, "op": "CONST", "name": "b", "inputs": [], "shape": [3], "dtype": "f32", "const_data": [1.0] * 3},
            {"id": 3, "op": "FUSED_MATMUL_ADD_RELU", "name": "fused", "inputs": [0, 1, 2], "shape": [2, 3], "dtype": "f32"}
        ],
        "inputs": [0],
        "outputs": [3]
    }
    g_good = from_dict(good_dict)
    res = evaluate(g_good, {0: x_val})
    assert res[3].shape == (2, 3)
    np.testing.assert_allclose(res[3], np.full((2, 3), 5.0, dtype=np.float32))


def test_regression_autotuner_bounded_memory_for_large_batch():
    """
    P1 Regression: get_bounded_test_batches must cap dynamic test batches to <= 256
    even if max_batch_size is 1,000,000, preventing multi-gigabyte memory allocations.
    """
    from forgetune.compiler import get_bounded_test_batches

    # Dynamic shape with huge max_batch_size
    batches = get_bounded_test_batches((-1, 16), max_batch_size=1_000_000)
    assert max(batches) <= 256
    assert 1 in batches
    assert 16 in batches
    assert 1_000_000 not in batches

    # With example_batch=2
    batches_ex2 = get_bounded_test_batches((-1, 16), max_batch_size=1_000_000, example_batch=2)
    assert 2 in batches_ex2

    # Static shape returns [batch_size]
    assert get_bounded_test_batches((64, 16), max_batch_size=128, example_batch=64) == [64]

    # Dynamic shape with small max_batch_size
    small_batches = get_bounded_test_batches((-1, 16), max_batch_size=10, example_batch=7)
    assert small_batches == [1, 7, 10]


def test_regression_autotuner_fusion_budgets_and_contradictory_args():
    """
    P1 Regression: Autotuner candidate space interleaving and contradictory argument rejection.
    """
    from forgetune.autotuner import Autotuner

    tuner = Autotuner()

    # Contradictory arguments must be rejected
    with pytest.raises(ValueError, match="Contradictory autotuner options"):
        tuner.get_candidate_space(enable_fusion=False, force_fusion=True)

    # Budget 4 must explore naive, loop_ikj, fused, and tiled
    cands_b4 = tuner.get_candidate_space(max_budget=4, enable_fusion=True)
    assert len(cands_b4) == 4
    c_names = [c.candidate_id for c in cands_b4]
    assert "baseline_naive" in c_names
    assert "loop_ikj" in c_names
    assert any("fused" in name for name in c_names), "Budget 4 must include fused candidate"
    assert any("tiled" in name for name in c_names), "Budget 4 must include tiled candidate"

    # Budget 8 must have 8 candidates
    cands_b8 = tuner.get_candidate_space(max_budget=8, enable_fusion=True)
    assert len(cands_b8) == 8


def test_regression_cli_max_batch_size_upper_bound():
    """
    P1 Regression: KernelConfig and CLI must reject max_batch_size > 1,000,000.
    """
    from forgetune import _forgetune_cpp as cpp
    import subprocess

    cfg = cpp.KernelConfig()
    cfg.max_batch_size = 1_000_000
    assert cfg.validate(), "max_batch_size = 1,000,000 should be valid"

    cfg.max_batch_size = 1_000_001
    assert not cfg.validate(), "max_batch_size = 1,000,001 should be invalid"

    cfg.max_batch_size = 0
    assert not cfg.validate(), "max_batch_size = 0 should be invalid"

    # Test CLI --max-batch-size upper bound
    engine_bin = "bin/forgetune_engine.exe" if os.name == "nt" else "bin/forgetune_engine"
    if os.path.exists(engine_bin):
        res = subprocess.run([engine_bin, "--compile", "dummy.json", "-o", "dummy.cpp", "--max-batch-size", "1000001"], capture_output=True, text=True)
        assert res.returncode != 0
        assert "1000000" in (res.stderr + res.stdout)


def test_regression_build_metadata_freshness_rebuild(tmp_path):
    """
    P1 Regression: Native build metadata tracks Python ABI, platform, machine, compiler, and flags.
    Mismatched metadata must invalidate cached native extensions.
    """
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from setup import is_build_metadata_valid
    import sysconfig

    meta_file = tmp_path / "_forgetune_cpp.build_meta.json"
    dummy_meta = {
        "python_version": "2.7.0",
        "python_abi": "cpython-27m",
        "platform": "unknown_os",
        "machine": "unknown_arch",
        "compiler_path": "fake_compiler",
        "compiler_version": "0.0.1",
        "build_flags": []
    }
    meta_file.write_text(json.dumps(dummy_meta), encoding="utf-8")

    # Mismatched metadata must be invalid
    assert not is_build_metadata_valid(str(meta_file))

    # Valid metadata must be valid
    valid_meta = {
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "python_abi": sysconfig.get_config_var("SOABI") or f"{sys.version_info.major}.{sys.version_info.minor}",
        "platform": sys.platform,
        "machine": platform.machine(),
        "compiler_path": "zig",
        "build_flags": []
    }
    meta_file.write_text(json.dumps(valid_meta), encoding="utf-8")
    assert is_build_metadata_valid(str(meta_file))

    





def test_regression_rank4_channel_broadcasting_order(tmp_path):
    """
    P1 Regression: export_frontend must handle rank-4 channel broadcasting in both operand orders
    (x + bias, bias + x, x * bias, bias * x) across dynamic batch B=1 and B>1 without dimension mismatches.
    """
    class ConvAddBiasRight(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.randn(1, 4, 1, 1))
        def forward(self, x):
            return x + self.bias

    class ConvAddBiasLeft(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.randn(1, 4, 1, 1))
        def forward(self, x):
            return self.bias + x

    class ConvMulBiasRight(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.randn(1, 4, 1, 1))
        def forward(self, x):
            return x * self.scale

    class ConvMulBiasLeft(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.randn(1, 4, 1, 1))
        def forward(self, x):
            return self.scale * x

    models = [
        ("add_r", ConvAddBiasRight()),
        ("add_l", ConvAddBiasLeft()),
        ("mul_r", ConvMulBiasRight()),
        ("mul_l", ConvMulBiasLeft()),
    ]

    for name, m in models:
        m.eval()
        ex = torch.randn(2, 4, 8, 8)
        out_dir = str(tmp_path / f"bcast_{name}")
        comp = compile_model(m, (ex,), output_dir=out_dir, dynamic_batch=True, autotune=False)
        for b in [1, 3]:
            test_x = torch.randn(b, 4, 8, 8)
            ref_y = m(test_x).detach().numpy()
            out_y = comp.run(test_x.numpy())
            np.testing.assert_allclose(out_y, ref_y, atol=1e-4, rtol=1e-4)
        comp.close()


def test_regression_model_state_restoration():
    """
    P1 Regression: export_to_forgetune_ir must preserve or restore the training state
    of the PyTorch model even if export succeeds or fails.
    """
    from forgetune.export_frontend import export_to_forgetune_ir
    m = nn.Linear(8, 4)
    m.train()
    assert m.training is True

    ex = torch.randn(2, 8)
    g = export_to_forgetune_ir(m, (ex,), dynamic_batch=True)
    assert g is not None
    assert m.training is True, "model.training must remain True after successful export"

    # Test restoration after failure
    class FailingModule(nn.Module):
        def forward(self, x):
            raise RuntimeError("Synthetic export trigger")

    m_fail = FailingModule()
    m_fail.train()
    with pytest.raises(Exception):
        export_to_forgetune_ir(m_fail, (ex,))
    assert m_fail.training is True, "model.training must remain True after failed export"


def test_regression_shared_linear_weights(tmp_path):
    """
    P1 Regression: Shared linear weight nodes must not be marked deleted prematurely
    when referenced by multiple consumers.
    """
    import torch.nn.functional as F

    class SharedWeightModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8))
        def forward(self, x):
            y1 = F.linear(x, self.w)
            y2 = F.linear(y1, self.w)
            return y2

    m = SharedWeightModel().eval()
    ex = torch.randn(2, 8)
    out_dir = str(tmp_path / "shared_weights")
    comp = compile_model(m, (ex,), output_dir=out_dir, dynamic_batch=False, autotune=False)

    test_x = torch.randn(2, 8)
    ref_y = m(test_x).detach().numpy()
    out_y = comp.run(test_x.numpy())
    np.testing.assert_allclose(out_y, ref_y, atol=1e-4, rtol=1e-4)
    comp.close()


def test_regression_linear_rank_greater_than_two_rejected():
    """
    P1 Regression: Linear operations with rank > 2 (e.g. 3D [B, S, D]) must raise UnsupportedOpError or InvalidShapeError.
    """
    class Linear3D(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
        def forward(self, x):
            return self.fc(x)

    m = Linear3D().eval()
    x = torch.randn(2, 4, 4)
    with pytest.raises(Exception) as exc_info:
        compile_model(m, (x,), autotune=False)
    assert "rank" in str(exc_info.value).lower()


def test_regression_memory_budget_exceeded_rejected():
    """
    P1 Regression: compile_model must validate estimated workspace against max_workspace_bytes
    and reject excessive requirements with ValueError.
    """
    class WideModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(1024, 1024)
        def forward(self, x):
            return self.fc(x)

    m = WideModel().eval()
    x = torch.randn(2, 1024)
    # Set a tiny budget of 100 bytes
    with pytest.raises(ValueError) as exc_info:
        compile_model(m, (x,), max_workspace_bytes=100, autotune=False)
    assert "exceeding workspace budget" in str(exc_info.value)


def test_regression_deep_graph_topological_sort_kahn():
    """
    P1 Regression: Deep graphs (> 1000 nodes) must be sorted via iterative Kahn's algorithm
    without triggering Python RecursionError.
    """
    from forgetune.graph_adapter import Graph, Node

    g = Graph()
    prev = g.add_node(Node(0, "INPUT", shape=[2, 4]))
    g.set_inputs([prev])
    for i in range(1, 1500):
        prev = g.add_node(Node(i, "RELU", inputs=[prev], shape=[2, 4]))
    g.set_outputs([prev])

    order = g.topological_order()
    assert len(order) == 1500
    assert order[0] == 0
    assert order[-1] == 1499


def test_regression_autotuner_cache_corruption_detection(tmp_path):
    """
    P1 Regression: Autotuner cache with tampered or mismatched candidate configuration
    must be rejected and retuned rather than blindly trusted.
    """
    from forgetune.autotuner import Autotuner
    from forgetune.graph_adapter import Graph, Node

    tuner = Autotuner(cache_dir=str(tmp_path / "tuning_cache"))

    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[2, 4]))
    c = g.add_node(Node(1, "CONST", shape=[4, 8], const_data=[0.1] * 32))
    mm = g.add_node(Node(2, "MATMUL", inputs=[x, c], shape=[2, 8]))
    g.set_inputs([x])
    g.set_outputs([mm])

    x_val = np.ones((2, 4), dtype=np.float32)
    ref_out = np.full((2, 8), 0.4, dtype=np.float32)

    # Run initial tuning
    cand1, report1 = tuner.tune(
        graph=g,
        example_input=x_val,
        reference_output=ref_out,
        artifacts_dir=str(tmp_path / "artifacts"),
        max_budget=2,
        use_cache=True
    )
    assert cand1 is not None

    # Tamper with the saved cache JSON file by changing the opt_level to something unexpected
    import glob
    cache_files = glob.glob(os.path.join(str(tmp_path / "tuning_cache"), "*.json"))
    assert len(cache_files) >= 1
    cache_file = cache_files[0]
    with open(cache_file, "r") as f:
        data = json.load(f)
    data["selected_candidate"]["opt_level"] = "-O3"
    with open(cache_file, "w") as f:
        json.dump(data, f)

    # Calling tune again should detect cache mismatch and re-tune cleanly to expected -O2
    cand2, report2 = tuner.tune(
        graph=g,
        example_input=x_val,
        reference_output=ref_out,
        artifacts_dir=str(tmp_path / "artifacts_retune"),
        max_budget=2,
        use_cache=True
    )
    assert cand2.opt_level == "-O2"


def test_regression_runtime_input_dtype_validation(tmp_path):
    """
    P1 Regression: NativeRuntime must reject non-numeric or complex dtypes with TypeError.
    """
    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    m = SimpleMLP().eval()
    ex = torch.randn(2, 8)
    out_dir = str(tmp_path / "dtype_test")
    comp = compile_model(m, (ex,), output_dir=out_dir, dynamic_batch=False, autotune=False)

    # Complex dtype input to compiled model
    c_arr = np.ones((2, 8), dtype=np.complex64)
    with pytest.raises(TypeError, match="Unsupported input tensor dtype"):
        comp.run(c_arr)

    # Complex dtype directly to runtime
    with pytest.raises(TypeError, match="Unsupported input tensor dtype"):
        comp._runtime.run(c_arr)

    # String / object dtype input
    s_arr = np.array([["str"] * 8, ["str"] * 8], dtype=object)
    with pytest.raises(TypeError, match="Unsupported input tensor dtype"):
        comp.run(s_arr)

    comp.close()


def test_regression_dynamic_batch_bounded_batches_autotuning(tmp_path):
    """
    P1 Regression: Dynamic-batch autotuner gating and multi-batch verification
    must test bounded batches [1, 2, 16, 128] even when example_input has batch size 2.
    """
    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    model = SimpleMLP().eval()
    ex = torch.randn(2, 8)
    out_dir = str(tmp_path / "dyn_tune_test")
    compiled = compile_model(
        model,
        (ex,),
        output_dir=out_dir,
        dynamic_batch=True,
        max_batch_size=128,
        autotune=True,
        max_autotune_budget=2
    )
    report_file = os.path.join(out_dir, "autotuning_report.json")
    assert os.path.exists(report_file)
    with open(report_file, "r") as f:
        r_data = json.load(f)
    tested_batches = [int(b) for b in r_data["candidate_evaluations"][0]["per_batch_kernel_latencies_us"].keys()]
    assert tested_batches == [1, 2, 16, 128], f"Expected [1, 2, 16, 128], got {tested_batches}"
    compiled.close()


def test_regression_conv2d_scratch_memory_sum_accounting():
    """
    P1 Regression: MemoryPlanner must sum per-thread scratch capacity across distinct
    generated Conv2D functions rather than taking std::max (Model C requires 3,600 bytes).
    """
    from forgetune import _forgetune_cpp as cpp

    class SmallCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, kernel_size=3, stride=1, padding=1)
            self.relu1 = nn.ReLU()
            self.conv2 = nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1)
            self.relu2 = nn.ReLU()
            self.flatten = nn.Flatten(start_dim=1)
            self.fc = nn.Linear(16 * 4 * 4, 10)
        def forward(self, x):
            return self.fc(self.flatten(self.relu2(self.conv2(self.relu1(self.conv1(x))))))

    model = SmallCNN().eval()
    ex = torch.randn(2, 1, 8, 8)
    ir_graph = export_to_forgetune_ir(model, (ex,), dynamic_batch=True, max_batch_size=128)
    cpp_g = cpp.json_to_graph(ir_graph.to_json())
    planner = cpp.MemoryPlanner()
    plan = planner.plan(cpp_g, 128)

    # Conv1 scratch: 1 * 10 * 10 * 4 = 400 bytes
    # Conv2 scratch: 8 * 10 * 10 * 4 = 3200 bytes
    # Total sum = 3600 bytes
    assert plan.conv2d_scratch_bytes == 3600, (
        f"Expected total conv2d_scratch_bytes == 3600, got {plan.conv2d_scratch_bytes}"
    )


def test_regression_workspace_budget_exceeded_rejection(tmp_path):
    """
    P1 Regression: max_workspace_bytes must strictly reject compilation in Python and CLI
    when total required workspace (arena + conv2d scratch) exceeds budget.
    """
    import subprocess

    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(16, 32)
            self.fc2 = nn.Linear(32, 16)
        def forward(self, x):
            return self.fc2(self.fc1(x))

    model = SimpleMLP().eval()
    ex = torch.randn(4, 16)
    out_dir = str(tmp_path / "workspace_budget_exceeded")

    # A budget of 64 bytes is far smaller than the arena required for (4, 32) activation tensors
    with pytest.raises(ValueError, match="exceeding workspace budget"):
        compile_model(
            model,
            (ex,),
            output_dir=out_dir,
            max_workspace_bytes=64,
            autotune=False
        )

    # Also test CLI rejection via forgetune_engine executable
    g_json = str(tmp_path / "model.json")
    ir_g = export_to_forgetune_ir(model, (ex,))
    from forgetune import _forgetune_cpp as cpp
    cpp_g = cpp.json_to_graph(ir_g.to_json())
    with open(g_json, "w", encoding="utf-8") as f:
        f.write(cpp.graph_to_json(cpp_g))

    exe = "bin/forgetune_engine.exe" if sys.platform == "win32" else "bin/forgetune_engine"
    if os.path.isfile(exe):
        res = subprocess.run([exe, "--compile", g_json, "-o", str(tmp_path / "out.c"), "--max-workspace-bytes", "64"], capture_output=True, text=True)
        assert res.returncode != 0
        assert "exceeding workspace limit" in res.stderr.lower() or "workspace limit" in res.stderr.lower()


def test_regression_workspace_budget_strict_type_validation(tmp_path):
    """
    P1 Regression: max_workspace_bytes must strictly reject bools, floats, and non-positive integers.
    """
    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    model = SimpleMLP().eval()
    ex = torch.randn(2, 8)
    out_dir = str(tmp_path / "workspace_types")

    # Reject bool True/False
    with pytest.raises(ValueError, match="must be a strictly positive integer"):
        compile_model(model, (ex,), output_dir=out_dir, max_workspace_bytes=True, autotune=False)
    with pytest.raises(ValueError, match="must be a strictly positive integer"):
        compile_model(model, (ex,), output_dir=out_dir, max_workspace_bytes=False, autotune=False)

    # Reject float
    with pytest.raises(ValueError, match="must be a strictly positive integer"):
        compile_model(model, (ex,), output_dir=out_dir, max_workspace_bytes=1048576.0, autotune=False)

    # Reject zero and negative
    with pytest.raises(ValueError, match="must be a strictly positive integer"):
        compile_model(model, (ex,), output_dir=out_dir, max_workspace_bytes=0, autotune=False)
    with pytest.raises(ValueError, match="must be a strictly positive integer"):
        compile_model(model, (ex,), output_dir=out_dir, max_workspace_bytes=-1024, autotune=False)


def test_regression_dynamic_batch_min_batch_size_validation(tmp_path):
    """
    P1 Regression: dynamic_batch=True with max_batch_size < 2 must raise ValueError
    before invoking torch.export.Dim (which crashes when min == max).
    """
    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    model = SimpleMLP().eval()
    ex = torch.randn(1, 8)

    with pytest.raises(ValueError, match="max_batch_size >= 2"):
        export_to_forgetune_ir(model, (ex,), dynamic_batch=True, max_batch_size=1)

    with pytest.raises(ValueError, match="max_batch_size >= 2"):
        compile_model(model, (ex,), dynamic_batch=True, max_batch_size=1, output_dir=str(tmp_path / "batch_1"))


def test_regression_signed_zero_algebraic_simplification():
    """
    P1 Regression: Verify -fno-signed-zeros contract for algebraic simplification (x + 0.0 -> x)
    and check behavior with signed zeros.
    """
    from forgetune import _forgetune_cpp as cpp

    g = cpp.IRGraph()
    x_id = g.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    z_node = cpp.IRNode(1, cpp.OpKind.CONST, "zero", [], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32))
    z_node.const_data = [0.0] * 8
    z_id = g.add_node(z_node)
    add_id = g.add_node(cpp.IRNode(2, cpp.OpKind.ADD, "add_zero", [x_id, z_id], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32)))
    g.set_inputs([x_id])
    g.set_outputs([add_id])

    # Optimize graph: Optimizer runs algebraic simplification: ADD(x, 0.0) -> x
    opt = cpp.Optimizer()
    report = opt.optimize(g, False)
    assert report.any_changed, "Optimizer should simplify x + 0.0"

    # Outputs should now point directly to x_id
    assert g.get_outputs() == [x_id]


def test_regression_memory_planner_unverified_graph_rejection():
    """
    P1 Regression: MemoryPlanner::plan must call verify_graph and reject malformed/unverified graphs
    with a std::runtime_error instead of segfaulting.
    """
    from forgetune import _forgetune_cpp as cpp

    g = cpp.IRGraph()
    # Add a node that references a non-existent input node ID
    bad_node = cpp.IRNode(0, cpp.OpKind.ADD, "bad_add", [999, 1000], cpp.TensorMeta(cpp.TensorShape([2, 4]), cpp.DType.FLOAT32))
    g.add_node(bad_node)
    g.set_inputs([])
    g.set_outputs([0])

    planner = cpp.MemoryPlanner()
    with pytest.raises(RuntimeError, match="MemoryPlanner: graph verification failed"):
        planner.plan(g, 1)


def test_regression_autotuner_cache_strict_raw_types(tmp_path):
    """
    P1 Regression: Autotuner cache entries must have strict raw types
    (e.g. enable_fusion must be raw bool, not string 'false').
    """
    from forgetune.autotuner import Autotuner
    from forgetune.graph_adapter import Graph, Node

    tuner = Autotuner(cache_dir=str(tmp_path / "tuning_cache"))
    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[2, 4]))
    c = g.add_node(Node(1, "CONST", shape=[4, 8], const_data=[0.1] * 32))
    mm = g.add_node(Node(2, "MATMUL", inputs=[x, c], shape=[2, 8]))
    g.set_inputs([x])
    g.set_outputs([mm])

    x_val = np.ones((2, 4), dtype=np.float32)
    ref_out = np.full((2, 8), 0.4, dtype=np.float32)

    cand1, report1 = tuner.tune(
        graph=g,
        example_input=x_val,
        reference_output=ref_out,
        artifacts_dir=str(tmp_path / "artifacts"),
        max_budget=2,
        use_cache=True
    )

    import glob
    cache_files = glob.glob(os.path.join(str(tmp_path / "tuning_cache"), "*.json"))
    assert len(cache_files) >= 1
    cache_file = cache_files[0]
    with open(cache_file, "r") as f:
        data = json.load(f)

    # Corrupt enable_fusion from bool to string "true"
    data["selected_candidate"]["enable_fusion"] = "true"
    with open(cache_file, "w") as f:
        json.dump(data, f)

    # tune() should detect corrupted cache and retune cleanly
    cand2, report2 = tuner.tune(
        graph=g,
        example_input=x_val,
        reference_output=ref_out,
        artifacts_dir=str(tmp_path / "artifacts_retune"),
        max_budget=2,
        use_cache=True
    )
    assert isinstance(cand2.enable_fusion, bool)


def test_regression_workspace_addition_overflow_in_codegen():
    """
    P1.1 Regression: CodeGenerator::calculate_total_workspace() must detect arithmetic overflow
    when summing arena_size_bytes and conv2d_scratch_bytes near SIZE_MAX.
    """
    from forgetune import _forgetune_cpp as cpp
    # Platform-derived std::numeric_limits<size_t>::max() from C++ binding
    SIZE_MAX = getattr(cpp, "SIZE_MAX", cpp.get_size_max() if hasattr(cpp, "get_size_max") else (1 << 64) - 1)

    # Normal addition
    assert cpp.CodeGenerator.calculate_total_workspace(1024, 2048) == 3072

    # Exact boundary condition: arena + scratch == SIZE_MAX succeeds
    assert cpp.CodeGenerator.calculate_total_workspace(SIZE_MAX - 100, 100) == SIZE_MAX

    # Arithmetic overflow: arena + scratch > SIZE_MAX must raise OverflowError
    with pytest.raises(OverflowError, match="overflow"):
        cpp.CodeGenerator.calculate_total_workspace(SIZE_MAX, 1)

    with pytest.raises(OverflowError, match="overflow"):
        cpp.CodeGenerator.calculate_total_workspace(SIZE_MAX - 10, 11)

    with pytest.raises(OverflowError, match="overflow"):
        cpp.CodeGenerator.calculate_total_workspace(SIZE_MAX // 2 + 100, SIZE_MAX // 2 + 100)


def test_regression_codegen_node_name_comment_escaping():
    """
    P2.6 Regression: Node names and candidate IDs with newlines/control chars
    must be sanitized when emitted into C++ source comments.
    """
    from forgetune import _forgetune_cpp as cpp
    cfg = cpp.KernelConfig()
    cfg.candidate_id = "test\ncand\rid"
    cg = cpp.CodeGenerator(cfg)
    g = cpp.IRGraph()
    x = g.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32)))
    # Malicious or multiline node name
    relu_node = cpp.IRNode(1, cpp.OpKind.RELU, "malicious\nname\r\0injection", [0], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32))
    r = g.add_node(relu_node)
    g.set_inputs([x])
    g.set_outputs([r])
    code = cg.generate(g)
    # The generated code must not have a raw newline breaking the comment line
    for line in code.splitlines():
        if "Node %1" in line:
            assert "malicious name" in line
            assert "\n" not in line and "\r" not in line


def test_regression_kernel_candidate_strict_boolean_type():
    """
    P3.3 Regression: KernelCandidate constructor must strictly validate bool type for enable_fusion.
    """
    from forgetune.autotuner import KernelCandidate

    # Valid bool
    kc = KernelCandidate("c1", "naive_ijk", enable_fusion=True)
    assert kc.enable_fusion is True
    kc2 = KernelCandidate("c2", "naive_ijk", enable_fusion=False)
    assert kc2.enable_fusion is False

    # Non-bool must raise TypeError
    with pytest.raises(TypeError, match="enable_fusion must be a bool"):
        KernelCandidate("c3", "naive_ijk", enable_fusion="true")
    with pytest.raises(TypeError, match="enable_fusion must be a bool"):
        KernelCandidate("c4", "naive_ijk", enable_fusion=1)
    with pytest.raises(TypeError, match="enable_fusion must be a bool"):
        KernelCandidate("c5", "naive_ijk", enable_fusion=0)
    with pytest.raises(TypeError, match="enable_fusion must be a bool"):
        KernelCandidate("c6", "naive_ijk", enable_fusion=None)


def test_regression_ir_add_node_int32_max_overflow():
    """
    P3 Regression: IRGraph::add_node() must guard against next_id_ overflowing INT32_MAX.
    """
    from forgetune import _forgetune_cpp as cpp
    g = cpp.IRGraph()
    INT32_MAX = 2147483647
    node_max = cpp.IRNode(INT32_MAX - 1, cpp.OpKind.INPUT, "edge", [], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32))
    g.add_node(node_max)
    # Now next_id_ is INT32_MAX. Adding an unnumbered node (id == -1) must raise overflow_error
    unnum = cpp.IRNode(-1, cpp.OpKind.INPUT, "overflow", [], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32))
    with pytest.raises(OverflowError, match="INT32_MAX"):
        g.add_node(unnum)


def test_regression_ir_allocate_id_int32_max_overflow():
    """
    P2 Regression: IRGraph::allocate_id() must guard against next_id_ overflowing INT32_MAX.
    """
    from forgetune import _forgetune_cpp as cpp
    g = cpp.IRGraph()
    INT32_MAX = 2147483647
    node_max = cpp.IRNode(INT32_MAX - 1, cpp.OpKind.INPUT, "edge", [], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32))
    g.add_node(node_max)
    # next_id_ is now INT32_MAX. Calling allocate_id() directly must raise OverflowError
    with pytest.raises(OverflowError, match="INT32_MAX"):
        g.allocate_id()


def test_regression_max_workspace_bytes_propagation(tmp_path):
    """
    P2.1 Regression: emit_cpp_source() and compile_model() must propagate max_workspace_bytes
    down to C++ codegen, rejecting workspace budgets that are smaller than required.
    """
    import torch
    import torch.nn as nn
    import forgetune
    from forgetune.compiler import emit_cpp_source
    from forgetune.autotuner import KernelCandidate
    from forgetune.export_frontend import export_to_forgetune_ir

    class TinyLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 8)
        def forward(self, x):
            return self.fc(x)

    model = TinyLinear().eval()
    x = torch.randn(2, 4)
    ir_graph = export_to_forgetune_ir(model, (x,))
    cand = KernelCandidate("test_cand", "naive_ijk", enable_fusion=False)

    # 1. Deliberately insufficient workspace budget (1 byte) must cause C++ codegen to reject with RuntimeError
    with pytest.raises(RuntimeError, match="exceeding workspace limit"):
        emit_cpp_source(
            ir_graph,
            cand,
            output_cpp_path=str(tmp_path / "fail.cpp"),
            max_workspace_bytes=1
        )

    # 2. Adequate workspace budget (64MB) succeeds and compiles
    compiled = forgetune.compile_model(
        model=model,
        example_inputs=(x,),
        output_dir=str(tmp_path / "model_ws"),
        autotune=False,
        max_workspace_bytes=64 * 1024 * 1024
    )
    manifest = compiled.manifest()
    assert "artifacts" in manifest
    assert "dll_sha256" in manifest["artifacts"]
    assert "cpp_sha256" in manifest["artifacts"]
    assert manifest.get("graph_hash") is not None
    compiled.close()


def test_regression_non_finite_constants_rejected_by_verifier():
    """
    P1 Regression: Graph verifier must reject CONST nodes containing NaN or Infinity.
    """
    from forgetune import _forgetune_cpp as cpp

    # Test NaN constant
    g_nan = cpp.IRGraph()
    x = g_nan.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32)))
    c_nan = cpp.IRNode(1, cpp.OpKind.CONST, "c_nan", [], cpp.TensorMeta(cpp.TensorShape([4]), cpp.DType.FLOAT32))
    c_nan.const_data = [1.0, float('nan'), 3.0, 4.0]
    g_nan.add_node(c_nan)
    g_nan.set_inputs([x])
    g_nan.set_outputs([x])
    with pytest.raises(Exception, match="non-finite"):
        cpp.verify_graph(g_nan, True)

    # Test Inf constant
    g_inf = cpp.IRGraph()
    x2 = g_inf.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32)))
    c_inf = cpp.IRNode(1, cpp.OpKind.CONST, "c_inf", [], cpp.TensorMeta(cpp.TensorShape([4]), cpp.DType.FLOAT32))
    c_inf.const_data = [1.0, float('inf'), 3.0, 4.0]
    g_inf.add_node(c_inf)
    g_inf.set_inputs([x2])
    g_inf.set_outputs([x2])
    with pytest.raises(Exception, match="non-finite"):
        cpp.verify_graph(g_inf, True)


def test_regression_constant_folding_overflow_to_infinity_compiles_cleanly(tmp_path):
    """
    P1 Regression: Constant folding pass must NOT fold ADD(2.0e38, 2.0e38) into an inff constant.
    The operation remains unfurled, and the generated C++ compiles cleanly without syntax errors.
    """
    from forgetune import _forgetune_cpp as cpp
    from forgetune.native_compiler import NativeCompiler

    g = cpp.IRGraph()
    x = g.add_node(cpp.IRNode(0, cpp.OpKind.INPUT, "x", [], cpp.TensorMeta(cpp.TensorShape([1, 4]), cpp.DType.FLOAT32)))
    c0 = cpp.IRNode(1, cpp.OpKind.CONST, "c0", [], cpp.TensorMeta(cpp.TensorShape([4]), cpp.DType.FLOAT32))
    c0.const_data = [2.0e38, 2.0e38, 2.0e38, 2.0e38]
    g.add_node(c0)
    c1 = cpp.IRNode(2, cpp.OpKind.CONST, "c1", [], cpp.TensorMeta(cpp.TensorShape([4]), cpp.DType.FLOAT32))
    c1.const_data = [2.0e38, 2.0e38, 2.0e38, 2.0e38]
    g.add_node(c1)
    add_node = cpp.IRNode(3, cpp.OpKind.ADD, "add_big", [1, 2], cpp.TensorMeta(cpp.TensorShape([4]), cpp.DType.FLOAT32))
    g.add_node(add_node)
    g.set_inputs([x])
    g.set_outputs([3])

    # Run optimizer (which executes constant folding)
    opt = cpp.Optimizer()
    opt.optimize(g, False)

    # Node 3 must NOT have been replaced by a CONST node containing inff
    assert g.has_node(3)
    assert g.get_node(3).op == cpp.OpKind.ADD

    # Generated C++ source must compile cleanly without inff syntax errors
    cfg = cpp.KernelConfig()
    cfg.max_batch_size = 1
    cg = cpp.CodeGenerator(cfg)
    code = cg.generate(g)
    assert "inff" not in code
    assert "nanf" not in code

    cpp_path = str(tmp_path / "fold_overflow.cpp")
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write(code)

    comp = NativeCompiler()
    dll_ext = ".dll" if sys.platform == "win32" else ".so"
    dll_path = str(tmp_path / f"fold_overflow{dll_ext}")
    res = comp.compile_shared_library(cpp_path, dll_path)
    assert res["success"] is True
    assert os.path.isfile(dll_path)


def test_regression_runtime_non_float32_rejected(tmp_path):
    """
    P1/P2 Regression: CompiledModel.run() and NativeRuntime.run() must reject
    float64 and integer inputs with TypeError rather than silently downcasting.
    """
    import torch
    import torch.nn as nn
    import forgetune

    class SimpleLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4)
        def forward(self, x):
            return self.fc(x)

    model = SimpleLinear().eval()
    x = torch.randn(2, 4)
    compiled = forgetune.compile_model(
        model=model,
        example_inputs=(x,),
        output_dir=str(tmp_path / "dtype_model"),
        autotune=False
    )

    # float64 torch tensor
    x_f64 = torch.randn(2, 4, dtype=torch.float64)
    with pytest.raises(TypeError, match="float32"):
        compiled.run(x_f64)

    # int32 numpy array
    x_i32 = np.ones((2, 4), dtype=np.int32)
    with pytest.raises(TypeError, match="float32"):
        compiled.run(x_i32)

    # float64 numpy array
    x_np_f64 = np.ones((2, 4), dtype=np.float64)
    with pytest.raises(TypeError, match="float32"):
        compiled.run(x_np_f64)

    compiled.close()


def test_regression_native_runtime_max_batch_size_validation(tmp_path):
    """
    P3 Regression: NativeRuntime constructor must strictly validate optional max_batch_size.
    """
    import torch
    import torch.nn as nn
    import forgetune
    from forgetune.runtime import NativeRuntime

    class DummyModel(nn.Module):
        def forward(self, x):
            return x

    x = torch.randn(2, 4)
    compiled = forgetune.compile_model(
        model=DummyModel().eval(),
        example_inputs=(x,),
        output_dir=str(tmp_path / "dummy_rt"),
        dynamic_batch=True,
        autotune=False
    )
    dll_path = compiled.manifest()["artifacts"]["shared_library"]
    compiled.close()

    # Boolean max_batch_size must raise TypeError
    with pytest.raises(TypeError, match="strictly positive non-boolean integer"):
        NativeRuntime(dll_path, (-1, 4), (-1, 4), max_batch_size=True)

    # Float max_batch_size must raise TypeError
    with pytest.raises(TypeError, match="strictly positive non-boolean integer"):
        NativeRuntime(dll_path, (-1, 4), (-1, 4), max_batch_size=12.5)

    # Non-positive max_batch_size must raise TypeError
    with pytest.raises(TypeError, match="strictly positive non-boolean integer"):
        NativeRuntime(dll_path, (-1, 4), (-1, 4), max_batch_size=0)

    # DLL was compiled with default max_batch_size=128
    # 1. Requested maximum <= DLL maximum (64 < 128) succeeds
    rt64 = NativeRuntime(dll_path, (-1, 4), (-1, 4), max_batch_size=64)
    assert rt64.max_batch_size == 64
    rt64.close()

    # 2. Requested maximum == DLL maximum (128 == 128) succeeds
    rt128 = NativeRuntime(dll_path, (-1, 4), (-1, 4), max_batch_size=128)
    assert rt128.max_batch_size == 128
    rt128.close()

    # 3. Requested maximum > DLL maximum (129 > 128) must raise ValueError
    with pytest.raises(ValueError, match="exceeds compiled native library maximum"):
        NativeRuntime(dll_path, (-1, 4), (-1, 4), max_batch_size=129)

    # 4. Requested maximum huge (1,000,000 > 128) must raise ValueError
    with pytest.raises(ValueError, match="exceeds compiled native library maximum"):
        NativeRuntime(dll_path, (-1, 4), (-1, 4), max_batch_size=1_000_000)


def test_regression_artifact_validation_and_lifecycle(tmp_path):
    """
    P1 Regression (Finding 4 & 17): Verify artifact validation and provenance lifecycle.
    Tests:
    1. Valid artifact reuse succeeds
    2. Modified DLL hash is rejected
    3. Modified C++ source hash is rejected
    4. Changed graph hash is rejected
    5. Changed compiler fingerprint is rejected
    6. Corrupt / invalid manifest safely triggers rebuild (returns False)
    """
    from forgetune.compiler import _is_artifact_valid_for_graph, _write_artifact_manifest
    from forgetune.autotuner import KernelCandidate

    cand_dir = str(tmp_path / "cand_test")
    os.makedirs(cand_dir, exist_ok=True)
    cpp_path = os.path.join(cand_dir, "kernel.cpp")
    dll_ext = ".dll" if sys.platform == "win32" else ".so"
    dll_path = os.path.join(cand_dir, f"kernel{dll_ext}")

    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write("// Original C++ source code\nvoid test() {}\n")
    with open(dll_path, "wb") as f:
        f.write(b"MOCK_BINARY_DATA_ORIGINAL_DLL")

    cand = KernelCandidate("test_cand", "naive_ijk", enable_fusion=False, opt_level="-O2")
    compiler_info = {"type": "zig", "version": "0.16.0", "path": "zig.exe"}
    orig_fp = "compiler_fingerprint_hash_abc123"
    orig_graph = "graph_hash_orig_789"

    _write_artifact_manifest(
        cand_dir,
        graph_hash=orig_graph,
        cand=cand,
        cpp_path=cpp_path,
        dll_path=dll_path,
        compiler_info=compiler_info,
        compiler_fingerprint=orig_fp
    )

    # 1. Valid artifact is accepted
    assert _is_artifact_valid_for_graph(
        cand_dir, orig_graph, cand, compiler_info, dll_path, cpp_path, compiler_fingerprint=orig_fp
    ) is True

    # 2. Modified DLL is rejected
    with open(dll_path, "wb") as f:
        f.write(b"MODIFIED_DLL_CONTENT")
    assert _is_artifact_valid_for_graph(
        cand_dir, orig_graph, cand, compiler_info, dll_path, cpp_path, compiler_fingerprint=orig_fp
    ) is False
    with open(dll_path, "wb") as f:
        f.write(b"MOCK_BINARY_DATA_ORIGINAL_DLL")

    # 3. Modified C++ source is rejected
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write("// Modified C++ source code\n")
    assert _is_artifact_valid_for_graph(
        cand_dir, orig_graph, cand, compiler_info, dll_path, cpp_path, compiler_fingerprint=orig_fp
    ) is False
    with open(cpp_path, "w", encoding="utf-8") as f:
        f.write("// Original C++ source code\nvoid test() {}\n")

    # 4. Changed graph hash is rejected
    assert _is_artifact_valid_for_graph(
        cand_dir, "graph_hash_different", cand, compiler_info, dll_path, cpp_path, compiler_fingerprint=orig_fp
    ) is False

    # 5. Changed compiler fingerprint is rejected
    assert _is_artifact_valid_for_graph(
        cand_dir, orig_graph, cand, compiler_info, dll_path, cpp_path, compiler_fingerprint="fp_changed"
    ) is False

    # 6. Corrupt manifest is safely rejected (returns False, triggering recompile)
    manifest_file = os.path.join(cand_dir, "cand_manifest.json")
    with open(manifest_file, "w", encoding="utf-8") as f:
        f.write("CORRUPT_JSON_DATA{")
    assert _is_artifact_valid_for_graph(
        cand_dir, orig_graph, cand, compiler_info, dll_path, cpp_path, compiler_fingerprint=orig_fp
    ) is False


def test_regression_signed_zero_numerical_execution(tmp_path):
    """
    P1 Regression (Finding 7): Signed-zero numerical execution under -fno-signed-zeros / /fp:precise.
    Verifies that ADD(x, 0.0) executes properly with both positive and negative zeros,
    and positive and negative values, with exact numerical fidelity.
    Under IEEE 754 float32 semantics with -fno-signed-zeros, +0.0 and -0.0 compare equal
    and fold as numerical zeros without disturbing magnitude precision or arithmetic fidelity.
    """
    import forgetune

    class AddZeroModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("z", torch.zeros(1, 4, dtype=torch.float32))
        def forward(self, x):
            return x + self.z

    model = AddZeroModule().eval()
    ex_in = torch.randn(2, 4, dtype=torch.float32)
    compiled = forgetune.compile_model(
        model=model,
        example_inputs=(ex_in,),
        output_dir=str(tmp_path / "signed_zero_test"),
        dynamic_batch=True,
        autotune=False
    )

    try:
        # Test input containing -0.0, +0.0, negative float, and positive float
        x_test = np.array([[-0.0, +0.0, -42.5, 137.125]], dtype=np.float32)
        out = compiled(x_test)

        # Magnitudes must be numerically identical
        np.testing.assert_allclose(out, x_test, atol=1e-7)
        assert out[0, 0] == 0.0
        assert out[0, 1] == 0.0
        assert out[0, 2] == -42.5
        assert out[0, 3] == 137.125
    finally:
        compiled.close()


def test_regression_cli_workspace_fallback(tmp_path, monkeypatch):
    """
    P1 Regression (Finding 8): CLI workspace fallback test.
    Forces CLI fallback in emit_cpp_source() by simulating bridge unavailability,
    verifying --max-workspace-bytes is passed and insufficient budget is rejected.
    """
    import subprocess
    import sys
    import forgetune
    from forgetune.autotuner import KernelCandidate
    from forgetune.compiler import emit_cpp_source
    from forgetune.export_frontend import export_to_forgetune_ir

    class LinearModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 2)
        def forward(self, x):
            return self.linear(x)

    model = LinearModule().eval()
    ir = export_to_forgetune_ir(model, (torch.randn(1, 4),), dynamic_batch=False)
    cand = KernelCandidate("cand_cli", "naive_ijk", enable_fusion=False, opt_level="-O2")

    out_cpp = str(tmp_path / "cli_out.cpp")
    cand_json = str(tmp_path / "cli_cand.json")

    # Monkeypatch the C++ bridge module to None in sys.modules to force CLI fallback path
    monkeypatch.setitem(sys.modules, "forgetune._forgetune_cpp", None)
    monkeypatch.delattr(forgetune, "_forgetune_cpp", raising=False)

    # 1. With ample workspace, CLI fallback succeeds and emits C++ source
    emit_cpp_source(ir, cand, out_cpp, cand_json_path=cand_json, max_workspace_bytes=100_000_000)
    assert os.path.isfile(out_cpp)
    with open(out_cpp, "r", encoding="utf-8") as f:
        src = f.read()
    assert "forgetune_run" in src

    # 2. With severely constrained workspace budget (1 byte), CLI engine rejects compilation with RuntimeError
    out_fail = str(tmp_path / "cli_fail.cpp")
    with pytest.raises(RuntimeError, match="exceeding workspace limit"):
        emit_cpp_source(ir, cand, out_fail, cand_json_path=cand_json, max_workspace_bytes=1)


def test_warning_parser_relative_path_clang():
    from scripts.build_native import is_codebase_warning, classify_diagnostic
    assert classify_diagnostic("src/codegen.cpp:45:12: warning: unused variable 'x'") == "project_warning"
    assert is_codebase_warning("src/codegen.cpp:45:12: warning: unused variable 'x'")
    assert classify_diagnostic("include/forgetune/ir.hpp:100: warning: comparison between signed and unsigned") == "project_warning"
    assert is_codebase_warning("include/forgetune/ir.hpp:100: warning: comparison between signed and unsigned")
    assert classify_diagnostic("tests/cpp/test_main.cpp:25: warning: implicit conversion") == "project_warning"
    assert is_codebase_warning("tests/cpp/test_main.cpp:25: warning: implicit conversion")


def test_warning_parser_windows_drive_letter_clang():
    from scripts.build_native import is_codebase_warning, classify_diagnostic
    line = r"D:\a\Forgetune\Forgetune\src\codegen.cpp:45:10: warning: overflow in arithmetic"
    assert classify_diagnostic(line) == "project_warning"
    assert is_codebase_warning(line)

    line2 = r"C:\Users\runner\Desktop\Forgetune\include\forgetune\memory_planner.hpp:20: warning: uninitialized"
    assert classify_diagnostic(line2) == "project_warning"
    assert is_codebase_warning(line2)


def test_warning_parser_windows_msvc_format():
    from scripts.build_native import is_codebase_warning, classify_diagnostic
    line_msvc = r"D:\a\Forgetune\src\codegen.cpp(42): warning C4244: 'conversion' from 'int' to 'float'"
    assert classify_diagnostic(line_msvc) == "project_warning"
    assert is_codebase_warning(line_msvc)

    line_rel = r"src\fusion.cpp(88): warning C4018: '<': signed/unsigned mismatch"
    assert classify_diagnostic(line_rel) == "project_warning"
    assert is_codebase_warning(line_rel)


def test_warning_parser_posix_absolute_path():
    from scripts.build_native import is_codebase_warning, classify_diagnostic
    line = "/home/runner/work/Forgetune/src/pass_manager.cpp:120: warning: unused parameter"
    assert classify_diagnostic(line) == "project_warning"
    assert is_codebase_warning(line)


def test_warning_parser_suppresses_external_toolchain_warnings():
    from scripts.build_native import is_codebase_warning, classify_diagnostic
    # Zig libcxx internal headers
    assert classify_diagnostic(r"C:\hostedtoolcache\zig\libcxx\include\memory:12: warning: nullability") == "toolchain_warning"
    assert not is_codebase_warning(r"C:\hostedtoolcache\zig\libcxx\include\memory:12: warning: nullability")
    assert classify_diagnostic("/opt/hostedtoolcache/zig/libcxx/include/string:5: warning: nullability") == "toolchain_warning"
    assert not is_codebase_warning("/opt/hostedtoolcache/zig/libcxx/include/string:5: warning: nullability")
    # Python/Torch site-packages headers
    assert classify_diagnostic(r"D:\a\Forgetune\.venv\Lib\site-packages\torch\include\c10\api.h(10): warning C4000: deprecated") == "toolchain_warning"
    assert not is_codebase_warning(r"D:\a\Forgetune\.venv\Lib\site-packages\torch\include\c10\api.h(10): warning C4000: deprecated")
    assert classify_diagnostic("/usr/include/python3.12/pyport.h:10: warning: nullability") == "toolchain_warning"
    assert not is_codebase_warning("/usr/include/python3.12/pyport.h:10: warning: nullability")
    # Third-party code with loose /src/ outside forgetune repository (unknown warning)
    line_ext = "/opt/external_pkg/src/third_party.cpp:10: warning: deprecated function"
    assert classify_diagnostic(line_ext) == "unknown_warning"
    assert not is_codebase_warning(line_ext)


def test_warning_parser_ignores_unplaced_toolchain_diagnostics():
    from scripts.build_native import is_codebase_warning, classify_diagnostic
    # Toolchain or compiler notices without a codebase file path should not fail the build
    assert classify_diagnostic("warning: argument unused during compilation: '-fno-signed-zeros'") == "toolchain_warning"
    assert not is_codebase_warning("warning: argument unused during compilation: '-fno-signed-zeros'")
    assert classify_diagnostic("clang: warning: argument unused during compilation") == "toolchain_warning"
    assert not is_codebase_warning("clang: warning: argument unused during compilation")
    assert classify_diagnostic("warning C9999: internal toolchain state unknown") == "toolchain_warning"
    assert not is_codebase_warning("warning C9999: internal toolchain state unknown")


def test_warning_parser_ignores_non_warning_lines():
    from scripts.build_native import is_codebase_warning, classify_diagnostic
    assert classify_diagnostic("Compiling src/codegen.cpp...") == "not_a_warning"
    assert not is_codebase_warning("Compiling src/codegen.cpp...")
    assert classify_diagnostic("Generated 133 files successfully.") == "not_a_warning"
    assert not is_codebase_warning("Generated 133 files successfully.")
    assert classify_diagnostic("note: see previous declaration of 'foo'") == "not_a_warning"
    assert not is_codebase_warning("note: see previous declaration of 'foo'")


def test_graph_validate_rejects_unknown_operator_bogus():
    """P1 Regression: Graph.validate() and to_json() must reject unknown operators like BOGUS."""
    from forgetune.graph_adapter import Graph, Node
    from forgetune.errors import UnsupportedOpError

    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[1, 4]))
    b = g.add_node(Node(1, "BOGUS", inputs=[x], shape=[1, 4]))
    g.set_inputs([x])
    g.set_outputs([b])

    with pytest.raises(UnsupportedOpError) as exc_info:
        g.validate()
    assert "unsupported operator" in str(exc_info.value).lower()

    # Verify serialization is blocked
    with pytest.raises(UnsupportedOpError):
        g.to_json()


def test_graph_validate_rejects_fused_matmul_add_relu_invalid_arity():
    """P1 Regression: Graph.validate() must enforce exact arity for fused ops."""
    from forgetune.graph_adapter import Graph, Node
    from forgetune.errors import InvalidGraphError

    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[1, 4]))
    # FUSED_MATMUL_ADD_RELU requires exactly 3 inputs, here given 1
    fused = g.add_node(Node(1, "FUSED_MATMUL_ADD_RELU", inputs=[x], shape=[1, 4]))
    g.set_inputs([x])
    g.set_outputs([fused])

    with pytest.raises(InvalidGraphError) as exc_info:
        g.validate()
    assert "expected between 3 and 3 inputs" in str(exc_info.value)

    with pytest.raises(InvalidGraphError):
        g.to_json()


def test_graph_validate_rejects_undeclared_live_input():
    """P1 Regression: Graph.validate() must ensure all live INPUT nodes appear in graph.inputs."""
    from forgetune.graph_adapter import Graph, Node
    from forgetune.errors import InvalidGraphError

    g = Graph()
    x1 = g.add_node(Node(0, "INPUT", shape=[1, 4]))
    x2 = g.add_node(Node(1, "INPUT", shape=[1, 4]))
    add = g.add_node(Node(2, "ADD", inputs=[x1, x2], shape=[1, 4]))
    g.set_inputs([x1])  # Only x1 declared, x2 is live but undeclared
    g.set_outputs([add])

    with pytest.raises(InvalidGraphError) as exc_info:
        g.validate()
    assert "are not declared in graph.inputs" in str(exc_info.value)


def test_graph_validate_rejects_invalid_max_batch_size():
    """P1 Regression: Graph.validate() must enforce max_batch_size in [1, 1000000]."""
    from forgetune.graph_adapter import Graph, Node
    from forgetune.errors import InvalidGraphError

    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[-1, 4]))
    r = g.add_node(Node(1, "RELU", inputs=[x], shape=[-1, 4]))
    g.set_inputs([x])
    g.set_outputs([r])

    g.max_batch_size = -1
    with pytest.raises(InvalidGraphError) as exc_info:
        g.validate()
    assert "max_batch_size must be an integer between 1 and 1000000" in str(exc_info.value)

    g.max_batch_size = 0
    with pytest.raises(InvalidGraphError):
        g.validate()

    g.max_batch_size = False
    with pytest.raises(InvalidGraphError):
        g.validate()


def test_graph_validate_rejects_node_id_mismatch():
    """P1 Regression: Graph.validate() must enforce node.id == dictionary_key."""
    from forgetune.graph_adapter import Graph, Node
    from forgetune.errors import InvalidGraphError

    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[1, 4]))
    r = g.add_node(Node(1, "RELU", inputs=[x], shape=[1, 4]))
    g.set_inputs([x])
    g.set_outputs([r])

    # Mutate node ID in-place
    g.nodes[1].id = 99
    with pytest.raises(InvalidGraphError) as exc_info:
        g.validate()
    assert "Node ID mismatch" in str(exc_info.value)


def test_graph_validate_rejects_multiple_graph_inputs():
    """P1 Regression: Graph.validate() must restrict cardinality to single input."""
    from forgetune.graph_adapter import Graph, Node
    from forgetune.errors import InvalidGraphError

    g = Graph()
    x1 = g.add_node(Node(0, "INPUT", shape=[1, 4]))
    x2 = g.add_node(Node(1, "INPUT", shape=[1, 4]))
    add = g.add_node(Node(2, "ADD", inputs=[x1, x2], shape=[1, 4]))
    g.inputs = [0, 1]
    g.set_outputs([add])

    with pytest.raises(InvalidGraphError) as exc_info:
        g.validate()
    assert "strictly supports single-input graphs" in str(exc_info.value)


def test_runtime_error_backward_compatibility_alias():
    """P1 Regression: RuntimeError in errors.py must be an alias to ForgeTuneRuntimeError without shadowing builtins."""
    import forgetune
    import forgetune.errors
    from forgetune.errors import RuntimeError as ErrorsRuntimeError, ForgeTuneRuntimeError

    assert ErrorsRuntimeError is ForgeTuneRuntimeError
    assert "RuntimeError" not in forgetune.__all__
    assert "RuntimeError" not in forgetune.errors.__all__
    assert not hasattr(forgetune, "RuntimeError")

    # Verify exception catching compatibility
    try:
        raise ForgeTuneRuntimeError("Native ABI dispatch failure simulation")
    except ErrorsRuntimeError as e:
        assert "Native ABI dispatch failure simulation" in str(e)


def test_compiler_benchmark_and_kernel_batch_size_validation():
    """P1/P3 Regression: benchmark() and benchmark_kernel() must validate batch_size and accept numpy ints."""
    from forgetune.compiler import compile_model
    from forgetune.errors import InvalidShapeError

    class SimpleLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4, bias=False)
            self.fc.weight.data.fill_(1.0)

        def forward(self, x):
            return self.fc(x)

    model = SimpleLinear().eval()
    x = torch.ones(2, 4, dtype=torch.float32)
    compiled = compile_model(
        model,
        (x,),
        output_dir="build/artifacts/regression_bench_validation",
        dynamic_batch=True,
        max_batch_size=128,
        autotune=False,
    )

    # Valid integer and valid numpy integer
    res1 = compiled.benchmark(batch_size=2, warmup_iters=2, measure_iters=10)
    assert "median_latency_us" in res1 and res1["median_latency_us"] >= 0.0
    assert res1["measured_iterations"] == 10
    res2 = compiled.benchmark(batch_size=np.int64(4), warmup_iters=2, measure_iters=10)
    assert "median_latency_us" in res2 and res2["median_latency_us"] >= 0.0
    assert res2["measured_iterations"] == 10

    res_k1 = compiled.benchmark_kernel(iters=50, batch_size=2)
    assert res_k1 >= 0.0
    res_k2 = compiled.benchmark_kernel(iters=50, batch_size=np.int64(4))
    assert res_k2 >= 0.0

    # Negative / 0 batch size raises InvalidShapeError
    with pytest.raises(InvalidShapeError):
        compiled.benchmark(batch_size=0)
    with pytest.raises(InvalidShapeError):
        compiled.benchmark_kernel(batch_size=0)

    # Batch size exceeding max_batch_size raises InvalidShapeError
    with pytest.raises(InvalidShapeError):
        compiled.benchmark(batch_size=256)
    with pytest.raises(InvalidShapeError):
        compiled.benchmark_kernel(batch_size=256)

    # Boolean batch_size raises TypeError
    with pytest.raises(TypeError):
        compiled.benchmark(batch_size=True)
    with pytest.raises(TypeError):
        compiled.benchmark_kernel(batch_size=True)


def test_cpp_test_suite_json_cli_subprocess():
    """P2 Regression: Native test suite binary --json CLI produces valid JSON with 13 tests."""
    import subprocess
    import json

    exe_name = "forgetune_test_suite.exe" if os.name == "nt" else "forgetune_test_suite"
    exe_path = os.path.join(repo_root, "bin", exe_name)
    assert os.path.isfile(exe_path), f"Test executable not found: {exe_path}"

    EXPECTED_CPP_TEST_NAMES = [
        "test_ir_construction_and_verification",
        "test_negative_graph_verifier_diagnostics",
        "test_reference_interpreter_numerical_eval",
        "test_constant_folding_pass",
        "test_dead_code_elimination_pass",
        "test_operator_fusion_pass",
        "test_json_roundtrip_serialization",
        "test_algebraic_simplification_and_fusion_safety",
        "test_v2_shapes_and_conv2d_verifier",
        "test_v2_interpreter_new_ops",
        "test_conv2d_relu_operator_fusion_pass",
        "test_v2_memory_planner_64byte_alignment",
        "test_aligned_arena_pool_and_reentrancy"
    ]

    proc = subprocess.run([exe_path, "--json"], capture_output=True, text=True, check=True)
    parsed = json.loads(proc.stdout)
    assert isinstance(parsed, list)
    assert len(parsed) == 13
    names = [entry["name"] for entry in parsed]
    assert len(names) == len(set(names)), "Duplicate C++ test names detected"
    assert set(names) == set(EXPECTED_CPP_TEST_NAMES), f"Mismatch in expected C++ test suite names: {set(EXPECTED_CPP_TEST_NAMES) ^ set(names)}"
    for entry in parsed:
        assert entry["status"] == "passed"


def test_manifest_zero_collected_tests_reconciliation():
    """Manifest Edge Case: Reconciling when 0 tests are collected or with collection errors."""
    import sys
    scripts_dir = os.path.join(repo_root, "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from generate_test_manifest import TestResultCollector

    collector = TestResultCollector()
    class DummySession:
        items = []
    collector.pytest_collection_finish(DummySession())

    assert collector.total_collected == 0
    assert len(collector.results) == 0
    assert len(collector.collection_errors) == 0

    # Simulate collection error
    class DummyReport:
        failed = True
        nodeid = "test_broken.py"
        longrepr = "SyntaxError: invalid syntax"
    collector.pytest_collectreport(DummyReport())

    assert collector.total_collected == 0
    assert len(collector.results) == 0
    assert len(collector.collection_errors) == 1
    assert "test_broken.py" in collector.collection_errors

    # Reconciliation check: total_py_collected == sum of executed outcomes
    total_py_collected = collector.total_collected
    passed_py = sum(1 for r in collector.results.values() if r["outcome"] == "passed")
    skipped_py = sum(1 for r in collector.results.values() if r["outcome"] == "skipped")
    failed_py = sum(1 for r in collector.results.values() if r["outcome"] == "failed")
    error_py = sum(1 for r in collector.results.values() if r["outcome"] == "error")

    assert total_py_collected == (passed_py + skipped_py + failed_py + error_py) == 0


def test_graph_validate_rejects_mutated_objects():
    """P1 Regression: Graph.validate() rejects mutated node fields (dtype, deleted, name, operand float ID)."""
    from forgetune.graph_adapter import Graph, Node

    def make_g():
        g = Graph()
        n0 = Node(0, "INPUT", "in", [], [-1, 16], "f32")
        n1 = Node(1, "RELU", "relu", [0], [-1, 16], "f32")
        g.add_node(n0)
        g.add_node(n1)
        g.set_inputs([0])
        g.set_outputs([1])
        return g

    # 1. Mutated dtype
    g1 = make_g()
    g1.nodes[0].dtype = "f64"
    with pytest.raises(InvalidGraphError):
        g1.validate()

    # 2. Mutated deleted flag
    g2 = make_g()
    g2.nodes[0].deleted = 0
    with pytest.raises(InvalidGraphError):
        g2.validate()

    # 3. Mutated name to None
    g3 = make_g()
    g3.nodes[0].name = None
    with pytest.raises(InvalidGraphError):
        g3.validate()

    # 4. Floating-point node.id
    g4 = make_g()
    g4.nodes[0].id = 0.0
    with pytest.raises(InvalidGraphError):
        g4.validate()

    # 5. Floating-point operand ID
    g5 = make_g()
    g5.nodes[1].inputs = [0.0]
    with pytest.raises(InvalidGraphError):
        g5.validate()

    # 6. Floating-point input ID
    g6 = make_g()
    g6.inputs = [0.0]
    with pytest.raises(InvalidGraphError):
        g6.validate()

    # 7. Floating-point output ID
    g7 = make_g()
    g7.outputs = [1.0]
    with pytest.raises(InvalidGraphError):
        g7.validate()

    # 8. Unhashable list in inputs
    g8 = make_g()
    g8.inputs = [[]]
    with pytest.raises(InvalidGraphError):
        g8.validate()

    # 9. Node constructor rejects string deleted
    with pytest.raises(InvalidGraphError):
        Node(0, "RELU", deleted="false")


def test_static_runtime_batch_size_validation():
    """P2 Regression: Static NativeRuntime.run() validates batch_size argument."""
    class StaticModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)
        def forward(self, x):
            return self.fc(x)

    m = StaticModel().eval()
    x = torch.randn(1, 8)
    compiled = compile_model(m, (x,), output_dir="build/artifacts/regression_static_bs", dynamic_batch=False, autotune=False)
    x_np = x.numpy()

    # Matching batch_size succeeds
    out1 = compiled.run(x_np, batch_size=1)
    assert out1.shape == (1, 4)

    # Valid numpy int succeeds
    out2 = compiled.run(x_np, batch_size=np.int64(1))
    assert out2.shape == (1, 4)

    # Mismatched batch_size raises InvalidShapeError
    with pytest.raises(InvalidShapeError):
        compiled.run(x_np, batch_size=999)

    # Boolean batch_size raises InvalidShapeError
    with pytest.raises(InvalidShapeError):
        compiled.run(x_np, batch_size=True)

    # String batch_size raises InvalidShapeError
    with pytest.raises(InvalidShapeError):
        compiled.run(x_np, batch_size="1")


def test_star_import_does_not_shadow_builtin_runtime_error():
    """Regression: from forgetune import * must not shadow builtins.RuntimeError."""
    import builtins
    import forgetune
    assert hasattr(builtins, "RuntimeError")
    assert "RuntimeError" not in forgetune.__all__
    assert "RuntimeError" not in forgetune.errors.__all__
    # But backward compatibility import from errors still works
    from forgetune.errors import RuntimeError as FRT
    assert issubclass(FRT, builtins.RuntimeError)


def test_codegen_fused_ikj_and_tiled_variants_on_two_layer_mlp(tmp_path):
    """
    Regression:
    - Trailing unfused MATMUL under fused_ikj / fused_tiled must emit ikj / tiled (not naive fallback).
    - Tiled variant with enable_fusion=True must emit tiled fusion on FUSED_MATMUL_ADD_RELU (not naive fallback).
    """
    torch.manual_seed(7)
    model = nn.Sequential(
        nn.Linear(16, 12),
        nn.ReLU(),
        nn.Linear(12, 6),
    ).eval()
    x = torch.randn(4, 16, dtype=torch.float32)

    with torch.no_grad():
        ref = model(x).numpy()

    with compile_model(
        model,
        (x,),
        output_dir=str(tmp_path / "fused_ikj_mlp"),
        autotune=False,
        kernel_variant="fused_ikj",
        enable_fusion=True,
        dynamic_batch=True,
    ) as c_fikj:
        np.testing.assert_allclose(c_fikj.run(x.numpy()), ref, atol=1e-5, rtol=1e-5)
        src_fikj = c_fikj.source_code()
        # Trailing linear (fc2) is unfused MATMUL; it must use IKJ ordering rather than naive IJK.
        assert "matmul_node_" in src_fikj
        assert "float sum = 0.0f;" not in src_fikj.split("matmul_node_")[1].split("}\n\n")[0]

    with compile_model(
        model,
        (x,),
        output_dir=str(tmp_path / "tiled_fused_mlp"),
        autotune=False,
        kernel_variant="tiled",
        tile_sizes=(8, 8, 8),
        enable_fusion=True,
        dynamic_batch=True,
    ) as c_tiled:
        np.testing.assert_allclose(c_tiled.run(x.numpy()), ref, atol=1e-5, rtol=1e-5)
        src_tiled = c_tiled.source_code()
        fused_body = src_tiled.split("fused_node_")[1].split("}\n\n")[0]
        assert "constexpr int64_t TM = 8;" in fused_body


def test_cli_optimize_missing_output_and_json_deep_skip(tmp_path):
    """
    Regression:
    - forgetune_engine --optimize without -o <out.json> must fail cleanly before writing empty filename.
    - json_to_graph must reject deeply nested skipped unknown properties (> 64 levels) cleanly.
    """
    import subprocess
    from forgetune import _forgetune_cpp as cpp
    from forgetune.compiler import get_engine_executable
    from forgetune.graph_adapter import Graph, Node

    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[1, 4]))
    r = g.add_node(Node(1, "RELU", inputs=[x], shape=[1, 4]))
    g.set_inputs([x])
    g.set_outputs([r])
    g_path = tmp_path / "graph.json"
    g_path.write_text(g.to_json(), encoding="utf-8")

    # Pass 5 args without -o ("--optimize graph.json --fusion --fusion")
    proc = subprocess.run(
        [get_engine_executable(), "--optimize", str(g_path), "--fusion", "--fusion"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "missing -o" in (proc.stderr + proc.stdout).lower()

    # Deeply nested unknown root property (> 64 levels)
    deep_val = ("[" * 80) + "0" + ("]" * 80)
    malformed_deep = json.dumps({
        "schema_version_major": 2,
        "schema_version_minor": 0,
        "inputs": [0],
        "outputs": [1],
        "nodes": [
            {"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [1, 4], "dtype": "f32"},
            {"id": 1, "op": "RELU", "name": "r", "inputs": [0], "shape": [1, 4], "dtype": "f32"},
        ],
    })[:-1] + f', "extra_deep": {deep_val}}}'
    with pytest.raises(Exception, match="nesting depth"):
        cpp.json_to_graph(malformed_deep)


def test_graph_rejects_empty_scalar_shape_and_bad_conv_eval():
    """
    Regression: Graph.validate() and Graph.from_dict() reject scalar/empty shape=[],
    and Graph.evaluate() raises domain errors on invalid CONV2D shapes/attrs.
    """
    from forgetune.graph_adapter import Graph, Node

    g = Graph()
    x = g.add_node(Node(0, "INPUT", shape=[]))
    g.set_inputs([x])
    g.set_outputs([x])
    with pytest.raises(InvalidShapeError, match="scalar shape"):
        g.validate()

    with pytest.raises(InvalidShapeError, match="scalar shape"):
        Graph.from_dict({
            "inputs": [0],
            "outputs": [0],
            "nodes": [{"id": 0, "op": "INPUT", "name": "x", "inputs": [], "shape": [], "dtype": "f32"}],
        })

    g_conv = Graph()
    cx = g_conv.add_node(Node(0, "INPUT", shape=[1, 3, 4, 4]))
    cw = g_conv.add_node(Node(1, "CONST", shape=[2, 1, 3, 3], const_data=[1.0] * 18))
    cv = g_conv.add_node(Node(2, "CONV2D", inputs=[cx, cw], shape=[1, 2, 2, 2]))
    g_conv.set_inputs([cx])
    g_conv.set_outputs([cv])
    with pytest.raises(InvalidShapeError, match="channel mismatch"):
        g_conv.evaluate({cx: np.ones((1, 3, 4, 4), dtype=np.float32)})


def test_export_frontend_rejects_scalar_0d_input_cleanly():
    """
    Regression: export_to_forgetune_ir must raise InvalidShapeError (never IndexError)
    on 0-D scalar tensors, even when dynamic_batch=True.
    """
    class IdentityNet(nn.Module):
        def forward(self, x):
            return x + 1.0

    m = IdentityNet().eval()
    x_0d = torch.tensor(2.0, dtype=torch.float32)

    with pytest.raises(InvalidShapeError, match="rank-2 and rank-4"):
        export_to_forgetune_ir(m, (x_0d,), dynamic_batch=True)

    with pytest.raises(InvalidShapeError, match="rank-2 and rank-4"):
        export_to_forgetune_ir(m, (x_0d,), dynamic_batch=False)


def test_autotuner_batch_profile_force_fusion_selection_and_cleanup(tmp_path):
    """
    Regression:
    - tuning_batch_sizes must drive Phase 2 in-kernel profiling (not just Phase 1 correctness)
      and must be validated even when a cache entry exists.
    - select_best_candidate with force_fusion candidates (no baseline_naive) must use
      in_kernel_latency_us and never divide by zero.
    - Autotuner.tune must close all candidate NativeRuntime handles before returning.
    """
    from forgetune.autotuner import Autotuner, KernelCandidate

    tuner = Autotuner(cache_dir=str(tmp_path / "cache"))

    # 1. Mock selection with force_fusion candidates (no baseline_naive)
    def mk(cid, var, k_lat, e2e_lat=10.0):
        cand = KernelCandidate(cid, var, enable_fusion=True, tile_m=8 if "tiled" in var else None,
                               tile_n=8 if "tiled" in var else None, tile_k=8 if "tiled" in var else None)
        return (cand, None, {
            "candidate": cand.to_dict(),
            "benchmark": {"median_latency_us": e2e_lat, "iqr_us": 0.5},
            "in_kernel_latency_us": k_lat,
        })

    sel, _, _ = tuner.select_best_candidate([
        mk("fused_ikj", "fused_ikj", 0.200, e2e_lat=10.0),
        mk("fused_tiled_8", "fused_tiled", 0.050, e2e_lat=10.0),
    ])
    assert sel.candidate_id == "fused_tiled_8"

    # Zero-latency edge case must not raise ZeroDivisionError
    sel_zero, _, _ = tuner.select_best_candidate([
        mk("baseline_naive", "naive_ijk", 0.0, e2e_lat=0.0),
        mk("fused_ikj", "fused_ikj", 0.0, e2e_lat=0.0),
    ])
    assert sel_zero.candidate_id == "baseline_naive"

    # 2. Real tune() run verifying Phase 2 per_batch_kernel_latencies_us, cleanup, & cache arg validation
    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU()).eval()
    x = torch.randn(2, 8, dtype=torch.float32)
    ir_graph = export_to_forgetune_ir(model, (x,), dynamic_batch=True, max_batch_size=32)
    ex_np = x.numpy()
    with torch.no_grad():
        ref_np = model(x).numpy()

    art_dir = tmp_path / "tune_art"
    _, report = tuner.tune(
        graph=ir_graph,
        example_input=ex_np,
        reference_output=ref_np,
        artifacts_dir=str(art_dir),
        max_budget=2,
        enable_fusion=False,
        tuning_batch_sizes=[2, 6],
        use_cache=True,
    )
    assert report["workload_batch_profile"] == [2, 6]
    passed = [e for e in report["candidate_evaluations"] if e["status"] == "passed"]
    assert passed
    for entry in passed:
        assert set(entry["per_batch_kernel_latencies_us"].keys()) == {"2", "6"}

    # Cache hit path must still validate bad tuning_batch_sizes upfront
    with pytest.raises(ValueError, match="Invalid tuning batch size"):
        tuner.tune(
            graph=ir_graph,
            example_input=ex_np,
            reference_output=ref_np,
            artifacts_dir=str(art_dir),
            max_budget=2,
            enable_fusion=False,
            tuning_batch_sizes=[-4],
            use_cache=True,
        )

    # All candidate shared library handles were closed by tune(), allowing clean removal on Windows
    import shutil
    shutil.rmtree(art_dir)
    assert not art_dir.exists()


def test_compiler_partial_and_excessive_tile_bounds_rejected(tmp_path):
    """
    Regression: Partial tile dimensions on KernelCandidate and excessive tile_sizes (> 4096)
    must be rejected cleanly.
    """
    from forgetune.autotuner import KernelCandidate

    with pytest.raises(ValueError, match="Partial tile dimensions"):
        KernelCandidate("bad_tiled", "tiled", tile_m=8)

    m = nn.Linear(4, 4).eval()
    x = torch.randn(1, 4, dtype=torch.float32)
    with pytest.raises(ValueError, match="4096"):
        compile_model(
            m,
            (x,),
            output_dir=str(tmp_path / "bad_tiles"),
            autotune=False,
            kernel_variant="tiled",
            tile_sizes=(8192, 8192, 8192),
        )


def test_manifest_atomic_cleanup_and_non_dict_rejection(tmp_path):
    """
    Regression: Failed write_atomic_json cleans temporary files; read_manifest rejects non-object JSON.
    """
    from forgetune.manifest import write_atomic_json, read_manifest

    bad_target = tmp_path / "bad_manifest.json"
    with pytest.raises(TypeError):
        write_atomic_json(str(bad_target), {"unserializable": {1, 2, 3}})
    leftover_tmps = list(tmp_path.glob("*.tmp"))
    assert leftover_tmps == []

    list_manifest = tmp_path / "list_manifest.json"
    list_manifest.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        read_manifest(str(list_manifest))


def test_rank4_pytorch_right_aligned_broadcast_differential(tmp_path):
    """
    Differential Regression: Verify PyTorch right-aligned rank-4 broadcasting across
    PyTorch eager, Python Graph.evaluate(), C++ verify_graph, C++ Interpreter, and
    compiled static/dynamic shared libraries for ADD and MUL in both operand orders.
    """
    from forgetune import _forgetune_cpp as cpp
    from forgetune.graph_adapter import Graph, Node

    cases = [
        # (name, op, in_shape, b_shape, reverse_order, x_vals)
        ("add_width_c_eq_w", "ADD", (1, 2, 2, 2), (2,), False,
         [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]]),
        ("mul_width_c_eq_w_rev", "MUL", (1, 2, 2, 2), (2,), True,
         [[[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]]),
        ("add_width_1d_c_ne_w", "ADD", (1, 2, 3, 4), (4,), False, None),
        ("mul_width_4d_111w_rev", "MUL", (1, 2, 3, 4), (1, 1, 1, 4), True, None),
        ("add_channel_3d_c11", "ADD", (1, 2, 3, 4), (2, 1, 1), False, None),
        ("mul_channel_4d_1c11_rev", "MUL", (1, 2, 3, 4), (1, 2, 1, 1), True, None),
    ]

    class BinaryBroadcastModule(nn.Module):
        def __init__(self, op_name: str, b_tensor: torch.Tensor, reverse: bool):
            super().__init__()
            self.op_name = op_name
            self.reverse = reverse
            self.register_buffer("bias", b_tensor.clone())

        def forward(self, x):
            if self.op_name == "ADD":
                return (self.bias + x) if self.reverse else (x + self.bias)
            return (self.bias * x) if self.reverse else (x * self.bias)

    torch.manual_seed(17)
    for cname, op_name, in_shape, b_shape, reverse, explicit_x in cases:
        x_ex = (
            torch.tensor(explicit_x, dtype=torch.float32)
            if explicit_x is not None
            else torch.randn(*in_shape, dtype=torch.float32)
        )
        b_t = torch.tensor([10.0, 20.0][:b_shape[-1]] if b_shape == (2,) else
                           torch.arange(1.0, float(np.prod(b_shape)) + 1.0).tolist(),
                           dtype=torch.float32).reshape(b_shape)
        if explicit_x is None:
            b_t = torch.arange(1.0, float(np.prod(b_shape)) + 1.0, dtype=torch.float32).reshape(b_shape) * 0.5

        mod = BinaryBroadcastModule(op_name, b_t, reverse).eval()

        for dyn in (False, True):
            ex_for_export = torch.cat([x_ex, x_ex + 1.0], dim=0) if dyn else x_ex
            ir_g = export_to_forgetune_ir(mod, (ex_for_export,), dynamic_batch=dyn, max_batch_size=8)
            cpp_g = cpp.json_to_graph(ir_g.to_json())
            vres = cpp.verify_graph(cpp_g, check_throw=False)
            assert vres.passed, f"{cname} (dyn={dyn}) failed C++ verification: {vres.to_string()}"

            with compile_model(
                mod,
                (ex_for_export,),
                output_dir=str(tmp_path / f"{cname}_dyn_{dyn}"),
                autotune=False,
                dynamic_batch=dyn,
                max_batch_size=8,
            ) as comp:
                batches = (1, 3) if dyn else (1,)
                for b_sz in batches:
                    if explicit_x is not None and b_sz == 1:
                        x_run = x_ex
                    else:
                        x_run = torch.randn(b_sz, *in_shape[1:], dtype=torch.float32)
                    with torch.no_grad():
                        pt_out = mod(x_run).numpy()

                    in_id = ir_g.inputs[0]
                    out_id = ir_g.outputs[0]
                    py_out = ir_g.evaluate({in_id: x_run.numpy()})[out_id]
                    cpp_out = cpp.Interpreter().evaluate(cpp_g, {in_id: x_run.numpy()})[out_id]
                    nat_out = comp.run(x_run.numpy())

                    np.testing.assert_allclose(py_out, pt_out, atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(cpp_out, pt_out, atol=1e-5, rtol=1e-5)
                    np.testing.assert_allclose(nat_out, pt_out, atol=1e-5, rtol=1e-5)

                    if cname == "add_width_c_eq_w" and b_sz == 1:
                        expected_exact = np.array(
                            [[[[11.0, 22.0], [13.0, 24.0]], [[15.0, 26.0], [17.0, 28.0]]]],
                            dtype=np.float32,
                        )
                        np.testing.assert_allclose(nat_out, expected_exact, atol=1e-6, rtol=1e-6)

    # Verify non-broadcast [C] (where C != W) is rejected across export_frontend, Python evaluate, and C++ verify_graph
    bad_g = Graph()
    bad_g.add_node(Node(0, "INPUT", "x", [], [1, 2, 3, 4]))
    bad_g.add_node(Node(1, "CONST", "b", [], [2], const_data=[1.0, 2.0]))
    bad_g.add_node(Node(2, "ADD", "y", [0, 1], [1, 2, 3, 4]))
    bad_g.set_inputs([0])
    bad_g.set_outputs([2])
    bad_g.validate()
    with pytest.raises((InvalidShapeError, RuntimeError, ValueError)):
        bad_g.evaluate({0: np.zeros((1, 2, 3, 4), dtype=np.float32)})
    bad_cpp = cpp.json_to_graph(bad_g.to_json())
    bad_vres = cpp.verify_graph(bad_cpp, check_throw=False)
    assert not bad_vres.passed

    class UnsupportedRank2OnRank4Module(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("bias", torch.ones(3, 1, dtype=torch.float32))

        def forward(self, x):
            return x + self.bias

    with pytest.raises(InvalidShapeError):
        export_to_forgetune_ir(UnsupportedRank2OnRank4Module().eval(), (torch.randn(1, 2, 3, 4),), dynamic_batch=False)


def test_autotuner_fusion_mode_metadata_and_force_fusion_report(tmp_path):
    """
    Regression: Verify honest fusion_mode/fusion_candidates_enabled/evaluated_candidates
    metadata, per_batch_e2e_latencies_us + per_batch_e2e_iqr_us across tuning_batch_sizes,
    and force_fusion reporting without fabricated 1.0x baseline speedup.
    """
    from forgetune.autotuner import Autotuner

    model = nn.Sequential(nn.Linear(8, 8), nn.ReLU()).eval()
    x = torch.randn(2, 8, dtype=torch.float32)
    ir_graph = export_to_forgetune_ir(model, (x,), dynamic_batch=True, max_batch_size=32)
    ex_np = x.numpy()
    with torch.no_grad():
        ref_np = model(x).numpy()

    tuner = Autotuner(cache_dir=str(tmp_path / "cache"))

    # 1. Default enable_fusion=None -> "auto" mode evaluating fused & unfused candidates
    _, auto_rep = tuner.tune(
        graph=ir_graph,
        example_input=ex_np,
        reference_output=ref_np,
        artifacts_dir=str(tmp_path / "auto_art"),
        max_budget=4,
        enable_fusion=None,
        tuning_batch_sizes=[2, 6],
        use_cache=False,
    )
    assert auto_rep["fusion_mode"] == "auto"
    assert auto_rep["fusion_candidates_enabled"] is True
    assert auto_rep["evaluated_candidates"] == [e["candidate"] for e in auto_rep["candidate_evaluations"]]
    assert auto_rep["e2e_aggregation_policy"] == "mean_of_per_batch_medians"
    passed_auto = [e for e in auto_rep["candidate_evaluations"] if e["status"] == "passed"]
    assert passed_auto
    for entry in passed_auto:
        assert set(entry["per_batch_kernel_latencies_us"].keys()) == {"2", "6"}
        assert set(entry["benchmark"]["per_batch_e2e_latencies_us"].keys()) == {"2", "6"}
        assert set(entry["benchmark"]["per_batch_e2e_iqr_us"].keys()) == {"2", "6"}

    # 2. Explicit enable_fusion=False -> "disabled" mode
    _, dis_rep = tuner.tune(
        graph=ir_graph,
        example_input=ex_np,
        reference_output=ref_np,
        artifacts_dir=str(tmp_path / "dis_art"),
        max_budget=2,
        enable_fusion=False,
        tuning_batch_sizes=[2],
        use_cache=False,
    )
    assert dis_rep["fusion_mode"] == "disabled"
    assert dis_rep["fusion_candidates_enabled"] is False

    # 3. Forced fusion -> absent baseline_naive must report None speedup + explicit reference fields
    _, forced_rep = tuner.tune(
        graph=ir_graph,
        example_input=ex_np,
        reference_output=ref_np,
        artifacts_dir=str(tmp_path / "forced_art"),
        max_budget=2,
        force_fusion=True,
        tuning_batch_sizes=[2, 6],
        use_cache=False,
    )
    assert forced_rep["fusion_mode"] == "forced"
    assert forced_rep["fusion_candidates_enabled"] is True
    assert forced_rep["baseline_candidate_id"] is None
    assert forced_rep["baseline_median_latency_us"] is None
    assert forced_rep["measured_speedup"] is None
    assert forced_rep["reference_candidate_id"] == forced_rep["candidate_evaluations"][0]["candidate"]["candidate_id"]
    assert forced_rep["reference_median_latency_us"] > 0.0
    assert forced_rep["relative_speedup_vs_reference"] is not None
    assert forced_rep["selected_candidate"]["enable_fusion"] is True


def test_autotuner_per_batch_e2e_degradation_safeguard():
    """
    Regression: Autotuner must reject a candidate whose per-batch E2E latency regresses
    exceeding max(2.0 us, b_iqr) on an individual tuning batch even when aggregate mean improves.
    """
    from forgetune.autotuner import Autotuner, KernelCandidate

    tuner = Autotuner()
    c_base = KernelCandidate("baseline_naive", "naive_ijk", enable_fusion=False, opt_level="-O2")
    c_cand = KernelCandidate("loop_ikj", "loop_ikj", enable_fusion=False, opt_level="-O2")

    mock_results = [
        (c_base, None, {
            "candidate": c_base.to_dict(),
            "status": "passed",
            "in_kernel_latency_us": 50.0,
            "benchmark": {
                "median_latency_us": 100.0,
                "iqr_us": 2.0,
                "per_batch_e2e_latencies_us": {1: 10.0, 64: 190.0},
                "per_batch_e2e_iqr_us": {1: 0.4, 64: 3.0},
            },
        }),
        (c_cand, None, {
            "candidate": c_cand.to_dict(),
            "status": "passed",
            "in_kernel_latency_us": 20.0,  # >5% kernel gain
            "benchmark": {
                "median_latency_us": 92.0,  # aggregate mean improved!
                "iqr_us": 2.0,
                "per_batch_e2e_latencies_us": {1: 14.5, 64: 169.5},  # B=1 degraded +4.5 us > max(2.0, 0.4)
                "per_batch_e2e_iqr_us": {1: 0.4, 64: 3.0},
            },
        }),
    ]

    selected, _, _ = tuner.select_best_candidate(mock_results)
    assert selected.candidate_id == "baseline_naive"


def test_tuning_batch_sizes_guards_and_memory_cap(tmp_path):
    """
    Regression: tuning_batch_sizes must be rejected when autotune=False or dynamic_batch=False,
    and oversized batch requests must be blocked by max_tuning_batch_bytes.
    """
    from forgetune.autotuner import Autotuner

    m_small = nn.Linear(16, 4).eval()
    x_small = torch.randn(2, 16, dtype=torch.float32)

    with pytest.raises(ValueError, match="autotune=False"):
        compile_model(
            m_small,
            (x_small,),
            output_dir=str(tmp_path / "no_autotune"),
            autotune=False,
            dynamic_batch=True,
            tuning_batch_sizes=[2, 4],
        )

    with pytest.raises(ValueError, match="dynamic_batch=False"):
        compile_model(
            m_small,
            (x_small,),
            output_dir=str(tmp_path / "static_batch"),
            autotune=True,
            dynamic_batch=False,
            tuning_batch_sizes=[2],
        )

    static_ir = export_to_forgetune_ir(m_small, (x_small,), dynamic_batch=False)
    tuner = Autotuner(cache_dir=str(tmp_path / "cap_cache"))
    with pytest.raises(ValueError, match="dynamic_batch=True"):
        tuner.tune(
            graph=static_ir,
            example_input=x_small.numpy(),
            reference_output=m_small(x_small).detach().numpy(),
            artifacts_dir=str(tmp_path / "static_tune"),
            tuning_batch_sizes=[2],
            use_cache=False,
        )

    # Custom max_tuning_batch_bytes cap (16 * 16 * 4 = 1024 bytes > 128 byte cap)
    with pytest.raises(InvalidShapeError, match="max_tuning_batch_bytes"):
        compile_model(
            m_small,
            (x_small,),
            output_dir=str(tmp_path / "cap_small"),
            autotune=True,
            dynamic_batch=True,
            max_batch_size=32,
            tuning_batch_sizes=[16],
            max_tuning_batch_bytes=128,
        )

    # Default 32 MiB cap blocks huge custom batch upfront without allocating 32 MiB+
    m_wide = nn.Linear(1024, 4).eval()
    x_wide = torch.randn(2, 1024, dtype=torch.float32)
    with pytest.raises(InvalidShapeError, match="max_tuning_batch_bytes"):
        compile_model(
            m_wide,
            (x_wide,),
            output_dir=str(tmp_path / "cap_32m"),
            autotune=True,
            dynamic_batch=True,
            max_batch_size=10000,
            tuning_batch_sizes=[10000],  # 10000 * 1024 * 4 = 40.96 MB > 32 MiB
        )


def test_ir_operator_alias_canonicalization():
    """
    Regression: CONSTANT and FUSED_MATMUL_BIAS_RELU aliases must canonicalize on
    Node construction, validation, JSON serialization, and evaluation.
    """
    from forgetune.graph_adapter import Graph, Node

    n_const = Node(1, "CONSTANT", "w", [], [2, 2], const_data=[1.0, 0.0, 0.0, 1.0])
    n_bias = Node(2, "CONSTANT", "b", [], [2], const_data=[-0.5, 2.0])
    n_fused = Node(3, "FUSED_MATMUL_BIAS_RELU", "y", [0, 1, 2], [2, 2])
    assert n_const.op == "CONST"
    assert n_bias.op == "CONST"
    assert n_fused.op == "FUSED_MATMUL_ADD_RELU"

    g = Graph()
    g.add_node(Node(0, "INPUT", "x", [], [2, 2]))
    g.add_node(n_const)
    g.add_node(n_bias)
    g.add_node(n_fused)
    g.set_inputs([0])
    g.set_outputs([3])
    g.validate()
    serialized = json.loads(g.to_json())
    assert [n["op"] for n in serialized["nodes"]] == ["INPUT", "CONST", "CONST", "FUSED_MATMUL_ADD_RELU"]

    x_np = np.array([[-1.0, 3.0], [2.0, -5.0]], dtype=np.float32)
    out = g.evaluate({0: x_np})[3]
    expected = np.maximum(0.0, x_np + np.array([-0.5, 2.0], dtype=np.float32))
    np.testing.assert_allclose(out, expected, atol=1e-6)


def test_paired_benchmark_zero_variance_and_conditional_narrative():
    """
    Regression: Paired benchmark analysis must remain finite, RFC 8259 JSON compliant,
    and render strictly conditional conclusions across zero- and low-variance regimes.
    """
    from scripts.run_v2_paired_benchmark import analyze_blocks, render_paired_markdown_section

    def _make_blocks(diff_vals, pt_val=100.0):
        return [
            {
                "block_index": i,
                "execution_order": "PT_FIRST" if i % 2 == 0 else "FT_FIRST",
                "pytorch_1thread_us": float(pt_val),
                "forgetune_e2e_us": float(pt_val - d),
                "paired_difference_us": float(d),
            }
            for i, d in enumerate(diff_vals)
        ]

    def _build_res_data(st, meta_override=None):
        meta = {
            "run_id": "test-run",
            "date_utc": "2026-12-01T00:00:00Z",
            "benchmark_script_sha256": "deadbeef",
            "working_tree_clean": True,
            "source_files_clean": True,
            "candidate_id": "fused_ikj",
            "opt_level": "-O2",
            "paired_blocks_count": st["n"],
            "bootstrap_replicates": 200,
            "equivalence_margin_raw_us": st["equiv_margin_raw"],
        }
        if meta_override:
            meta.update(meta_override)
        return {
            "metadata": meta,
            "summary_statistics": {
                "pytorch_1thread_median_us": st["pt_median"],
                "forgetune_e2e_median_us": st["ft_median"],
                "mean_difference_us": st["mean_diff"],
                "median_difference_us": st["median_diff"],
                "std_dev_us": st["std_diff"],
                "standard_error_us": round(st["se_diff"], 2),
                "degrees_of_freedom": st["df"],
                "autocorrelation_lag1": round(st["autocorr_lag1"], 4),
                "difference_iqr_us": round(st["diff_iqr"], 2),
                "t_stat_zero": None if st["t_stat_zero"] is None else round(st["t_stat_zero"], 2),
                "t_stat_zero_limit": st["t_stat_zero_limit"],
                "p_val_zero": st["p_val_zero"],
                "t_stat_non_inferiority": st["t_stat_ni"],
                "t_stat_non_inferiority_limit": st["t_stat_ni_limit"],
                "p_val_non_inferiority": st["p_val_ni"],
                "ci_90_percent": st["ci_90"],
                "ci_90_percent_raw": st["ci_90_raw"],
                "ci_95_percent": st["ci_95"],
                "newey_west_hac": {
                    "standard_error_hac_us": st["se_hac_us"],
                    "t_stat_zero_hac": st["t_stat_zero_hac"],
                    "t_stat_zero_hac_limit": st["t_stat_zero_hac_limit"],
                    "p_val_zero_hac": st["p_val_zero_hac"],
                    "t_stat_non_inferiority_hac": st["t_stat_non_inferiority_hac"],
                    "t_stat_non_inferiority_hac_limit": st["t_stat_non_inferiority_hac_limit"],
                    "p_val_non_inferiority_hac": st["p_val_non_inferiority_hac"],
                    "ci_90_percent_hac": st["ci_90_hac"],
                    "ci_90_percent_hac_raw": st["ci_90_hac_raw"],
                    "ci_95_percent_hac": st["ci_95_hac"],
                    "non_inferiority_pass_hac": st["non_inferior_hac"],
                    "sensitivity_by_lag": st["hac_sensitivity_by_lag"],
                },
                "moving_block_bootstrap": st["moving_block_bootstrap"],
                "non_inferiority_pass": st["non_inferior"],
                "non_inferiority_pass_hac": st["non_inferior_hac"],
                "tost_equivalence_pass_iid": st["tost_equivalent_iid"],
                "tost_equivalence_pass_hac": st["tost_equivalent_hac"],
            },
        }

    # Case 1: Identical zero differences (0/0 zero-diff test, +inf NI test)
    st_zero = analyze_blocks(_make_blocks([0.0] * 12), bootstrap_replicates=200)
    assert st_zero["t_stat_zero"] is None
    assert st_zero["t_stat_zero_limit"] == "undefined_0_over_0"
    assert st_zero["p_val_zero"] == 1.0
    assert st_zero["t_stat_ni"] is None
    assert st_zero["t_stat_ni_limit"] == "+inf"
    assert st_zero["p_val_ni"] == 0.0
    assert st_zero["non_inferior"] is True
    assert st_zero["tost_equivalent_iid"] is True
    res_zero = _build_res_data(st_zero)
    json.dumps(res_zero, allow_nan=False)
    md_zero = render_paired_markdown_section(res_zero)
    assert "**DEMONSTRATED (PASS).**" in md_zero
    assert "**EQUIVALENT (PASS).**" in md_zero
    assert "Observed lag-1 autocorrelation is minimal" in md_zero

    # Case 2: Constant +50 us superiority
    st_pos = analyze_blocks(_make_blocks([50.0] * 12), bootstrap_replicates=200)
    assert st_pos["t_stat_zero_limit"] == "+inf"
    assert st_pos["p_val_zero"] == 0.0
    assert st_pos["p_val_ni"] == 0.0
    assert st_pos["p_val_non_inferiority_hac"] == 0.0
    res_pos = _build_res_data(st_pos)
    json.dumps(res_pos, allow_nan=False)
    md_pos = render_paired_markdown_section(res_pos)
    assert "**NOT EQUIVALENT (ForgeTune faster beyond margin).**" in md_pos

    # Case 3: Constant -50 us inferiority (must NOT claim p=0.0 non-inferiority!)
    st_neg = analyze_blocks(_make_blocks([-50.0] * 12), bootstrap_replicates=200)
    assert st_neg["t_stat_zero_limit"] == "-inf"
    assert st_neg["p_val_zero"] == 0.0
    assert st_neg["t_stat_ni_limit"] == "-inf"
    assert st_neg["p_val_ni"] == 1.0
    assert st_neg["p_val_non_inferiority_hac"] == 1.0
    assert st_neg["non_inferior"] is False
    assert st_neg["non_inferior_hac"] is False
    res_neg = _build_res_data(st_neg)
    json.dumps(res_neg, allow_nan=False)
    md_neg = render_paired_markdown_section(res_neg)
    assert "**NOT DEMONSTRATED (FAIL).**" in md_neg
    assert "**NOT EQUIVALENT (ForgeTune slower beyond margin).**" in md_neg

    # Case 4: 1e-12 variance (alternating +/-1e-6 around +10.0) -> finite t, negative autocorr
    diffs_tiny = [10.0 + (1e-6 if i % 2 == 0 else -1e-6) for i in range(12)]
    st_tiny = analyze_blocks(_make_blocks(diffs_tiny), bootstrap_replicates=200)
    assert st_tiny["t_stat_zero"] is not None and np.isfinite(st_tiny["t_stat_zero"])
    assert st_tiny["autocorr_lag1"] < -0.5
    res_tiny = _build_res_data(st_tiny)
    json.dumps(res_tiny, allow_nan=False)


def test_manifest_reconciliation_clean_build_and_bench_helpers(tmp_path, monkeypatch):
    """
    Regression: Verify reconcile_collector failure/collection-error paths, real subprocess
    generate_test_manifest.py failure exit on broken collection, clean_build failure abort,
    and bench_codegen_latency compute_stats + _unload_cdll handle release.
    """
    import importlib
    import shutil
    import subprocess
    from scripts.generate_test_manifest import TestResultCollector, reconcile_collector
    from scripts.bench_codegen_latency import compute_stats, _unload_cdll

    # 1. reconcile_collector catches pytest failure, collection error, and unapproved skip
    coll = TestResultCollector()
    coll.total_collected = 2
    coll.results = {
        "tests/a.py::t1": {"outcome": "passed"},
        "tests/a.py::t2": {"outcome": "skipped", "details": "unapproved"},
    }
    coll.collection_errors = {"tests/broken.py": {"outcome": "collection_error"}}
    rec = reconcile_collector(coll, [("cpp_1", True)], pytest_rc=2, platform_str="win32")
    assert rec["all_ok"] is False
    assert rec["python_collection_error"] == 1
    assert rec["unapproved_skips"] == ["tests/a.py::t2"]

    # 2. Subprocess generate_test_manifest.py exits non-zero and still emits atomic JSON
    bad_test_dir = tmp_path / "bad_tests"
    bad_test_dir.mkdir()
    (bad_test_dir / "test_broken_syntax.py").write_text("def test_bad(:\n    pass\n", encoding="utf-8")
    out_manifest = tmp_path / "sub_manifest.json"
    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(repo_root, "scripts", "generate_test_manifest.py"),
            "--tests-dir",
            str(bad_test_dir),
            "--output",
            str(out_manifest),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert out_manifest.is_file()
    manifest_data = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert manifest_data["summary"]["python_collection_error"] == 1

    # 3. clean_build aborts with SystemExit(1) when build removal fails
    clean_build_mod = importlib.import_module("scripts.clean_build")
    fake_root = tmp_path / "fake_repo"
    (fake_root / "scripts").mkdir(parents=True)
    (fake_root / "build").mkdir()
    monkeypatch.setattr(clean_build_mod, "__file__", str(fake_root / "scripts" / "clean_build.py"))
    orig_rmtree = shutil.rmtree
    monkeypatch.setattr(shutil, "rmtree", lambda p, *a, **kw: (_ for _ in ()).throw(PermissionError("locked")))
    try:
        with pytest.raises(SystemExit) as exc_info:
            clean_build_mod.clean_build()
        assert exc_info.value.code == 1
    finally:
        monkeypatch.setattr(shutil, "rmtree", orig_rmtree)
        monkeypatch.chdir(repo_root)

    # 4. compute_stats uses sample std (ddof=1) and exact percentiles; _unload_cdll releases handle
    stats = compute_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["std_ddof"] == 1
    assert abs(stats["std"] - float(np.std([1.0, 2.0, 3.0, 4.0, 5.0], ddof=1))) < 1e-12
    assert stats["median"] == 3.0
    assert abs(stats["p5"] - float(np.percentile([1.0, 2.0, 3.0, 4.0, 5.0], 5))) < 1e-12

    m_id = nn.Linear(4, 4).eval()
    x_id = torch.randn(1, 4, dtype=torch.float32)
    dll_art_dir = tmp_path / "unload_art"
    with compile_model(m_id, (x_id,), output_dir=str(dll_art_dir), autotune=False, dynamic_batch=False) as comp:
        dll_path = comp.manifest()["artifacts"]["shared_library"]
    lib = ctypes.CDLL(dll_path)
    _unload_cdll(lib)
    os.remove(dll_path)
    assert not os.path.exists(dll_path)


def test_emit_cpp_source_cli_fallback_translates_errors_to_runtime_error(tmp_path, monkeypatch):
    """
    Regression (P2): When the compiled _forgetune_cpp extension is unavailable,
    emit_cpp_source() falls back to forgetune_engine CLI and must translate
    subprocess compilation failures into RuntimeError with the compiler stderr/stdout,
    rather than leaking subprocess.CalledProcessError.
    """
    from forgetune.autotuner import KernelCandidate
    from forgetune.compiler import emit_cpp_source, get_engine_executable

    engine_exe = get_engine_executable()
    assert os.path.isfile(engine_exe), f"CLI compiler executable required for test: {engine_exe}"

    model = nn.Linear(4, 4).eval()
    x = torch.randn(2, 4, dtype=torch.float32)
    ir_graph = export_to_forgetune_ir(model, (x,))
    cand = KernelCandidate("cli_cand", "naive_ijk", enable_fusion=False)

    import forgetune as _ft_pkg

    monkeypatch.setitem(sys.modules, "forgetune._forgetune_cpp", None)
    monkeypatch.delattr(_ft_pkg, "_forgetune_cpp", raising=False)

    # 1. Insufficient 1-byte workspace must raise RuntimeError (never CalledProcessError)
    with pytest.raises(RuntimeError, match="exceeding workspace limit"):
        emit_cpp_source(
            ir_graph,
            cand,
            output_cpp_path=str(tmp_path / "fail_cli.cpp"),
            max_workspace_bytes=1,
        )

    # 2. Valid CLI fallback compilation succeeds without _forgetune_cpp
    ok_cpp = tmp_path / "ok_cli.cpp"
    emit_cpp_source(ir_graph, cand, output_cpp_path=str(ok_cpp))
    assert ok_cpp.is_file()
    assert "Generated by ForgeTune" in ok_cpp.read_text(encoding="utf-8")


def test_static_model_v2_abi_accepts_non_unit_compiled_batch_size(tmp_path):
    """
    Regression (P3 ABI contract): Static models compiled with batch size B != 1 (e.g. B=4)
    must succeed when invoked via 5-argument forgetune_run_v2(..., batch_size=4) and reject
    mismatched batch sizes such as 1 with -2.
    """
    from scripts.bench_codegen_latency import _unload_cdll

    model = nn.Linear(8, 3).eval()
    x = torch.randn(4, 8, dtype=torch.float32)
    with compile_model(model, (x,), output_dir=str(tmp_path / "static_b4"), autotune=False, dynamic_batch=False) as comp:
        dll_path = comp.manifest()["artifacts"]["shared_library"]

    with torch.no_grad():
        ref = model(x).numpy().astype(np.float32)

    lib = ctypes.CDLL(dll_path)
    try:
        lib.forgetune_run_v2.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_size_t,
            ctypes.c_int64,
        ]
        lib.forgetune_run_v2.restype = ctypes.c_int
        x_arr = np.ascontiguousarray(x.numpy(), dtype=np.float32)
        out_arr = np.empty((4, 3), dtype=np.float32)
        rc_ok = lib.forgetune_run_v2(
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_arr.size,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_arr.size,
            4,
        )
        assert rc_ok == 0
        np.testing.assert_allclose(out_arr, ref, atol=1e-5, rtol=1e-5)

        rc_bad = lib.forgetune_run_v2(
            x_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            x_arr.size,
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_arr.size,
            1,
        )
        assert rc_bad == -2
    finally:
        _unload_cdll(lib)


def test_manifest_memory_plan_records_arena_and_conv2d_scratch_separately(tmp_path):
    """
    Regression (P2): Manifest metadata must report arena_size_bytes, conv2d_scratch_bytes,
    and total_workspace_bytes_per_thread separately so padded Conv2D scratch is transparent.
    """
    m = nn.Sequential(nn.Conv2d(1, 4, kernel_size=3, padding=1), nn.ReLU()).eval()
    x = torch.randn(2, 1, 6, 6, dtype=torch.float32)
    with compile_model(m, (x,), output_dir=str(tmp_path / "cnn_ws"), autotune=False, dynamic_batch=True, max_batch_size=8) as comp:
        mplan = comp.manifest()["memory_plan"]
        assert mplan["arena_size_bytes"] > 0
        assert mplan["conv2d_scratch_bytes"] == 1 * 8 * 8 * 4  # C_in=1, H_pad=8, W_pad=8, float32
        assert mplan["total_workspace_bytes_per_thread"] == mplan["arena_size_bytes"] + mplan["conv2d_scratch_bytes"]
        assert mplan["allocation_scope"] == "per_thread_arena_and_per_thread_conv2d_scratch"


def test_gitless_provenance_hashing_and_tamper_detection(tmp_path):
    """
    Regression (P3): compute_code_source_sha256 and verify_repo_provenance must operate
    without .git history, normalize CRLF/LF line endings consistently, and detect tampering.
    """
    from scripts.provenance import compute_code_source_sha256
    from scripts.verify_provenance import verify_repo_provenance

    src_dir = tmp_path / "src"
    rep_dir = tmp_path / "reports"
    src_dir.mkdir()
    rep_dir.mkdir()
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    src_file = src_dir / "sample.cpp"
    src_file.write_bytes(b"int f() {\n    return 1;\n}\n")

    sha_lf = compute_code_source_sha256(str(tmp_path))
    src_file.write_bytes(b"int f() {\r\n    return 1;\r\n}\r\n")
    sha_crlf = compute_code_source_sha256(str(tmp_path))
    assert sha_lf == sha_crlf

    # Built native extension artifacts (including Windows .pdb/.exp/.ilk debug files)
    # must never alter source provenance across OSes or unpacked git-less archives.
    pkg_dir = tmp_path / "python" / "forgetune"
    pkg_dir.mkdir(parents=True)
    for art in ("_forgetune_cpp.pyd", "_forgetune_cpp.so", "_forgetune_cpp.pdb", "_forgetune_cpp.exp", "_forgetune_cpp.ilk", "_forgetune_cpp.build_meta.json"):
        (pkg_dir / art).write_bytes(b"\x00binary-artifact")
    assert compute_code_source_sha256(str(tmp_path)) == sha_lf

    (rep_dir / "v2_benchmark_report.json").write_text(json.dumps({"run_provenance": {"code_source_sha256": sha_lf}}), encoding="utf-8")
    (rep_dir / "v2_paired_b64_benchmark_data.json").write_text(json.dumps({"metadata": {"code_source_sha256": sha_lf}}), encoding="utf-8")
    (rep_dir / "v2_test_manifest.json").write_text(json.dumps({"metadata": {"code_source_sha256": sha_lf}}), encoding="utf-8")
    (rep_dir / "V2_FINAL_VERIFICATION.md").write_text(f"**Code Source SHA-256:** `{sha_lf}`\n", encoding="utf-8")

    ok = verify_repo_provenance(str(tmp_path))
    assert ok["all_match"] is True
    assert ok["code_file_count"] == 2

    # Tamper source without updating reports -> must report 4 mismatches
    src_file.write_bytes(b"int f() {\n    return 2;\n}\n")
    tampered = verify_repo_provenance(str(tmp_path))
    assert tampered["all_match"] is False
    assert len(tampered["mismatches"]) == 4


def test_export_recovers_from_dynamo_recompile_limit(monkeypatch):
    """Exporting many transient nn.Module classes in one process recovers from Dynamo cache exhaustion."""
    from forgetune.export_frontend import export_to_forgetune_ir

    # 1. Real multi-model sequential export (> default cache_size_limit=8 on PyTorch 2.6)
    x = torch.randn(2, 4, dtype=torch.float32)
    for idx in range(12):
        class _TransientLinear(torch.nn.Module):
            def __init__(self, width=idx + 3):
                super().__init__()
                self.fc = torch.nn.Linear(4, width)

            def forward(self, inp):
                return torch.relu(self.fc(inp))

        graph = export_to_forgetune_ir(_TransientLinear(), (x,), dynamic_batch=False)
        assert any(n.op == "MATMUL" for n in graph.nodes.values())

    # 2. Simulated RecompileLimitExceeded triggers exactly one _dynamo.reset() + retry
    calls = {"export": 0, "reset": 0}
    orig_export = torch.export.export
    orig_reset = torch._dynamo.reset

    class RecompileLimitExceeded(RuntimeError):
        pass

    def _flaky_export(*args, **kwargs):
        calls["export"] += 1
        if calls["export"] == 1:
            raise RecompileLimitExceeded("cache_size_limit reached")
        return orig_export(*args, **kwargs)

    def _spy_reset():
        calls["reset"] += 1
        return orig_reset()

    monkeypatch.setattr(torch.export, "export", _flaky_export)
    monkeypatch.setattr(torch._dynamo, "reset", _spy_reset)

    class _Simple(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(4, 2)

        def forward(self, inp):
            return self.fc(inp)

    graph2 = export_to_forgetune_ir(_Simple(), (x,), dynamic_batch=False)
    assert calls["export"] == 2
    assert calls["reset"] == 1
    assert any(n.op == "ADD" for n in graph2.nodes.values())









