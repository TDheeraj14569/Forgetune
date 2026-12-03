# ForgeTune v2.0 Build & Testing Guide

This guide describes how to build, run tests, and execute verification suites for ForgeTune v2.0.

---

## 1. Environment & Prerequisites

- **Operating System:** Windows 10/11 (x86_64) or Linux (Ubuntu 22.04+, x86_64)
- **Python Support & CI Verification Scope:**
  - **Python 3.12:** Full test suite (pytest items + 13 native C++ tests), CMake release build verification (`FORGETUNE_BUILD_TEST_HOOKS=OFF`), and three-round master verification protocol (tested with Python 3.12.14).
  - **Python 3.11:** Full test suite (`python -m pytest -v tests/`) and native C++ compatibility verification in Linux CI.
  - **Minimum Dependencies:** Tested in Linux CI (`verify-min-deps`) against exact `pyproject.toml` floor constraints (`torch==2.6.0+cpu`, `numpy==2.0.2`, `scipy==1.14.1`, `pybind11==2.13.6`, `ziglang==0.14.1`, `setuptools==77.0.3`, `pytest==8.3.4`).
- **PyTorch:** PyTorch >= 2.6.0 (verified across 2.6.0+cpu, 2.14.1+cpu, and 2.15.0+cpu)
- **Native Toolchain:**
  - Zig C++ toolchain (`ziglang` package, Zig 0.16.0 targeting `x86_64-windows-gnu` or `x86_64-linux-gnu`)
  - Pure CMake 3.20+ with host compiler (Clang/GCC/MSVC) and CTest (verified in Linux CI)
- **Key Python Packages:** `torch`, `numpy`, `pytest`, `pybind11`, `ziglang`, `scipy`

---

## 2. Setting Up the Environment

```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\activate

# Install dependencies
pip install torch numpy pytest pybind11 ziglang
```

---

## 3. Building Compiler Binaries and Extensions

ForgeTune builds all native components cleanly using the cross-platform native build script:

```bash
# Compile release extension (_forgetune_cpp without test hooks), engine CLI, and standalone test suite with -Wall -Wextra
python scripts/build_native.py

# Optional development build embedding in-process C++ test hooks into _forgetune_cpp:
# python scripts/build_native.py --with-test-hooks
```
This automatically compiles:
- `python/forgetune/_forgetune_cpp.pyd` (Windows) / `_forgetune_cpp.so` (Linux)
- `bin/forgetune_engine` and `bin/forgetune_engine.exe`
- `bin/forgetune_test_suite` and `bin/forgetune_test_suite.exe`

---

## 4. Running Tests

### 4.1 Native C++ Test Suite (13 Tests)
```bash
./bin/forgetune_test_suite      # Linux
# or .\bin\forgetune_test_suite.exe on Windows
```

### 4.2 Full Python Test Suite (325 Tests)
```bash
python -m pytest -v tests/
```
Note: By default, `scripts/build_native.py` compiles `_forgetune_cpp` in release mode without embedded test hooks (`HAS_TEST_HOOKS=False`), and `pytest` automatically validates the standalone `bin/forgetune_test_suite` binary with `--json`. Passing `--with-test-hooks` builds the optional in-process test bridge into `_forgetune_cpp`.

### 4.3 Git-less Source Provenance Check
```bash
python scripts/verify_provenance.py
```

### 4.3 Focused Acceptance Suites
```bash
# Run v2 model acceptance tests
python -m pytest -v tests/acceptance/test_v2_models_acceptance.py

# Run adversarial boundary and dual ABI tests
python -m pytest -v tests/acceptance/test_v2_adversarial_boundary.py

# Run dynamic codegen runtime tests
python -m pytest -v tests/unit/test_v2_codegen_runtime.py
```

---

## 5. Master Verification Rounds

To execute the three complete verification rounds and produce all audit reports:

```powershell
$env:PYTHONPATH='python;.'
python scripts/v2_verify_all.py
```
This script runs:
- **Round 1:** Clean build from scratch, runs C++ suite, runs full PyTest suite, executes Models A, B, and C.
- **Round 2:** Runs adversarial boundary suite, acceptance models suite, benchmarks, and memory report.
- **Round 3:** Fresh clean rebuild and dual-compilation bitwise reproducibility check.
- Generates `reports/V2_FINAL_VERIFICATION.md`.
