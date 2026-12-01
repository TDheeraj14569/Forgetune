"""
Generates the authoritative ForgeTune v2.0 Test Manifest (reports/v2_test_manifest.json).
Executes all collected Python tests + 13 native C++ tests and captures:
- Exact test nodeid
- Execution outcome (PASSED, BLOCKED/FAILED, ERROR, COLLECTION_ERROR)
- Error exception class and diagnostic message
- Grouping by directory and module
- Environment, Git commit, branch, and clean-tree metadata
"""

import os
import sys
import json
import time
import subprocess
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from provenance import compute_code_source_sha256

class TestResultCollector:
    def __init__(self):
        self.results = {}
        self.collection_errors = {}
        self.total_collected = 0

    def pytest_collection_finish(self, session):
        self.total_collected = len(session.items)

    def pytest_collectreport(self, report):
        if report.failed:
            exc_repr = str(report.longrepr)
            self.collection_errors[report.nodeid or f"collection_error_{len(self.collection_errors)}"] = {
                "outcome": "collection_error",
                "exception_type": "CollectionError",
                "details": exc_repr.splitlines()[-1] if exc_repr else "Failed to collect test file"
            }

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.results[report.nodeid] = {
                "outcome": "skipped",
                "details": str(report.longrepr) if report.longrepr else "Skipped"
            }
        elif report.when == "call":
            if report.passed:
                self.results[report.nodeid] = {"outcome": "passed"}
            elif report.failed:
                exc_repr = str(report.longrepr) if report.longrepr else ""
                exc_type = "UnknownError"
                if hasattr(report.longrepr, "reprcrash") and report.longrepr.reprcrash:
                    crash_msg = str(report.longrepr.reprcrash.message or "")
                    if ":" in crash_msg:
                        first = crash_msg.split(":", 1)[0].strip()
                        if first and " " not in first:
                            exc_type = first
                if exc_type == "UnknownError" and exc_repr:
                    for line in reversed(exc_repr.splitlines()):
                        line = line.strip()
                        if ":" in line and not line.startswith("E "):
                            token = line.split(":", 1)[0].strip()
                            if token.endswith("Error") or token.endswith("Exception"):
                                exc_type = token
                                break
                        elif line.startswith("E ") and ":" in line:
                            token = line[2:].split(":", 1)[0].strip()
                            if token.endswith("Error") or token.endswith("Exception"):
                                exc_type = token
                                break

                if "4551" in exc_repr or "ERROR_APP_CONTROL_BLOCKED" in exc_repr:
                    exc_type = "WinError 4551 (Windows Smart App Control Block)"

                self.results[report.nodeid] = {
                    "outcome": "failed",
                    "exception_type": exc_type,
                    "details": exc_repr.splitlines()[-1] if exc_repr else ""
                }
        elif report.when in ("setup", "teardown") and report.failed:
            exc_repr = str(report.longrepr) if report.longrepr else ""
            exc_type = "SetupError" if report.when == "setup" else "TeardownError"
            if "4551" in exc_repr or "ERROR_APP_CONTROL_BLOCKED" in exc_repr:
                exc_type = "WinError 4551 (Windows Smart App Control Block)"
            self.results[report.nodeid] = {
                "outcome": "error",
                "phase": report.when,
                "exception_type": exc_type,
                "details": exc_repr.splitlines()[-1] if exc_repr else ""
            }

def reconcile_collector(collector: TestResultCollector, cpp_results: list, pytest_rc: int, platform_str: str = None) -> dict:
    """Reconciles collected/executed pytest and native C++ test counts cleanly."""
    if platform_str is None:
        platform_str = sys.platform

    executed_py_tests = sum(1 for r in collector.results.values() if r["outcome"] in ("passed", "failed", "error"))
    total_py_collected = collector.total_collected
    passed_py = sum(1 for r in collector.results.values() if r["outcome"] == "passed")
    skipped_py = sum(1 for r in collector.results.values() if r["outcome"] == "skipped")
    failed_py = sum(1 for r in collector.results.values() if r["outcome"] == "failed")
    error_py = sum(1 for r in collector.results.values() if r["outcome"] == "error")
    coll_err_py = len(collector.collection_errors)

    assert total_py_collected == (passed_py + skipped_py + failed_py + error_py), \
        f"Manifest test accounting mismatch: collected {total_py_collected} != passed ({passed_py}) + skipped ({skipped_py}) + failed ({failed_py}) + error ({error_py})"

    cpp_tests_count = len(cpp_results)
    cpp_passed_count = sum(1 for _, passed in cpp_results if passed)
    cpp_res = 0 if cpp_passed_count == cpp_tests_count else 1

    APPROVED_LINUX_SKIP_NODE = "tests/correctness/test_audit_regressions.py::test_regression_locked_dll_raises_informative_compilation_error"
    allowed_skips = {APPROVED_LINUX_SKIP_NODE} if platform_str != "win32" else set()
    unapproved_skips = [
        nid for nid, r in collector.results.items()
        if r.get("outcome") == "skipped" and not any(nid.replace("\\", "/").strip() == allowed or nid.replace("\\", "/").strip().endswith(allowed) for allowed in allowed_skips)
    ]

    return {
        "total_python_tests_collected": total_py_collected,
        "total_python_tests_executed": executed_py_tests,
        "python_passed": passed_py,
        "python_skipped": skipped_py,
        "python_failed": failed_py,
        "python_error": error_py,
        "python_collection_error": coll_err_py,
        "native_cpp_tests": cpp_tests_count,
        "native_cpp_passed": cpp_passed_count,
        "total_tests_available": total_py_collected + cpp_tests_count,
        "total_passing": passed_py + cpp_passed_count,
        "total_blocked_by_sac": sum(1 for r in collector.results.values() if "WinError 4551" in str(r.get("exception_type", "")) or "4551" in str(r.get("details", ""))),
        "pytest_return_code": int(pytest_rc),
        "cpp_return_code": cpp_res,
        "unapproved_skips": unapproved_skips,
        "all_ok": (
            pytest_rc == 0 and cpp_res == 0 and coll_err_py == 0
            and error_py == 0 and failed_py == 0 and len(unapproved_skips) == 0
        ),
    }


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Generate authoritative ForgeTune test manifest JSON")
    parser.add_argument("--tests-dir", default="tests/", help="Pytest target path (default: tests/)")
    parser.add_argument("--output", default="reports/v2_test_manifest.json", help="Output JSON manifest path")
    cli_args = parser.parse_args(argv)

    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.chdir(root_dir)

    collector = TestResultCollector()
    print("Running Pytest suite to generate authoritative manifest...")
    pytest_rc = pytest.main([cli_args.tests_dir, "-q", "--tb=line"], plugins=[collector])

    # Run native C++ test suite dynamically in-process if test hooks are enabled,
    # otherwise invoke the standalone native test suite binary with --json.
    from forgetune import _forgetune_cpp as cpp
    from forgetune.manifest import write_atomic_json
    if getattr(cpp, "HAS_TEST_HOOKS", False) and hasattr(cpp, "run_cpp_test_suite_detailed"):
        cpp_results = cpp.run_cpp_test_suite_detailed()
    else:
        exe_name = "forgetune_test_suite.exe" if sys.platform == "win32" else "forgetune_test_suite"
        exe_path = os.path.join(root_dir, "bin", exe_name)
        if not os.path.isfile(exe_path):
            raise RuntimeError(f"Native C++ test suite binary not found at '{exe_path}'. Run scripts/build_native.py first.")
        proc_cpp = subprocess.run([exe_path, "--json"], capture_output=True, text=True)
        if proc_cpp.returncode != 0:
            raise RuntimeError(f"Native C++ test suite exited with code {proc_cpp.returncode}: {proc_cpp.stderr or proc_cpp.stdout}")
        raw_cpp = json.loads(proc_cpp.stdout)
        cpp_results = [(item["name"], item.get("status") == "passed") for item in raw_cpp]
    cpp_test_cases = [
        {"name": name, "status": "passed" if passed else "failed"}
        for name, passed in cpp_results
    ]

    reconciled = reconcile_collector(collector, cpp_results, pytest_rc, sys.platform)
    total_py_collected = reconciled["total_python_tests_collected"]
    cpp_tests_count = reconciled["native_cpp_tests"]

    git_sha = "unknown"
    git_branch = "unknown"
    git_clean = False
    source_clean = True
    dirty_files = []
    generated_report_files = {
        "reports/v2_test_manifest.json",
        "reports/v2_paired_b64_benchmark_data.json",
        "reports/v2_benchmark_report.json",
        "reports/v2_codegen_latency_breakdown.json",
        "reports/V2_BENCHMARK_REPORT.md",
        "reports/V2_FINAL_VERIFICATION.md",
        "reports/V2_MEMORY_REPORT.md",
        "reports/V2_FINAL_CLOSURE_AUDIT.md",
        "reports/V2_REQUIREMENTS_MATRIX.md",
        "reports/junit_report.xml",
        "reports/junit_linux.xml",
    }
    try:
        r_sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        if r_sha.returncode == 0:
            git_sha = r_sha.stdout.strip()
        r_br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True)
        if r_br.returncode == 0:
            git_branch = r_br.stdout.strip()
        r_st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        if r_st.returncode == 0:
            for line in r_st.stdout.splitlines():
                line = line.strip()
                if line:
                    parts = line.split(maxsplit=1)
                    if len(parts) == 2:
                        fn = parts[1].replace("\\", "/")
                        dirty_files.append(fn)
                        if fn not in generated_report_files and not any(fn.startswith(p) for p in ("build/", ".pytest_cache/", ".venv/", "bin/")):
                            source_clean = False
            git_clean = (len(dirty_files) == 0)
    except Exception:
        pass

    summary_dict = {
        k: reconciled[k]
        for k in (
            "total_python_tests_collected",
            "total_python_tests_executed",
            "python_passed",
            "python_skipped",
            "python_failed",
            "python_error",
            "python_collection_error",
            "native_cpp_tests",
            "native_cpp_passed",
            "total_tests_available",
            "total_passing",
            "total_blocked_by_sac",
            "pytest_return_code",
        )
    }

    manifest = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "os_platform": sys.platform,
            "python_version": sys.version,
            "git_commit": git_sha,
            "git_branch": git_branch,
            "code_source_sha256": compute_code_source_sha256(root_dir),
            "working_tree_clean": git_clean,
            "source_files_clean": source_clean,
            "dirty_files": dirty_files,
            "harness_description": f"ForgeTune Authoritative Test Manifest ({total_py_collected} collected pytest items + {cpp_tests_count} native C++ unit tests)"
        },
        "summary": summary_dict,
        "native_cpp_test_cases": cpp_test_cases,
        "python_tests": {**collector.collection_errors, **collector.results}
    }

    out_dir = os.path.dirname(os.path.abspath(cli_args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    manifest_path = cli_args.output
    write_atomic_json(manifest_path, manifest)

    print("\n=======================================================")
    print(" AUTHORITATIVE TEST MANIFEST GENERATION SUMMARY")
    print("=======================================================")
    print(f" Python Tests Collected:   {manifest['summary']['total_python_tests_collected']}")
    print(f"   - Passed:               {manifest['summary']['python_passed']}")
    print(f"   - Skipped:              {manifest['summary']['python_skipped']}")
    print(f"   - Failed:               {manifest['summary']['python_failed']}")
    print(f"   - Error:                {manifest['summary']['python_error']}")
    print(f" Native C++ Tests:         {manifest['summary']['native_cpp_tests']}")
    print(f"   - Passed:               {manifest['summary']['native_cpp_passed']}")
    print(f" Total Tests:              {manifest['summary']['total_tests_available']}")
    print(f" Total Passing:            {manifest['summary']['total_passing']}")
    print(f" Total Blocked by SAC:     {manifest['summary']['total_blocked_by_sac']}")
    print(f" Pytest Return Code:       {manifest['summary']['pytest_return_code']}")
    print(f" Saved to:                 {manifest_path}")

    unapproved_skips = reconciled["unapproved_skips"]
    if unapproved_skips:
        print(f"[-] Unapproved test skips detected ({len(unapproved_skips)}):")
        for s in unapproved_skips:
            print(f"    - {s}")

    if not reconciled["all_ok"]:
        print(f"[-] Test manifest generation completed with errors/failures/unapproved skips (pytest_rc={pytest_rc}, cpp_res={reconciled['cpp_return_code']})")
        sys.exit(int(pytest_rc) if pytest_rc != 0 else 1)

if __name__ == "__main__":
    main()
