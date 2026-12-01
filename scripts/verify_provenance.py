"""
Verifies that all benchmark, test-manifest, and verification artifacts in reports/
match the exact code_source_sha256 recomputed from the current directory tree
(works both inside Git clones and inside unpacked .git-less release ZIP bundles).
"""

import json
import os
import re
import sys

sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from provenance import compute_code_source_sha256, iter_code_source_files


def verify_repo_provenance(root_dir: str = ".") -> dict:
    root_abs = os.path.abspath(root_dir)
    actual_sha = compute_code_source_sha256(root_abs)
    file_count = len(iter_code_source_files(root_abs))
    checks = {}
    mismatches = []

    def _check(name: str, recorded: str) -> None:
        matched = (recorded == actual_sha)
        checks[name] = {"recorded": recorded, "matches": matched}
        if not matched:
            mismatches.append(f"{name}: recorded={recorded!r} != actual={actual_sha!r}")

    bm_json = os.path.join(root_abs, "reports", "v2_benchmark_report.json")
    if os.path.isfile(bm_json):
        data = json.load(open(bm_json, "r", encoding="utf-8"))
        _check("v2_benchmark_report.json", data.get("run_provenance", {}).get("code_source_sha256", "missing"))
    else:
        mismatches.append("v2_benchmark_report.json: missing")

    paired_json = os.path.join(root_abs, "reports", "v2_paired_b64_benchmark_data.json")
    if os.path.isfile(paired_json):
        data = json.load(open(paired_json, "r", encoding="utf-8"))
        _check("v2_paired_b64_benchmark_data.json", data.get("metadata", {}).get("code_source_sha256", "missing"))
    else:
        mismatches.append("v2_paired_b64_benchmark_data.json: missing")

    manifest_json = os.path.join(root_abs, "reports", "v2_test_manifest.json")
    if os.path.isfile(manifest_json):
        data = json.load(open(manifest_json, "r", encoding="utf-8"))
        _check("v2_test_manifest.json", data.get("metadata", {}).get("code_source_sha256", "missing"))
    else:
        mismatches.append("v2_test_manifest.json: missing")

    ver_md = os.path.join(root_abs, "reports", "V2_FINAL_VERIFICATION.md")
    if os.path.isfile(ver_md):
        txt = open(ver_md, "r", encoding="utf-8").read()
        m = re.search(r"\*\*Code Source SHA-256:\*\*\s*`([0-9a-fA-F]{64})`", txt)
        _check("V2_FINAL_VERIFICATION.md", m.group(1) if m else "missing")
    else:
        mismatches.append("V2_FINAL_VERIFICATION.md: missing")

    return {
        "code_source_sha256": actual_sha,
        "code_file_count": file_count,
        "checks": checks,
        "mismatches": mismatches,
        "all_match": (len(mismatches) == 0 and len(checks) == 4),
    }


def main() -> int:
    root_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    res = verify_repo_provenance(root_dir)
    print("=================================================================")
    print(" ForgeTune v2.0 Reproducible Source-Tree Provenance Verification")
    print("=================================================================")
    print(f"Code Files Hashed:  {res['code_file_count']}")
    print(f"Code Source SHA256: {res['code_source_sha256']}")
    for name, info in res["checks"].items():
        status = "MATCH" if info["matches"] else "MISMATCH"
        print(f"  [{status:8s}] {name}: {info['recorded']}")
    if not res["all_match"]:
        print("\nPROVENANCE MISMATCHES DETECTED:")
        for err in res["mismatches"]:
            print(f"  - {err}")
        return 1
    print("\nALL ARTIFACT REPORTS MATCH EXACT CODE SOURCE SHA-256!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
