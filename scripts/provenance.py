"""
Deterministic, git-less source-tree provenance hashing for ForgeTune v2.0.
Computes an OS-independent SHA-256 over all source, header, build, test, script,
and CI workflow files so benchmark and verification provenance can be verified
directly from unpacked release archives without .git history.
"""

import glob
import hashlib
import os
from typing import List


CODE_DIRS = (".github", "examples", "include", "python", "scripts", "src", "tests")
CODE_ROOT_EXACT = ("CMakeLists.txt", "pyproject.toml", "setup.py")
EXCLUDED_DIR_NAMES = {"__pycache__", ".git", ".pytest_cache", ".venv", "bin", "build"}
EXCLUDED_SUFFIXES = (
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".exe", ".o", ".obj", ".a", ".lib",
    ".pdb", ".exp", ".ilk", ".idb", ".zip", ".build_meta.json",
)


def iter_code_source_files(root_dir: str) -> List[str]:
    """Returns sorted POSIX-normalized paths of all canonical source/build/test/CI files."""
    root_abs = os.path.abspath(root_dir)
    selected = set()

    for fname in CODE_ROOT_EXACT:
        if os.path.isfile(os.path.join(root_abs, fname)):
            selected.add(fname)

    for req_path in glob.glob(os.path.join(root_abs, "requirements*.txt")):
        if os.path.isfile(req_path):
            selected.add(os.path.basename(req_path))

    for sub in CODE_DIRS:
        sub_abs = os.path.join(root_abs, sub)
        if not os.path.isdir(sub_abs):
            continue
        for cur_root, dirs, files in os.walk(sub_abs):
            dirs[:] = sorted(
                d for d in dirs
                if d not in EXCLUDED_DIR_NAMES and not d.endswith((".egg-info", ".dSYM"))
            )
            for fn in sorted(files):
                if fn.endswith(EXCLUDED_SUFFIXES):
                    continue
                full_p = os.path.join(cur_root, fn)
                if not os.path.isfile(full_p):
                    continue
                rel_norm = os.path.relpath(full_p, root_abs).replace("\\", "/")
                selected.add(rel_norm)

    return sorted(selected)


def compute_code_source_sha256(root_dir: str = ".") -> str:
    """Computes OS-independent SHA-256 across canonical source/build/test/CI files.

    Line endings in non-binary text files are normalized to LF so Windows and Linux
    checkouts and unpacked release archives produce identical hashes.
    """
    root_abs = os.path.abspath(root_dir)
    files = iter_code_source_files(root_abs)
    h = hashlib.sha256()
    for rel_norm in files:
        full_p = os.path.join(root_abs, rel_norm)
        with open(full_p, "rb") as fp:
            raw = fp.read()
        if b"\x00" not in raw:
            raw = raw.replace(b"\r\n", b"\n")
        h.update(rel_norm.encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(raw)).encode("ascii"))
        h.update(b"\0")
        h.update(raw)
    return h.hexdigest()
