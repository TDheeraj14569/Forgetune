"""
Clean rebuild script for ForgeTune.
Removes only project-generated build artifacts and runs clean rebuild.
"""

import glob
import os
import sys
import shutil
import subprocess

def clean_build():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.chdir(root_dir)

    print("=================================================================")
    print(" ForgeTune: Clean Build")
    print(f" Root: {root_dir}")
    print("=================================================================")

    # Safely remove generated artifacts directories
    dirs_to_clean = [
        os.path.join(root_dir, "build"),
        os.path.join(root_dir, "bin"),
    ]

    for d in dirs_to_clean:
        if os.path.exists(d):
            print(f"Removing build artifact directory: {d}")
            try:
                shutil.rmtree(d)
            except Exception as e:
                print(f"Warning: could not completely remove {d}: {e}")

    ext_patterns = [
        os.path.join(root_dir, "python", "forgetune", "_forgetune_cpp*.pyd"),
        os.path.join(root_dir, "python", "forgetune", "_forgetune_cpp*.so"),
    ]
    for pattern in ext_patterns:
        for ext_file in glob.glob(pattern):
            print(f"Removing build artifact: {ext_file}")
            try:
                os.remove(ext_file)
            except Exception as e:
                print(f"Warning: could not remove {ext_file}: {e}")

    # Recreate build and bin directories
    os.makedirs(os.path.join(root_dir, "build"), exist_ok=True)
    os.makedirs(os.path.join(root_dir, "bin"), exist_ok=True)

    print("Clean build directory initialized successfully.")
    print("Now invoking verification runner scripts/v2_verify_all.py...")

    res = subprocess.run([sys.executable, "scripts/v2_verify_all.py", "--mode=full", "--skip-benchmarks"])
    sys.exit(res.returncode)

if __name__ == "__main__":
    clean_build()
