"""
Export script to generate the clean release bundle:
- forgetune_clean.zip (all tracked clean repository sources, docs, and tests,
  keeping authoritative include/, src/, and tests/cpp/ trees without duplicate text dumps)
Copies forgetune_clean.zip to repo root and to Desktop.
"""

import os
import shutil
import subprocess
import zipfile

def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    os.chdir(repo_root)

    # Remove any legacy duplicate C++ source dump if present
    legacy_txt = "forgetune_cpp_src.txt"
    if os.path.exists(legacy_txt):
        os.remove(legacy_txt)

    print("1. Generating forgetune_clean.zip...")
    res = subprocess.run(["git", "ls-files"], capture_output=True, text=True, check=True)
    tracked_files = [f.strip() for f in res.stdout.splitlines() if f.strip()]

    # Exclude binaries, archives, or duplicate text dumps if accidentally present
    valid_files = []
    for f in tracked_files:
        if f == legacy_txt or f.endswith((".zip", ".exe", ".dll", ".pyd", ".so", ".obj", ".o", ".a", ".lib", ".pdb", ".exp", ".ilk", ".idb")):
            continue
        if os.path.isfile(f):
            valid_files.append(f)

    zip_path = "forgetune_clean.zip"
    if os.path.exists(zip_path):
        os.remove(zip_path)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for f in sorted(valid_files):
            zf.write(f, arcname=f)

    zip_size = os.path.getsize(zip_path) / 1024
    print(f"   Created {zip_path} with {len(valid_files)} files ({zip_size:.1f} KB)")

    print("2. Copying release bundle to Desktop...")
    desktop_dir = os.path.join(os.path.expanduser("~"), "Desktop")
    if os.path.isdir(desktop_dir):
        dest_zip = os.path.join(desktop_dir, "forgetune_clean.zip")
        dest_txt = os.path.join(desktop_dir, legacy_txt)
        if os.path.exists(dest_txt):
            os.remove(dest_txt)
        shutil.copy2(zip_path, dest_zip)
        print(f"   Copied to {dest_zip}")

    print("\nBundle generated successfully!")

if __name__ == "__main__":
    main()
