"""Generate or verify the repository SHA-256 manifest used for GitHub releases."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "PACKAGE_MANIFEST.txt"

EXCLUDED_DIRS = {
    ".git", ".pytest_cache", "__pycache__", ".venv", "venv", ".nextflow", "work",
    ".antigenic_weekly", ".esm_chunks", ".hf", ".cache",
}
EXCLUDED_FILES = {"PACKAGE_MANIFEST.txt", ".DS_Store"}
EXCLUDED_PREFIXES = {
    "results/nextflow/", "results/logs/", "nxf-tmp.",
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo"}


def include(rel: str) -> bool:
    """Return whether a Git-tracked repository path belongs in the package."""
    path = Path(rel)

    if path.name in EXCLUDED_FILES or path.suffix in EXCLUDED_SUFFIXES:
        return False

    if any(part in EXCLUDED_DIRS for part in path.parts):
        return False

    if any(rel.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return False

    if rel == ".env" or (rel.startswith(".env.") and rel != ".env.example"):
        return False

    return True


def inventory() -> dict[str, str]:
    """Hash eligible Git-tracked files, never arbitrary local or ignored files."""
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )

    tracked_paths = result.stdout.decode("utf-8").split("\0")
    rows: dict[str, str] = {}

    for rel in sorted(path for path in tracked_paths if path):
        if not include(rel):
            continue

        path = ROOT / rel

        if not path.is_file():
            raise FileNotFoundError(
                f"Git-tracked package file is missing from disk: {rel}"
            )

        rows[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    return rows


def write_manifest(rows: dict[str, str]) -> None:
    lines = [
        "# SHA-256 package manifest",
        "# Regenerate: python scripts/verify_manifest.py --write",
        "# Verify: python scripts/verify_manifest.py",
        "# Format: <sha256><two spaces><repository-relative path>",
        *[f"{digest}  {path}" for path, digest in rows.items()],
    ]

    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_manifest() -> dict[str, str]:
    rows: dict[str, str] = {}

    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if (
            not line
            or line.startswith("#")
            or line.startswith("MPIIB H3N2-RSV reproducible project")
            or line.startswith("Version:")
            or line.startswith("Prepared:")
            or line.startswith("Files listed")
        ):
            continue

        if "  " not in line:
            raise ValueError(f"Malformed manifest line: {line!r}")

        digest, rel = line.split("  ", 1)

        if len(digest) != 64 or any(
            ch not in "0123456789abcdef" for ch in digest.lower()
        ):
            raise ValueError(f"Invalid SHA-256 digest for {rel!r}.")

        rows[rel] = digest

    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Regenerate PACKAGE_MANIFEST.txt from Git-tracked package files.",
    )
    args = parser.parse_args()

    current = inventory()

    if args.write:
        write_manifest(current)
        print(f"Wrote {MANIFEST.name}: {len(current)} files.")
        return 0

    if not MANIFEST.is_file():
        print("Manifest is missing. Run: python scripts/verify_manifest.py --write")
        return 2

    recorded = read_manifest()

    missing = sorted(set(recorded) - set(current))
    untracked = sorted(set(current) - set(recorded))
    changed = sorted(
        path
        for path in set(recorded) & set(current)
        if recorded[path] != current[path]
    )

    if missing or untracked or changed:
        print(
            f"Manifest check failed: {len(missing)} missing, "
            f"{len(untracked)} unlisted, {len(changed)} changed."
        )

        for path in missing[:20]:
            print(f"  MISSING: {path}")

        for path in untracked[:20]:
            print(f"  UNLISTED: {path}")

        for path in changed[:20]:
            print(f"  CHANGED: {path}")

        return 1

    print(f"Manifest verified: {len(recorded)} files match SHA-256.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
