"""Check the Python and dependency versions required by this Windows bundle."""

from __future__ import annotations

import platform
import sys
from importlib.metadata import PackageNotFoundError, version

EXPECTED_PYTHON = (3, 10)
EXPECTED_SKLEARN = "1.7.2"


def main() -> int:
    print(f"Python: {platform.python_version()}")
    print(f"Executable: {sys.executable}")

    if sys.version_info[:2] != EXPECTED_PYTHON:
        print("WARNING: This project bundle is configured for Python 3.10.")

    for package in ("Flask", "scikit-learn", "pandas", "joblib", "matplotlib"):
        try:
            print(f"{package}: {version(package)}")
        except PackageNotFoundError:
            print(f"{package}: NOT INSTALLED")

    try:
        installed_sklearn = version("scikit-learn")
    except PackageNotFoundError:
        print("ERROR: Install dependencies with: python -m pip install -r requirements.txt")
        return 1

    if installed_sklearn != EXPECTED_SKLEARN:
        print(f"WARNING: Expected scikit-learn {EXPECTED_SKLEARN}; found {installed_sklearn}.")
        print("Run: python -m pip install -r requirements.txt")

    print("Environment check completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
