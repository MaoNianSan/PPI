"""Repository-wide static checks; does not import optional experiment dependencies."""
from __future__ import annotations

import argparse
import ast
import compileall
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("Toy", "Exp1", "Exp2", "Exp3", "Exp4")
REQUIRED = ("README.md", "requirements.txt", ".gitignore", "config.yaml", "inputs", "outputs", "src", "tests")
FORBIDDEN_DIRS = ("third_party", "shared")


def fail(message: str) -> None:
    raise SystemExit(f"CODE_CHECK_FAIL: {message}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict", action="store_true", help="Fail when any required experiment file is missing.")
    args = parser.parse_args()

    for forbidden in FORBIDDEN_DIRS:
        if (ROOT / forbidden).exists():
            fail(f"forbidden project directory exists: {forbidden}")

    missing = []
    for exp in EXPERIMENTS:
        exp_root = ROOT / exp
        if not exp_root.exists():
            missing.append(exp)
            continue
        for item in REQUIRED:
            if not (exp_root / item).exists():
                missing.append(f"{exp}/{item}")

    if missing and args.strict:
        fail("missing required paths: " + ", ".join(missing))

    ok = compileall.compile_dir(ROOT, quiet=1, rx=None)
    if not ok:
        fail("Python compilation failed")

    # Guard against accidental source copies of ppi_py.
    copied = [p for p in ROOT.rglob("ppi_py") if p.is_dir()]
    if copied:
        fail("copied ppi_py source folder found: " + ", ".join(str(p.relative_to(ROOT)) for p in copied))

    print("CODE_CHECK_PASS")
    if missing:
        print("WARN missing optional/incomplete paths:", ", ".join(missing))


if __name__ == "__main__":
    main()
