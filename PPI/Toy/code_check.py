from __future__ import annotations

import py_compile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def main() -> None:
    required_files = [
        ROOT / "README.md",
        ROOT / "config.yaml",
        ROOT / "run_toy.py",
        ROOT / "self_check.py",
        ROOT / "github_visualization.ipynb",
        ROOT / ".gitignore",
        ROOT / "src" / "toy_dgp.py",
        ROOT / "src" / "ppi_adapter.py",
        ROOT / "tests" / "test_contracts.py",
    ]
    missing = [str(path.relative_to(ROOT)) for path in required_files if not path.exists()]
    if missing:
        raise SystemExit(f"CODE_CHECK_FAIL: missing required files: {', '.join(missing)}")

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    required_keys = {
        "base_seed",
        "alpha",
        "reference_size",
        "n_gold",
        "n_unlabeled",
        "m_grid",
        "proxy_scenarios",
        "shift_a",
        "mse_match_tolerance",
        "decomposition_tolerance",
        "fast_repetitions",
        "full_repetitions",
    }
    missing_keys = sorted(required_keys.difference(cfg))
    if missing_keys:
        raise SystemExit(f"CODE_CHECK_FAIL: config missing keys: {missing_keys}")
    if int(cfg["reference_size"]) != 50000:
        raise SystemExit("CODE_CHECK_FAIL: reference_size must remain 50000 for Toy")
    if int(cfg["n_gold"]) != 60 or int(cfg["n_unlabeled"]) != 600:
        raise SystemExit("CODE_CHECK_FAIL: Toy sample sizes must remain n=60 and N=600")
    if sorted(int(x) for x in cfg["m_grid"]) != [1, 20]:
        raise SystemExit("CODE_CHECK_FAIL: Toy m_grid must remain [1, 20]")
    if list(cfg["proxy_scenarios"]) != ["P1", "P2", "P3", "P4"]:
        raise SystemExit("CODE_CHECK_FAIL: Toy proxy scenarios must remain [P1, P2, P3, P4]")

    for file_path in [
        ROOT / "run_toy.py",
        ROOT / "self_check.py",
        ROOT / "code_check.py",
        ROOT / "src" / "toy_dgp.py",
        ROOT / "src" / "ppi_adapter.py",
        ROOT / "tests" / "test_contracts.py",
    ]:
        py_compile.compile(str(file_path), doraise=True)

    print("CODE_CHECK_PASS")


if __name__ == "__main__":
    main()
