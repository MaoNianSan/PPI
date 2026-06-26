"""Core configuration, deterministic randomness, reference population, and DGP helpers."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
REFERENCE_SCHEMA_VERSION = "toyv4_reference_v1"
METHOD_ORDER = ["Gold-only", "Classic PPI", "PPI++", "naive"]
VALID_METHODS = ["Gold-only", "Classic PPI", "PPI++"]

# Only files that change simulation data, estimators, or seed-level records.
SIMULATION_PATTERNS = {
    "toy_model.py",
    "toy_methods.py",
    "toy_experiment.py",
    "config.yaml",
}
# Files that can change figures, tables, reports, notebooks, or packaging only.
PRESENTATION_PATTERNS = {
    "toy_audit.py",
    "run_toy.py",
    "notebooks/",
    "docs/",
    "README.md",
    "CONTRACT.md",
    "outputs/README.md",
}
EXCLUDED_PARTS = {"outputs", ".pytest_cache", "__pycache__", ".git", "archive", "inputs"}
SOURCE_SUFFIXES = {".py", ".yaml", ".yml", ".md", ".txt", ".json", ".ipynb", ".toml"}


class EvidenceValidationError(RuntimeError):
    """Raised when output evidence cannot be safely interpreted or rendered."""


@dataclass(frozen=True)
class ModePaths:
    """Canonical three-directory layout for one run mode."""

    root: Path
    mode: str
    out: Path
    data: Path
    presentation: Path
    audit: Path
    generated: Path



@dataclass(frozen=True)
class RunMode:
    """Metadata for one Monte Carlo mode."""

    name: str
    repetitions: int
    paper_eligible: bool
    reporting_status: str


@dataclass
class ExecutionConfig:
    default_n_jobs: int = 1
    max_jobs_policy: str = "clamp_to_repetitions"
    worker_start_method: str = "spawn"


@dataclass
class ToyConfig:
    base_seed: int = 20260625
    alpha: float = 0.05
    reference_size: int = 50000
    n_gold: int = 60
    n_unlabeled: int = 600
    m_grid: list[int] = field(default_factory=lambda: [1, 20])
    proxy_scenarios: list[str] = field(default_factory=lambda: ["P1", "P2", "P3", "P4"])
    shift_a: float = 0.06
    mse_match_tolerance: float = 0.01
    decomposition_tolerance: float = 0.005
    fast_repetitions: int = 100
    full_repetitions: int = 2000
    fast_is_exploratory: bool = True
    primary_scenarios: list[str] = field(default_factory=lambda: ["P2", "P3"])
    representative_repetition: int = 0
    randomness_contract_version: str = "paired_paths_v3"
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)

    def scientific_dict(self) -> dict:
        """Return the scientific configuration; execution settings are excluded."""
        payload = self.to_dict()
        payload.pop("execution", None)
        return payload

    def for_mode(self, mode: str) -> RunMode:
        if mode not in {"fast", "full"}:
            raise ValueError(f"Unknown run mode: {mode}")
        if mode == "fast":
            return RunMode("fast", self.fast_repetitions, False, "exploratory_debug_only")
        return RunMode("full", self.full_repetitions, True, "appendix_mechanism_diagnostic")

    def to_dict(self) -> dict:
        return {
            "base_seed": self.base_seed,
            "alpha": self.alpha,
            "reference_size": self.reference_size,
            "n_gold": self.n_gold,
            "n_unlabeled": self.n_unlabeled,
            "m_grid": list(self.m_grid),
            "proxy_scenarios": list(self.proxy_scenarios),
            "shift_a": self.shift_a,
            "mse_match_tolerance": self.mse_match_tolerance,
            "decomposition_tolerance": self.decomposition_tolerance,
            "fast_repetitions": self.fast_repetitions,
            "full_repetitions": self.full_repetitions,
            "fast_is_exploratory": self.fast_is_exploratory,
            "primary_scenarios": list(self.primary_scenarios),
            "representative_repetition": self.representative_repetition,
            "randomness_contract_version": self.randomness_contract_version,
            "execution": {
                "default_n_jobs": self.execution.default_n_jobs,
                "max_jobs_policy": self.execution.max_jobs_policy,
                "worker_start_method": self.execution.worker_start_method,
            },
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "ToyConfig":
        execution = raw.get("execution", {}) or {}
        return cls(
            base_seed=int(raw.get("base_seed", 20260625)),
            alpha=float(raw.get("alpha", 0.05)),
            reference_size=int(raw.get("reference_size", 50000)),
            n_gold=int(raw.get("n_gold", 60)),
            n_unlabeled=int(raw.get("n_unlabeled", 600)),
            m_grid=[int(x) for x in raw.get("m_grid", [1, 20])],
            proxy_scenarios=[str(x) for x in raw.get("proxy_scenarios", ["P1", "P2", "P3", "P4"])],
            shift_a=float(raw.get("shift_a", 0.06)),
            mse_match_tolerance=float(raw.get("mse_match_tolerance", 0.01)),
            decomposition_tolerance=float(raw.get("decomposition_tolerance", 0.005)),
            fast_repetitions=int(raw.get("fast_repetitions", 100)),
            full_repetitions=int(raw.get("full_repetitions", 2000)),
            fast_is_exploratory=bool(raw.get("fast_is_exploratory", True)),
            primary_scenarios=[str(x) for x in raw.get("primary_scenarios", ["P2", "P3"])],
            representative_repetition=int(raw.get("representative_repetition", 0)),
            randomness_contract_version=str(raw.get("randomness_contract_version", "paired_paths_v3")),
            execution=ExecutionConfig(
                default_n_jobs=int(execution.get("default_n_jobs", 1)),
                max_jobs_policy=str(execution.get("max_jobs_policy", "clamp_to_repetitions")),
                worker_start_method=str(execution.get("worker_start_method", "spawn")),
            ),
        )


def resolve_root(project_root: Path | None = None) -> Path:
    """Resolve an explicit project root or the package root."""
    return project_root.resolve() if project_root is not None else ROOT.resolve()


def load_config(project_root: Path | None = None) -> ToyConfig:
    """Load the single flat Toy configuration from the selected project root."""
    root = resolve_root(project_root)
    path = root / "config.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"config.yaml must contain a mapping: {path}")
    return ToyConfig.from_dict(raw)


def get_mode_paths(project_root: Path, mode: str) -> ModePaths:
    """Build canonical paths for ``outputs/<mode>/{data,presentation,audit}``."""
    if mode not in {"fast", "full"}:
        raise ValueError(f"Unknown run mode: {mode}")
    root = project_root.resolve()
    out = root / "outputs" / mode
    return ModePaths(
        root=root,
        mode=mode,
        out=out,
        data=out / "data",
        presentation=out / "presentation",
        audit=out / "audit",
        generated=root / "inputs" / "generated",
    )


def ensure_output_tree(project_root: Path, mode: str) -> ModePaths:
    """Create the canonical output tree without creating legacy aliases."""
    paths = get_mode_paths(project_root, mode)
    for directory in (paths.data, paths.presentation, paths.audit, paths.generated):
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def clean_mode_outputs(project_root: Path, mode: str) -> ModePaths:
    """Replace only the selected mode directory; never touch the other mode."""
    paths = get_mode_paths(project_root, mode)
    if paths.out.exists():
        shutil.rmtree(paths.out)
    return ensure_output_tree(project_root, mode)


def required_mode_files(paths: ModePaths, *, final: bool = False) -> dict[str, Path]:
    """Return the single authoritative required-file contract for one mode."""
    files = {
        "seed_level_results": paths.data / "seed_level_results.parquet",
        "summary_by_condition": paths.data / "summary_by_condition.csv",
        "proxy_mse_matching": paths.data / "proxy_mse_matching.csv",
        "rectifier_decomposition": paths.data / "rectifier_decomposition.csv",
        "randomness_contract": paths.data / "randomness_contract.csv",
        "p4_frozen_proxy_contract": paths.data / "p4_frozen_proxy_contract.json",
        "method_role_registry": paths.data / "method_role_registry.csv",
        "run_manifest": paths.audit / "run_manifest.json",
        "reference_manifest": paths.audit / "reference_manifest.json",
        "config_snapshot": paths.audit / "config_snapshot.yaml",
        "environment_versions": paths.audit / "environment_versions.json",
        "evidence_registry": paths.audit / "evidence_registry.json",
        "output_manifest": paths.audit / "output_manifest.json",
    }
    if final:
        files.update(
            {
                "self_check": paths.audit / "self_check.json",
                "code_check": paths.audit / "code_check.json",
                "audit_report": paths.audit / "Toy_experiment_audit_report_zh.md",
                "primary_figure": paths.presentation / "fig_toy_mechanism_calibration.pdf",
                "width_figure": paths.presentation / "fig_toy_relative_ci_width.pdf",
                "primary_table": paths.presentation / "toy_primary_performance.tex",
                "rendered_notebook": paths.presentation / "toy_result_check.ipynb",
                "rendered_html": paths.presentation / "toy_result_check.html",
            }
        )
    return files


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_hash(payload: dict) -> str:
    return sha256_bytes(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _is_excluded(relative: Path) -> bool:
    return any(part in EXCLUDED_PARTS for part in relative.parts)


def source_file_records(project_root: Path | None = None) -> list[dict]:
    root = resolve_root(project_root)
    rows: list[dict] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if _is_excluded(rel) or path.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        rows.append({"path": rel.as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return rows


def _records_matching(project_root: Path, patterns: set[str]) -> list[dict]:
    selected: list[dict] = []
    for row in source_file_records(project_root):
        name = row["path"]
        if any(name == pattern or name.startswith(pattern) for pattern in patterns):
            selected.append(row)
    return selected


def simulation_source_hash(project_root: Path | None = None) -> str:
    root = resolve_root(project_root)
    return canonical_json_hash({"files": _records_matching(root, SIMULATION_PATTERNS)})


def presentation_source_hash(project_root: Path | None = None) -> str:
    root = resolve_root(project_root)
    return canonical_json_hash({"files": _records_matching(root, PRESENTATION_PATTERNS)})


def write_source_snapshot(project_root: Path, destination: Path) -> dict:
    root = resolve_root(project_root)
    rows = source_file_records(root)
    payload = {
        "source_hash": canonical_json_hash({"files": rows}),
        "simulation_source_hash": simulation_source_hash(root),
        "presentation_source_hash": presentation_source_hash(root),
        "files": rows,
    }
    lines = ["# Source snapshot", ""]
    for key in ("source_hash", "simulation_source_hash", "presentation_source_hash"):
        lines.append(f"{key}: {payload[key]}")
    lines += ["", "| path | sha256 | bytes |", "|---|---|---:|"]
    lines += [f"| {r['path']} | {r['sha256']} | {r['bytes']} |" for r in rows]
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def _stable_seed(base_seed: int, repetition: int, component: str, *parts: object) -> int:
    payload = "|".join(str(item) for item in (base_seed, repetition, component, *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def _array_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    return hashlib.sha256(array.tobytes()).hexdigest()[:16]


def expit(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def sign_from_x1(x1: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(x1) > 0.0, 1.0, -1.0)


def make_reference(size: int, seed: int) -> pd.DataFrame:
    """Generate the finite reference population shared by all repetitions."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-1.0, 1.0, size)
    x2 = rng.binomial(1, 0.5, size)
    z = 0.25 + 0.50 * expit(0.9 * x1 - 0.6 * x2 + 0.4 * np.sin(2 * x1))
    return pd.DataFrame({"object_id": np.arange(size), "x1": x1, "x2": x2, "z": z})


def calibrate_a3(ref: pd.DataFrame, a: float, tolerance: float) -> float:
    """Calibrate P3 so its finite-population MSE matches P2."""
    z = ref["z"].to_numpy()
    sign = sign_from_x1(ref["x1"].to_numpy())
    target = float(np.mean((np.clip(z + a, 0.001, 0.999) - z) ** 2))
    lo, hi = 0.0, 0.5
    for _ in range(80):
        mid = (lo + hi) / 2.0
        mse = float(np.mean((np.clip(z + mid * sign, 0.001, 0.999) - z) ** 2))
        if mse < target:
            lo = mid
        else:
            hi = mid
    a3 = (lo + hi) / 2.0
    mse3 = float(np.mean((np.clip(z + a3 * sign, 0.001, 0.999) - z) ** 2))
    if abs(mse3 / target - 1.0) > tolerance:
        raise RuntimeError("P2/P3 MSE calibration failed")
    return float(a3)


def proxy(ref: pd.DataFrame, scenario: str, a: float, a3: float, rng: np.random.Generator, *, reference_mean_z: float) -> np.ndarray:
    """Generate one frozen proxy vector on the complete reference population."""
    z = ref["z"].to_numpy()
    if scenario == "P1":
        values = z + 0.02 * rng.uniform(-1.0, 1.0, z.size)
    elif scenario == "P2":
        values = z + a
    elif scenario == "P3":
        values = z + a3 * sign_from_x1(ref["x1"].to_numpy())
    elif scenario == "P4":
        # The center is immutable and never depends on the supplied sample z values.
        values = float(reference_mean_z) + 0.10 * rng.uniform(-1.0, 1.0, z.size)
    else:
        raise ValueError(f"Unknown proxy scenario: {scenario}")
    return np.clip(values, 0.001, 0.999)


def build_frozen_proxy_map(ref: pd.DataFrame, cfg: ToyConfig, a3: float, reference_mean_z: float) -> dict[str, np.ndarray]:
    """Freeze all scenario-specific proxy vectors once for the entire run."""
    return {
        scenario: proxy(
            ref,
            scenario,
            cfg.shift_a,
            a3,
            np.random.default_rng(_stable_seed(cfg.base_seed, -1, "frozen_proxy", scenario)),
            reference_mean_z=reference_mean_z,
        )
        for scenario in cfg.proxy_scenarios
    }


def proxy_component(z: np.ndarray, phat: np.ndarray) -> float:
    return float(np.var(np.asarray(z, float) - np.asarray(phat, float), ddof=0))


def measurement_component(z: np.ndarray, m: int) -> float:
    return float(np.mean(np.asarray(z, float) * (1.0 - np.asarray(z, float)) / int(m)))


def rectifier_variance_decomposition(z: np.ndarray, phat: np.ndarray, m: int) -> float:
    return proxy_component(z, phat) + measurement_component(z, m)


def sample_observed(z: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    if int(m) < 1:
        raise ValueError("m must be >= 1")
    draws = rng.binomial(int(m), np.asarray(z, float))
    return draws.astype(float) / float(m)


def _reference_identity(cfg: ToyConfig) -> dict:
    return {
        "schema_version": REFERENCE_SCHEMA_VERSION,
        "base_seed": cfg.base_seed,
        "reference_size": cfg.reference_size,
        "dgp": "x1~U(-1,1);x2~Bernoulli(0.5);z=0.25+0.50*expit(0.9*x1-0.6*x2+0.4*sin(2*x1))",
        "columns": ["object_id", "x1", "x2", "z"],
    }


def load_or_create_reference(cfg: ToyConfig, generated: Path) -> tuple[pd.DataFrame, dict]:
    """Load a matching immutable reference file or regenerate it deterministically."""
    generated.mkdir(parents=True, exist_ok=True)
    ref_path = generated / "toy_reference.parquet"
    data_manifest = generated / "data_manifest.json"
    expected = _reference_identity(cfg)
    ref: pd.DataFrame | None = None
    if ref_path.exists() and data_manifest.exists():
        existing = json.loads(data_manifest.read_text(encoding="utf-8"))
        if existing.get("reference_identity") == expected:
            candidate = pd.read_parquet(ref_path)
            if len(candidate) == cfg.reference_size and list(candidate.columns) == expected["columns"]:
                ref = candidate
    if ref is None:
        ref = make_reference(cfg.reference_size, cfg.base_seed)
    return ref, {"reference_path": ref_path, "data_manifest": data_manifest, "reference_identity": expected}


def write_reference_manifest(generated: Path, info: dict, ref: pd.DataFrame, theta: float, a3: float) -> dict:
    """Persist and fingerprint the immutable reference population."""
    ref_path: Path = info["reference_path"]
    data_manifest: Path = info["data_manifest"]
    ref.to_parquet(ref_path, index=False)
    payload = {
        "reference_identity": info["reference_identity"],
        "reference_path": str(ref_path),
        "rows": int(len(ref)),
        "truth": float(theta),
        "reference_mean_z": float(theta),
        "a3": float(a3),
        "reference_sha256": sha256_file(ref_path),
        "p4_definition": "fixed weak proxy centred at immutable reference_mean_z",
        "written_utc": datetime.now(timezone.utc).isoformat(),
    }
    data_manifest.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return payload


def write_environment_versions(path: Path) -> None:
    """Write the runtime package versions used for a run."""
    def version(name: str) -> str | None:
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None
    payload = {
        "python": sys.version,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "pyyaml": yaml.__version__,
        "ppi-python": version("ppi-python"),
        "pyarrow": version("pyarrow"),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def file_manifest(root: Path, files: Iterable[Path]) -> list[dict]:
    rows: list[dict] = []
    for path in sorted({Path(p) for p in files if Path(p).is_file()}):
        rows.append({"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path), "bytes": path.stat().st_size})
    return rows
