# Toyv4_clean

This is a clean finite-reference Toy PPI mechanism diagnostic. It intentionally uses four root-level modules rather than a Python package, so VS Code, pytest, the CLI, and Jupyter all resolve identical imports without editable installation.

```text
Toyv4_clean/
├── toy_model.py       # config, DGP, frozen proxies, paths, hashes
├── toy_methods.py     # Gold-only, naive diagnostic, Classic PPI, official PPI++
├── toy_experiment.py  # paired Monte Carlo and seed-level results
├── toy_audit.py       # figures, manifests, notebook gate, verification
├── run_toy.py
├── tests/
├── notebooks/
├── outputs/
└── CONTRACT.md
```

## Fast validation chain

```powershell
py -3.11 -m pip install -r .\requirements.txt
py -3.11 -m pytest .\tests -q
py -3.11 .\run_toy.py code-check --mode fast
py -3.11 .\run_toy.py run --mode fast --n-jobs 2
py -3.11 .\run_toy.py rebuild --mode fast
py -3.11 .\run_toy.py check --mode fast
py -3.11 .\run_toy.py code-check --mode fast
py -3.11 .\run_toy.py render --mode fast
py -3.11 .\run_toy.py verify --mode fast
py -3.11 .\run_toy.py diagnose --mode fast
```

Only after final `VERIFY_RELEASE_PASS` and `EVIDENCE_VALID` should a `full` run be considered. Fast numeric results are never paper results.
