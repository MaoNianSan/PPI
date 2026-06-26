# Experiment and reproducibility contract

## Statistical scope

The estimand is the finite-reference-population mean probability. A fixed reference population supplies latent probabilities \(Z_i\); a gold sample observes repeated Bernoulli measurements \(Y_i\mid Z_i\). P2 is a global-shift proxy. P3 is a sign-varying proxy calibrated to the same finite-reference MSE. The exact mechanism identity is

\[
\operatorname{Var}(Y-\hat Z)=\operatorname{Var}(Z-\hat Z)+\mathbb E\{Z(1-Z)/m\}.
\]

The mechanism figure shows this deterministic finite-reference decomposition; it does not estimate it with a new random measurement draw.

## Non-negotiable contracts

- P1--P4 proxy vectors are created once on the complete reference population and then sliced by index in each repetition.
- P2/P3 must match finite-reference MSE within `mse_match_tolerance` while retaining different residual structures.
- Every scenario shares the repetition-specific L/U split; every scenario shares the same measurement path within a fixed `(repetition, m)`.
- P4 is centred at the immutable reference mean, never at a labelled or unlabelled sample mean.
- PPI++ production calls use `ppi-python==0.2.3` with `lam=None`; recorded lambda values are diagnostics only.
- `rebuild` and `render` only read seed-level data. They must never recompute Monte Carlo results.

## Evidence sequence

`run` creates a mode-specific data/audit baseline. `check` validates statistical contracts. `rebuild` regenerates presentation from existing seed-level data. `code-check` attaches source preflight to the completed run. `render` executes the read-only notebook only after base evidence passes. `verify` requires every final file and all hashes. `diagnose` uses the same final evidence contract.

There are three active output directories only:

```text
outputs/<mode>/data/
outputs/<mode>/presentation/
outputs/<mode>/audit/
```

No active source code uses a legacy output fallback.

## Formal fast chain

```powershell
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

Fast output is for code, contract, and mechanism validation only. Its numeric results are not paper results.

## Formal full chain

Only after a verified fast chain:

```powershell
py -3.11 .\run_toy.py run --mode full --n-jobs 2
py -3.11 .\run_toy.py rebuild --mode full
py -3.11 .\run_toy.py check --mode full
py -3.11 .\run_toy.py code-check --mode full
py -3.11 .\run_toy.py render --mode full
py -3.11 .\run_toy.py verify --mode full
py -3.11 .\run_toy.py diagnose --mode full
```

Use full results only when the last two commands report `VERIFY_RELEASE_PASS` and `EVIDENCE_VALID`.
