# Debug Session: toy-contract-debug

Status: OPEN
Date: 2026-06-25
Scope: Strict audit, minimal-fix debugging, reproducible validation for `PPI/Toy`

## User Goal

Repair the Toy experiment under a strict, reproducible, minimal-change policy without changing the research question.

## Initial Constraints

- Audit before code changes.
- No external data.
- No deletion of existing outputs.
- Preserve Toy research goal:
  `same proxy MSE != same rectifier variance != same PPI CI width`.

## Falsifiable Hypotheses

1. The main blocking issues are missing execution and output-contract components, not a broken core DGP.
2. The cached reference population can be silently reused across incompatible config states, breaking strict reproducibility.
3. P2/P3 MSE matching is implemented in code but not emitted as required diagnostics, so full-run failure gates are missing.
4. PPI++ calls the official package correctly in the main path, but required endpoint and sanity tests are missing.
5. The current validation path (`self_check.py`, missing `code_check.py`, missing `render_notebook`) is too weak to certify the requested experiment contract.

## Audit Status

- Read-only audit completed before any business-logic edit.
- Audit report path: `outputs/debug_audit_before_fix.md`

## Next Steps

1. Write audit report to `outputs/debug_audit_before_fix.md`.
2. Collect runtime evidence with the required command sequence.
3. Apply minimal local fixes only to blocking modules.
4. Re-run validation from the first failed step.
