# Toy: same MSE, different rectifier variance

Run:

```powershell
py -3.11 .\run_toy.py --mode fast
py -3.11 .\self_check.py --mode fast
```

No external data are needed. The script creates a fixed synthetic reference population under `inputs/generated/` and stores a manifest. `ppi-python==0.2.3` is installed from PyPI; upstream source is not copied into this folder.
