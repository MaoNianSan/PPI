# Toyv4 clean statistical contract

The finite reference target is \(\theta=M^{-1}\sum_i Z_i\). Gold observations are \(Y_i=\mathrm{Binomial}(m,Z_i)/m\). Classic PPI uses the unlabelled prediction mean plus the labelled rectifier. PPI++ production is always `ppi-python==0.2.3` with `lam=None`.

- P2 is a global shift and P3 is sign-varying; P3 is calibrated to match P2 finite-reference proxy MSE.
- P1/P4 proxy values are frozen once on the entire reference population. P4 is centred on the immutable reference mean, never on a current labelled or unlabelled sample mean.
- In a repetition, all proxy scenarios share the same labelled/unlabelled split. For a fixed `(repetition, m)`, all scenarios share the same measurement path.
- The mechanism decomposition is exact: \(\mathrm{Var}(Y-\hat Z)=\mathrm{Var}(Z-\hat Z)+E[Z(1-Z)/m]\).
- `fast` is exploratory only. `full` is eligible only for a Toy appendix mechanism diagnostic after the strict final audit passes.
