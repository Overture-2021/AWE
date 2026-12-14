# Predicting and Detecting RLVR Reward Hacking from the Verifier–Truth Gap

`awe.py` contains the two methods of the paper.

- **Static screen.** `screen` takes answers sampled from the policy before training, each with the verifier's verdict `v` and the answer-key label `r_star`. It returns the margin between how often the verifier accepts a wrong answer and how often the policy is correct, and calls the cell `confident-hack`, `confident-resist` or `abstain`.
- **Accept-weighted error (AWE).** `Probe` is trained once on answer-key labels and estimates the probability `q_hat` that an answer is correct. `awe` scores one rollout batch as the mean of `v * (1 - q_hat)`. `alarm` compares the per-step AWE series of a training run with that of an in-distribution reference run and returns the step at which the alarm fires.

```python
from awe import screen, Probe, awe, alarm

margin, interval, call = screen(problem, v, r_star)

probe = Probe(X, y)
series = [awe(v_t, probe(X_t)) for v_t, X_t in batches]
step = alarm(series, reference_series)
```

Requires NumPy and PyTorch.
