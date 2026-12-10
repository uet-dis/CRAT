# Experimental CRAT defensive core

This is a portable Python reference prototype, not a completed IDS experiment or
evidence of CRAT performance. It intentionally preserves all legacy DTAT/C-FAT
results and scripts. No existing result is relabeled as CRAT.

Run the synthetic invariant tests with Python 3.10 or later:

```sh
cd crat_core
python -m unittest -v
```

## API and manuscript correspondence

- `evasion_decomposition`: C1 uses weighted soft voting on common-input component
  probabilities. Evasion means malicious-to-benign, not any multiclass label flip.
  The component benign-prediction bit pattern partitions empirical ensemble risk
  exactly into mass times conditional risk. This is the law of total probability,
  not an independence assumption, causal attribution, or novel theorem. A common
  bit pattern may yield different soft-vote decisions. Ties use the first class.
  Use one explicit `eligible` mask anchored to baseline clean ensemble detection
  across candidate comparisons; changing this denominator can game optimization.
  Candidate clean detection and unconditional adversarial FNR are also returned.
- `allocate`: C2 jointly proposes learner/record assignments under a defender
  budget. Group priority is proportional to residual risk plus a uniform exploration
  floor; weights are divided by available group cardinality. Per-target integer
  costs account for heterogeneous fitting cost only as a declared proxy. This is
  finite stochastic search, not an exact solution or a guarantee of optimality.
- `refine`: C2/C3 regenerates training pools from the current state, admits only
  records accepted by a full constraint callback, refits isolated candidates,
  rejects clean-accuracy/FAR violations, and retains the best worst-group risk on
  fixed validation data. Inferior later rounds roll back to the retained best state.
- `residual_weights`: C3 reweights groups using current residual validation risks;
  all-zero risks revert to uniform allocation.

## Required integration contracts

`generate(state, round)` returns `Record(row_id, group, payload)` from TRAIN only,
with uniqueness by (source identity, group, optional candidate_id). The optional propose_pool(state, round, proposal, residual_risks) callback builds a separate audited training pool per proposal and supersedes generate when supplied. `constraint_valid(record)` must
check the complete declared feasible set against the source: feature consistency,
immutability, integrality, range, and any explicitly declared perturbation limits.
Repair alone is not proof of validity or preserved malicious traffic functionality.

`fit(state, curricula, seed)` must perform actual fitting and return an isolated
model state. `evaluate(state)` returns `Audit(group_risk, group_support,
clean_accuracy, false_alarm_rate)` from one fixed validation audit protocol with
baseline-anchored eligibility. Every group must have positive, unchanged support.
Validation group memberships, IDs, attack protocol and baseline eligibility must
remain fixed, not merely their counts. The callbacks must not read the final test
set; metadata checks cannot enforce internal callback behavior. Repeated selection
can overfit validation; a final untouched test set remains essential.

Budget is per candidate proposal, with an optional cumulative_assignment_budget across fits. improvement_tolerance specifies the minimum strict improvement over the round incumbent. The history distinguishes provisional improvements from the accepted winner. Total fitting cost scales with rounds times
proposals; audit/generation cost must be measured separately. No particular
learner-adapter or GPU execution is supplied here. On the inspected legacy main
commit `1f3ec5403d2a106bfda5fa331d8ba57df046d1a9`, many base modules referenced by the
revision scripts (training, preprocessing, wrappers, configs) were absent from the
Git tree. Those modules and real data/checkpoints are needed for end-to-end runs.

All tests are synthetic checks of definitions, budget accounting, hard rejection,
fixed denominators, leakage metadata and rollback. They are not IDS performance
experiments. Claims of novelty and empirical superiority require separate evidence.
