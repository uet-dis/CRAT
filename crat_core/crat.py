"""Experimental CRAT defensive reference core; no measured robustness claims."""
from dataclasses import dataclass
from copy import deepcopy
from math import isfinite
from collections import defaultdict
from random import Random


def _unit(x):
    return isfinite(x) and 0 <= x <= 1


def _argmax(row):
    return max(range(len(row)), key=row.__getitem__)  # first-index tie policy


def _probabilities(p):
    if not p or not p[0] or len(p[0][0]) < 2:
        raise ValueError('expected nonempty [sample][learner][class] probabilities')
    m, k = len(p[0]), len(p[0][0])
    for sample in p:
        if len(sample) != m:
            raise ValueError('inconsistent learner count')
        for row in sample:
            if len(row) != k or not all(_unit(x) for x in row) or abs(sum(row)-1) > 1e-7:
                raise ValueError('invalid probability vector')
    return m, k


def evasion_decomposition(clean, adversarial, labels, weights, benign=0, eligible=None):
    """C1 exact empirical bit-pattern partition, not an independence theorem.

    Default eligibility: malicious and clean ensemble detected, not necessarily
    correct attack family. For candidate comparisons pass the SAME baseline-derived
    eligible mask to every call. Every learner sees the SAME adversarial input.
    Empty denominators return None. Probability class order must match labels.
    """
    m, k = _probabilities(clean)
    if _probabilities(adversarial) != (m, k) or len(clean) != len(adversarial):
        raise ValueError('clean/adversarial shapes differ')
    if len(labels) != len(clean) or any(type(y) is not int or not 0 <= y < k for y in labels):
        raise ValueError('invalid labels')
    if type(benign) is not int or not 0 <= benign < k:
        raise ValueError('invalid benign class')
    if len(weights) != m or not all(isfinite(w) and w >= 0 for w in weights) or sum(weights) <= 0:
        raise ValueError('invalid voting weights')
    w = [v/sum(weights) for v in weights]
    def vote(sample):
        return _argmax([sum(w[j]*sample[j][c] for j in range(m)) for c in range(k)])
    clean_detected = [y != benign and vote(p) != benign for p, y in zip(clean, labels)]
    if eligible is None:
        eligible = clean_detected
    if len(eligible) != len(labels) or any(type(e) is not bool or (e and y == benign) for e, y in zip(eligible, labels)):
        raise ValueError('eligibility must be a boolean mask over malicious rows')
    patterns = defaultdict(lambda: [0, 0])
    n_malicious = n_eligible = n_evasion = residual = 0
    for pa, y, selected in zip(adversarial, labels, eligible):
        escaped = vote(pa) == benign
        if y != benign:
            n_malicious += 1
            residual += int(escaped)
        if selected:
            n_eligible += 1
            n_evasion += int(escaped)
            z = tuple(int(_argmax(row) == benign) for row in pa)
            patterns[z][0] += 1
            patterns[z][1] += int(escaped)
    rows = [dict(pattern=z, count=n, evasions=e, mass=n/n_eligible,
                 conditional_risk=e/n, contribution=e/n_eligible)
            for z, (n, e) in sorted(patterns.items())]
    return dict(n_malicious=n_malicious, n_eligible=n_eligible, n_evasion=n_evasion,
                evasion_risk=n_evasion/n_eligible if n_eligible else None,
                residual_fnr=residual/n_malicious if n_malicious else None,
                candidate_clean_detection=sum(clean_detected)/n_malicious if n_malicious else None,
                patterns=rows)


@dataclass(frozen=True)
class Record:
    row_id: str  # clean source identity
    group: str
    payload: object
    candidate_id: str = ''  # disambiguates versions from the same source and group

    @property
    def key(self):
        return self.row_id, self.group, self.candidate_id


@dataclass(frozen=True)
class Audit:
    group_risk: dict
    group_support: dict  # fixed anchor denominators, strictly positive
    clean_accuracy: float
    false_alarm_rate: float

    def validate(self, groups):
        if set(self.group_risk) != set(groups) or not all(_unit(v) for v in self.group_risk.values()):
            raise ValueError('invalid or missing validation risk')
        if set(self.group_support) != set(groups) or any(type(n) is not int or n <= 0 for n in self.group_support.values()):
            raise ValueError('validation groups need positive fixed support')
        if not _unit(self.clean_accuracy) or not _unit(self.false_alarm_rate):
            raise ValueError('invalid validation quality')


def residual_weights(risks, exploration=0.1):
    """C3 pi_g=(1-epsilon)R_g/sum(R)+epsilon/G; uniform at zero risk."""
    if not risks or not _unit(exploration) or exploration == 0 or not all(_unit(v) for v in risks.values()):
        raise ValueError('invalid risks or exploration')
    total, n = sum(risks.values()), len(risks)
    return {g: (1-exploration)*r/total + exploration/n if total else 1/n for g, r in risks.items()}


def allocate(pool, targets, risks, budget, costs=None, seed=0, exploration=0.1):
    """Joint risk-guided finite proposal, not a global optimum or causal utility.

    Costs are positive integer defender units per learner/record assignment.
    A record can appear once per target. Group size alone does not dominate risk.
    """
    if type(budget) is not int or budget < 0 or not targets or len(set(targets)) != len(targets):
        raise ValueError('invalid budget or targets')
    if len({r.key for r in pool}) != len(pool):
        raise ValueError('duplicate candidate identity')
    costs = costs if costs is not None else {t: 1 for t in targets}
    if set(costs) != set(targets) or any(type(c) is not int or c <= 0 for c in costs.values()):
        raise ValueError('costs must be positive integer units')
    pi = residual_weights(risks, exploration)
    if any(r.group not in pi for r in pool):
        raise ValueError('unknown candidate group')
    rng, remaining = Random(seed), budget
    # Each bucket samples without replacement using swap-and-pop. This avoids
    # rescanning every record after each assignment on large training pools.
    buckets = defaultdict(list)
    for target in targets:
        for record in pool:
            buckets[record.group, target].append(record)
    result = {target: [] for target in targets}
    while remaining:
        sizes = defaultdict(int)
        feasible = []
        for key, records in buckets.items():
            group, target = key
            if records and costs[target] <= remaining:
                sizes[group] += len(records)
                feasible.append(key)
        if not feasible:
            break
        priorities = [pi[g] * len(buckets[g, t]) / sizes[g] for g, t in feasible]
        chosen = rng.choices(feasible, weights=priorities, k=1)[0]
        records = buckets[chosen]
        index = rng.randrange(len(records))
        records[index], records[-1] = records[-1], records[index]
        target = chosen[1]
        result[target].append(records.pop())
        remaining -= costs[target]
    return result, budget-remaining


def refine(initial_state, initial_audit, *, targets, train_ids, validation_ids,
           groups, generate, constraint_valid, fit, evaluate, budget, rounds=3,
           proposals=4, costs=None, accuracy_floor=0.0, far_ceiling=1.0,
           exploration=0.1, seed=0, propose_pool=None, improvement_tolerance=0.0,
           cumulative_assignment_budget=None):
    """C2/C3 finite search with rejection and best-state rollback.

    generate(state,round)->training Records, regenerated from current refitted state.
    constraint_valid(record)->bool must check the FULL feasible set against its
    clean source (including radius if used). No approximate repair is accepted alone.
    fit(isolated_state,curricula,seed)->new state; evaluate(state)->Audit on a FIXED
    validation set and FIXED baseline-derived eligibility, never test data.
    Metadata guards cannot prove callbacks obey data isolation. Budget is PER
    proposal, not total compute. Callbacks implement actual generation and fitting.
    """
    if type(rounds) is not int or rounds < 0 or type(proposals) is not int or proposals < 1:
        raise ValueError('invalid search dimensions')
    train_ids, validation_ids, groups = set(train_ids), set(validation_ids), tuple(groups)
    if not train_ids or not validation_ids or train_ids & validation_ids:
        raise ValueError('train/validation identities must be nonempty and disjoint')
    if not groups or len(set(groups)) != len(groups) or not _unit(accuracy_floor) or not _unit(far_ceiling):
        raise ValueError('invalid groups or quality limits')
    initial_audit.validate(groups)
    if initial_audit.clean_accuracy < accuracy_floor or initial_audit.false_alarm_rate > far_ceiling:
        raise ValueError('initial state violates quality limits')
    state, audit, history = deepcopy(initial_state), deepcopy(initial_audit), []
    support = dict(initial_audit.group_support)
    if not isfinite(improvement_tolerance) or improvement_tolerance < 0:
        raise ValueError('invalid improvement tolerance')
    if cumulative_assignment_budget is not None and (type(cumulative_assignment_budget) is not int or cumulative_assignment_budget < 0):
        raise ValueError('invalid total assignment budget')
    spent = 0

    def admit(records):
        pool = list(records)
        if len({r.key for r in pool}) != len(pool):
            raise ValueError('duplicate candidate identity')
        if any(r.row_id not in train_ids or r.group not in groups for r in pool):
            raise ValueError('candidate leakage or unknown group')
        admitted = [r for r in pool if constraint_valid(r)]
        return admitted, len(pool) - len(admitted)

    for iteration in range(rounds):
        if cumulative_assignment_budget is not None and spent >= cumulative_assignment_budget:
            break
        common = None if propose_pool else admit(generate(deepcopy(state), iteration))
        best_state, best_audit = state, audit
        for proposal in range(proposals):
            limit = budget if cumulative_assignment_budget is None else min(budget, cumulative_assignment_budget - spent)
            if cumulative_assignment_budget is not None and spent >= cumulative_assignment_budget:
                break
            admitted, rejected = common if common is not None else admit(
                propose_pool(deepcopy(state), iteration, proposal, dict(audit.group_risk)))
            trial_seed = seed + iteration*proposals + proposal
            curricula, cost = allocate(admitted, targets, audit.group_risk, limit, costs, trial_seed, exploration)
            spent += cost
            trial = fit(deepcopy(state), deepcopy(curricula), trial_seed)
            measured = evaluate(trial)
            measured.validate(groups)
            if measured.group_support != support:
                raise ValueError('validation eligibility denominators changed')
            feasible = measured.clean_accuracy >= accuracy_floor and measured.false_alarm_rate <= far_ceiling
            improved = feasible and max(measured.group_risk.values()) < max(best_audit.group_risk.values()) and max(audit.group_risk.values()) - max(measured.group_risk.values()) > improvement_tolerance
            history.append(dict(round=iteration, proposal=proposal, cost=cost,
                                admitted=len(admitted), rejected=rejected, cumulative_cost=spent,
                                worst_risk=max(measured.group_risk.values()), feasible=feasible,
                                improved=improved))
            if improved:
                best_state, best_audit = deepcopy(trial), deepcopy(measured)
        for event in reversed(history):
            if event['round'] != iteration:
                break
            event['accepted'] = bool(event['improved'] and event['worst_risk'] == max(best_audit.group_risk.values()))
        state, audit = best_state, best_audit
    return state, audit, history
