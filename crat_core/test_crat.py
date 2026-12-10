import unittest
from crat import Record, Audit, evasion_decomposition, allocate, residual_weights, refine


class CoreTests(unittest.TestCase):
    def test_multiclass_flip_is_not_evasion(self):
        clean = [[[0.1, 0.8, 0.1]], [[0.1, 0.8, 0.1]]]
        adv = [[[0.1, 0.1, 0.8]], [[0.8, 0.1, 0.1]]]
        r = evasion_decomposition(clean, adv, [1, 1], [1])
        self.assertEqual(r['evasion_risk'], 0.5)
        self.assertEqual(sum(p['contribution'] for p in r['patterns']), 0.5)

    def test_soft_vote_pattern_not_majority(self):
        clean = [[[0.1, 0.9]]*3]*2
        adv = [[[0.51, 0.49], [0.51, 0.49], [0.01, 0.99]],
               [[0.99, 0.01], [0.99, 0.01], [0.49, 0.51]]]
        r = evasion_decomposition(clean, adv, [1, 1], [1, 1, 1])
        self.assertEqual(len(r['patterns']), 1)
        self.assertEqual(r['patterns'][0]['conditional_risk'], 0.5)

    def test_fixed_anchor_does_not_shrink(self):
        clean = [[[0.8, 0.2]], [[0.2, 0.8]]]
        adv = [[[0.9, 0.1]], [[0.9, 0.1]]]
        r = evasion_decomposition(clean, adv, [1, 1], [1], eligible=[True, True])
        self.assertEqual(r['n_eligible'], 2)
        self.assertEqual(r['candidate_clean_detection'], 0.5)
        self.assertEqual(r['residual_fnr'], 1)

    def test_empty_eligible_is_undefined(self):
        p = [[[1., 0.]]]
        self.assertIsNone(evasion_decomposition(p, p, [0], [1])['evasion_risk'])
        with self.assertRaises(ValueError):
            evasion_decomposition(p, p, [0], [1], eligible=[True])

    def test_invalid_probability_rejected(self):
        p = [[[float('nan'), 0.]]]
        with self.assertRaises(ValueError):
            evasion_decomposition(p, p, [1], [1])

    def test_budget_determinism_and_unique_assignments(self):
        pool = [Record(str(i), 'a' if i < 3 else 'b', i) for i in range(8)]
        args = (pool, ['tree', 'net'], {'a': .8, 'b': .2}, 9, {'tree': 2, 'net': 3})
        a, cost = allocate(*args, seed=18)
        self.assertEqual((a, cost), allocate(*args, seed=18))
        self.assertLessEqual(cost, 9)
        self.assertEqual(cost, 2*len(a['tree']) + 3*len(a['net']))
        for records in a.values():
            self.assertEqual(len(records), len({r.row_id for r in records}))

    def test_residual_floor_and_zero(self):
        self.assertEqual(residual_weights({'a': 0, 'b': 0}), {'a': .5, 'b': .5})
        self.assertEqual(residual_weights({'a': 1, 'b': 0})['b'], .05)

    def setup_search(self, **changes):
        audit = Audit({'g': .5}, {'g': 10}, .95, .02)
        args = dict(targets=['tree', 'net'], train_ids={'t1', 't2'}, validation_ids={'v1'},
                    groups=['g'], generate=lambda s, r: [Record('t1', 'g', True), Record('t2', 'g', False)],
                    constraint_valid=lambda r: r.payload, fit=lambda s, c, seed: {'seed': seed},
                    evaluate=lambda s: audit, budget=2, rounds=2, proposals=2,
                    accuracy_floor=.9, far_ceiling=.05)
        args.update(changes)
        return {'seed': -1}, audit, args

    def test_rejection_rollback_and_fresh_generation(self):
        generated, fitted = [], []
        def generate(s, r):
            generated.append((s['seed'], r))
            return [Record('t1', 'g', True), Record('t2', 'g', False)]
        def fit(s, curricula, seed):
            fitted.append(curricula)
            s['seed'] = seed
            return s
        def evaluate(s):
            # Proposal 1 looks best on risk but violates clean quality.
            risks = [.3, .1, .4, .45]
            return Audit({'g': risks[s['seed']]}, {'g': 10}, .8 if s['seed'] == 1 else .95, .02)
        initial, audit, kw = self.setup_search(generate=generate, fit=fit, evaluate=evaluate)
        state, final, hist = refine(initial, audit, **kw)
        self.assertEqual(state, {'seed': 0})
        self.assertEqual(initial, {'seed': -1})
        self.assertEqual(generated, [(-1, 0), (0, 1)])
        self.assertEqual(final.group_risk['g'], .3)
        self.assertTrue(all(r.payload for c in fitted for records in c.values() for r in records))
        self.assertTrue(all(h['rejected'] == 1 for h in hist))

    def test_leakage_fails_before_fit(self):
        initial, audit, kw = self.setup_search(generate=lambda s, r: [Record('v1', 'g', True)])
        with self.assertRaisesRegex(ValueError, 'leakage'):
            refine(initial, audit, **kw)

    def test_denominator_change_fails(self):
        initial, audit, kw = self.setup_search(evaluate=lambda s: Audit({'g': .1}, {'g': 9}, .95, .02))
        with self.assertRaisesRegex(ValueError, 'denominators'):
            refine(initial, audit, **kw)

    def test_zero_support_fails(self):
        with self.assertRaises(ValueError):
            Audit({'g': 0}, {'g': 0}, .9, .1).validate(['g'])


    def test_candidate_specific_pool_and_total_budget(self):
        seen = []
        def build(state, iteration, proposal, residual):
            seen.append((iteration, proposal))
            return [Record("t1", "g", True, str(proposal))]
        state, audit, kw = self.setup_search(propose_pool=build, cumulative_assignment_budget=3)
        _, _, history = refine(state, audit, **kw)
        self.assertEqual(seen, [(0, 0), (0, 1)])
        self.assertEqual([h['cost'] for h in history], [2, 1])

    def test_minimum_improvement_keeps_incumbent(self):
        state, audit, kw = self.setup_search(improvement_tolerance=.15,
            evaluate=lambda s: Audit({'g': .4}, {'g': 10}, .95, .02))
        final, _, history = refine(state, audit, **kw)
        self.assertEqual(final, state)
        self.assertFalse(any(h['accepted'] for h in history))

    def test_multiple_candidates_from_same_record(self):
        pool = [Record('id', 'a', 1), Record('id', 'b', 2)]
        result, cost = allocate(pool, ['t'], {'a': 0, 'b': 1}, 2)
        self.assertEqual(cost, 2)
        self.assertEqual({r.key for r in result['t']}, {r.key for r in pool})

    def test_zero_member_pattern_can_evade(self):
        p = [[[.4, .6, 0], [.4, 0, .6]]]
        result = evasion_decomposition(p, p, [1], [1, 1], eligible=[True])
        self.assertEqual(result['patterns'][0]['pattern'], (0, 0))
        self.assertEqual(result['evasion_risk'], 1.0)


if __name__ == '__main__':
    unittest.main()
