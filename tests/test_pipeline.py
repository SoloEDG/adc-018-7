import json
import math
from pathlib import Path
import tempfile
import unittest
from masslab import Reader,distances,evaluate,fixture,save,solve,solve_partial,step,validate

def reference_partial(cost, a, b, epsilon, mass):
    """Independent optimum for a 2x2 problem, computed without the native
    solver: for every dual scale the capped fixed point is iterated directly,
    and the aggregate multiplier is bracketed by an independent bisection."""
    n = m = 2
    if mass <= 0:
        return 0.0
    top = min(math.fsum(a), math.fsum(b))
    if mass > top * (1 + 1e-12):
        raise ValueError("mass exceeds capacity")

    def logsum(v):
        peak = max(v)
        return peak + math.log(math.fsum(math.exp(t - peak) for t in v))

    def fixed_point(beta, f, g, rounds=20000):
        for _ in range(rounds):
            moved = 0.0
            for i in range(n):
                line = logsum([(g[j] + beta - cost[i][j]) / epsilon for j in range(m)])
                fresh = min(0.0, epsilon * (math.log(a[i]) - line))
                moved = max(moved, abs(fresh - f[i]))
                f[i] = fresh
            for j in range(m):
                line = logsum([(f[i] + beta - cost[i][j]) / epsilon for i in range(n)])
                fresh = min(0.0, epsilon * (math.log(b[j]) - line))
                moved = max(moved, abs(fresh - g[j]))
                g[j] = fresh
            if moved <= 1e-15:
                break
        plan = [[math.exp((f[i] + g[j] + beta - cost[i][j]) / epsilon) for j in range(m)] for i in range(n)]
        return f, g, plan, math.fsum(math.fsum(row) for row in plan)

    f, g = [0.0] * n, [0.0] * m
    f, g, plan, total = fixed_point(0.0, f, g)
    if top > 0 and mass >= top * (1 - 1e-12):
        lo = hi = 0.0
    elif total > mass:
        hi, step = 0.0, epsilon
        while True:
            lo = -step
            f, g, plan, total = fixed_point(lo, f, g)
            if total <= mass:
                break
            step *= 2
    else:
        lo, step = 0.0, epsilon
        while True:
            hi = step
            f, g, plan, total = fixed_point(hi, f, g)
            if total >= mass:
                break
            step *= 2
    for _ in range(200):
        beta = 0.5 * (lo + hi)
        f, g, plan, total = fixed_point(beta, f, g)
        if total > mass:
            hi = beta
        else:
            lo = beta
        if abs(total - mass) <= 1e-12 * mass:
            break
    value = math.fsum(cost[i][j] * plan[i][j] + epsilon * plan[i][j] * (math.log(plan[i][j]) - 1)
                      for i in range(n) for j in range(m) if plan[i][j] > 0)
    return value


class Pipeline(unittest.TestCase):
    def test_analytic(self):
        p=solve([[0,0],[0,0]],[.25,.75],[.4,.6])["plan"]
        for i,a in enumerate((.25,.75)):
            for j,b in enumerate((.4,.6)):
                self.assertAlmostEqual(p[i][j],a*b,places=10)

    def test_cost_offsets(self):
        row=fixture(7,5)
        from masslab import distances
        c=distances(row)
        p=solve(c,row["a"],row["b"])
        q=solve([[v+3*i-2*j for j,v in enumerate(r)] for i,r in enumerate(c)],row["a"],row["b"])
        for u,v in zip(sum(p["plan"],[]),sum(q["plan"],[])):
            self.assertAlmostEqual(u,v,places=9)

    def test_limit(self):
        result=solve([[0,20],[2,0]],[.2,.8],[.5,.5],epsilon=.1,limit=1)
        self.assertFalse(result["converged"])

    def test_reject(self):
        for a in ([0,1],[-1,2],[math.nan,1],[.3,.3]):
            with self.assertRaises(ValueError):
                solve([[0,1],[1,0]],a,[.5,.5])

    def test_nonfinite_internal_rejected(self):
        with self.assertRaises(ValueError):
            solve([[1e308,1e308],[1e308,1e308]],[.5,.5],[.5,.5],.3)

    def test_gradient(self):
        row=fixture(4,3)
        h=1e-5
        exact=evaluate(row)["gradient"]
        finite=(evaluate(row,h)["value"]-evaluate(row,-h)["value"])/(2*h)
        self.assertAlmostEqual(exact,finite,places=7)

    def test_cut_matrix(self):
        raw=(json.dumps(fixture(2,3),ensure_ascii=False)+"\n").encode()
        for cut in range(len(raw)+1):
            p=Reader()
            self.assertEqual(p.feed(raw[:cut])+p.feed(raw[cut:],True),[fixture(2,3)])

    def test_truncated_and_duplicate(self):
        for raw in (b'{"id":"a","id":"b"}\n',b'{"id":'):
            with self.assertRaises(ValueError):
                Reader().feed(raw,True)

    def test_train_restore(self):
        model=dict(theta=0.,velocity=0.,iteration=0)
        batch=[fixture(4,3,k) for k in (17,18)]
        one=step(model,batch,1)
        self.assertEqual(one,step(model,batch,2))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"model.json"
            save(one,path)
            self.assertEqual(step(json.loads(path.read_text()),batch),step(one,batch))
        with self.assertRaises(ValueError):
            step(model,[batch[0],batch[0]])

    def assert_partial(self, result, a, b, mass, tol=1e-9):
        plan = result["plan"]
        n, m = len(a), len(b)
        rows = [math.fsum(row) for row in plan]
        cols = [math.fsum(plan[i][j] for i in range(n)) for j in range(m)]
        self.assertTrue(result["converged"])
        self.assertLessEqual(abs(result["matched"] - mass), tol * max(1.0, mass))
        for i in range(n):
            self.assertLessEqual(rows[i], a[i] + tol)
            self.assertGreaterEqual(rows[i], -tol)
            self.assertGreaterEqual(result["leftover"]["source"][i], -tol)
            self.assertAlmostEqual(result["leftover"]["source"][i], a[i] - rows[i], places=7)
        for j in range(m):
            self.assertLessEqual(cols[j], b[j] + tol)
            self.assertGreaterEqual(cols[j], -tol)
            self.assertGreaterEqual(result["leftover"]["target"][j], -tol)
            self.assertAlmostEqual(result["leftover"]["target"][j], b[j] - cols[j], places=7)
        self.assertAlmostEqual(math.fsum(rows) + math.fsum(result["leftover"]["source"]), math.fsum(a), places=7)
        self.assertAlmostEqual(math.fsum(cols) + math.fsum(result["leftover"]["target"]), math.fsum(b), places=7)

    def test_partial_matches_reference(self):
        row = fixture(2, 2, 18)
        c = distances(row)
        for mass in (0.1, 0.3, 0.5, 0.7, 0.9, 1.0):
            result = solve_partial(c, row["a"], row["b"], mass, epsilon=0.3)
            self.assert_partial(result, row["a"], row["b"], mass, tol=1e-8)
            self.assertAlmostEqual(result["value"], reference_partial(c, row["a"], row["b"], 0.3, mass),
                                   delta=1e-9)

    def test_partial_capacity_saturation(self):
        c = distances(fixture(2, 2, 18))
        a, b = [0.6, 0.4], [0.3, 0.7]
        result = solve_partial(c, a, b, 0.8, epsilon=0.3)
        self.assert_partial(result, a, b, 0.8)
        self.assertEqual(result["saturated"], 2)
        self.assertAlmostEqual(sum(result["leftover"]["source"]), 0.2, places=9)
        full = solve_partial(c, a, b, 1.0, epsilon=0.3)
        self.assertEqual(full["saturated"], 4)
        self.assertLess(max(max(full["leftover"]["source"]), max(full["leftover"]["target"])), 1e-9)

    def test_partial_unequal_totals(self):
        c = distances(fixture(5, 4, 18))
        a = [0.3, 0.25, 0.2, 0.15, 0.1]
        b = [0.5, 0.2, 0.15, 0.05]
        for mass in (0.3, 0.5, 0.75, 0.89):
            self.assert_partial(solve_partial(c, a, b, mass, epsilon=0.3), a, b, mass, tol=1e-8)
        edge = solve_partial(c, a, b, 0.9, epsilon=0.3)
        self.assert_partial(edge, a, b, 0.9)
        self.assertAlmostEqual(math.fsum(edge["leftover"]["target"]), 0.0, places=12)
        self.assertAlmostEqual(math.fsum(edge["leftover"]["source"]), 0.1, places=12)
        self.assertEqual(edge["saturated"], 7)
        for mass in (0.900001, 0.95, 1.0):
            with self.assertRaises(ValueError):
                solve_partial(c, a, b, mass, epsilon=0.3)

    def test_partial_zero_and_full_edges(self):
        row = fixture(24, 20, 18)
        c = distances(row)
        zero = solve_partial(c, row["a"], row["b"], 0, epsilon=0.3)
        self.assertTrue(zero["converged"])
        self.assertEqual(zero["matched"], 0.0)
        self.assertEqual(zero["value"], 0.0)
        self.assertEqual(zero["plan"], [[0.0] * 20 for _ in range(24)])
        self.assertEqual(zero["leftover"]["source"], [1 / 24] * 24)
        self.assertEqual(zero["leftover"]["target"], [1 / 20] * 20)
        full = solve_partial(c, row["a"], row["b"], 1.0, epsilon=0.3)
        self.assert_partial(full, row["a"], row["b"], 1.0)
        balanced = solve(c, row["a"], row["b"], epsilon=0.3)
        self.assertAlmostEqual(full["value"], balanced["value"], places=6)
        for u, v in zip(sum(full["plan"], []), sum(balanced["plan"], [])):
            self.assertAlmostEqual(u, v, places=6)
        tiny = solve_partial(c, row["a"], row["b"], 1e-9, epsilon=0.3)
        self.assertTrue(tiny["converged"])
        self.assertLess(abs(tiny["matched"] - 1e-9), 1e-15)
        self.assertNotEqual(tiny["matched"], 0.0)

    def test_partial_rejects_overcommitment(self):
        row = fixture(2, 2, 18)
        c = distances(row)
        with self.assertRaises(ValueError):
            solve_partial(c, row["a"], row["b"], 1.0001, epsilon=0.3)
        with self.assertRaises(ValueError):
            solve_partial(c, row["a"], row["b"], -1.0, epsilon=0.3)
        with self.assertRaises(ValueError):
            solve_partial(c, row["a"], row["b"], math.nan, epsilon=0.3)

    def test_partial_with_record_mass(self):
        row = dict(fixture(4, 3, 17), mass=0.7)
        self.assertEqual(validate(row)["mass"], 0.7)
        outcome = evaluate(row)
        self.assert_partial(outcome, row["a"], row["b"], 0.7)
        self.assertLess(math.fsum(outcome["leftover"]["source"]), 0.31)
        self.assertGreater(math.fsum(outcome["leftover"]["source"]), 0.29)
        with self.assertRaises(ValueError):
            validate(dict(row, mass=1.01))
        broken = dict(row, mass=1.01)
        with self.assertRaises(ValueError):
            evaluate(broken)

    def test_partial_leaves_mass_unmatched_without_renormalising(self):
        row = fixture(6, 5, 18)
        c = distances(row)
        full = solve_partial(c, row["a"], row["b"], 1.0, epsilon=0.3)
        part = solve_partial(c, row["a"], row["b"], 0.5, epsilon=0.3)
        self.assertLess(part["matched"], 0.5 + 1e-6)
        self.assertGreater(math.fsum(part["leftover"]["source"]), 0.49)
        self.assertGreater(math.fsum(part["leftover"]["target"]), 0.49)
        self.assertNotAlmostEqual(part["plan"][0][0], full["plan"][0][0], places=2)

    def test_partial_training_reference_update(self):
        row = dict(fixture(2, 2, 18), mass=0.7)
        cost = distances(row)
        value = reference_partial(cost, row["a"], row["b"], 0.3, 0.7)
        self.assertLess(abs(evaluate(row)["value"] - value), 1e-7)
        model = dict(theta=0., velocity=0., iteration=0)
        update = step(model, [row], rate=0.01)
        self.assertLess(abs(update["theta"] - (-0.01 * evaluate(row)["gradient"])), 1e-7)
        self.assertLess(abs(update["velocity"] - evaluate(row)["gradient"]), 1e-7)

    def test_partial_unconverged_not_published(self):
        row = dict(fixture(24, 20, 18), mass=0.7)
        result = solve_partial(distances(row), row["a"], row["b"], 0.7, epsilon=0.3, limit=1)
        self.assertFalse(result["converged"])
        self.assertLess(result["iterations"], 2)
        from unittest import mock
        from masslab import solve_partial as real
        model = dict(theta=0., velocity=0., iteration=0)
        snapshot = dict(model)
        with mock.patch("masslab.solve_partial",
                        lambda *args, **kw: dict(real(*args, limit=1), converged=False)):
            with self.assertRaises(ValueError):
                step(model, [row])
        self.assertEqual(model, snapshot)

if __name__=="__main__":
    unittest.main()
