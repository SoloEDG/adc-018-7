import json
import math
import statistics
import time
import resource
from masslab import distances, evaluate, fixture, solve_partial, step


def numeric_phases():
    """Three numerical stages of the specified partial-match case."""
    row = dict(fixture(24, 20, 18), mass=0.7)
    cost = distances(row)
    phases = {}

    start = time.perf_counter_ns()
    single = solve_partial(cost, row["a"], row["b"], 0.7, epsilon=0.3)
    phases["solve_ns"] = time.perf_counter_ns() - start

    start = time.perf_counter_ns()
    outcome = evaluate(row)
    phases["evaluate_ns"] = time.perf_counter_ns() - start

    model = dict(theta=0., velocity=0., iteration=0)
    start = time.perf_counter_ns()
    update = step(model, [row])
    phases["step_ns"] = time.perf_counter_ns() - start
    return phases, single, outcome, update


def main():
    row = fixture(128, 96)
    runs = []
    for _ in range(5):
        start = time.perf_counter_ns()
        result = evaluate(row)
        runs.append(time.perf_counter_ns() - start)
    model = dict(theta=0., velocity=0., iteration=0)
    batch = [dict(fixture(12, 9, k), mass=0.7) for k in range(18, 22)]
    one = step(model, batch, 1)
    three = step(model, batch, 3)
    assert one == three

    phases = []
    details = None
    for _ in range(9):
        timing, single, outcome, update = numeric_phases()
        phases.append(timing)
        details = (single, outcome, update)
    single, outcome, update = details
    medians = {name: statistics.median([p[name] for p in phases]) for name in phases[0]}
    total_median = statistics.median(
        [p["solve_ns"] + p["evaluate_ns"] + p["step_ns"] for p in phases])

    print(json.dumps(dict(shape=[128, 96], times_ns=runs, median_ns=statistics.median(runs),
                         residual=result["residual"], converged=result["converged"],
                         rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                         multiprocess_exact=one == three,
                         partial=dict(shape=[24, 20], seed=18, mass=0.7, epsilon=0.3,
                                      phase_median_ns=medians, total_median_ns=total_median,
                                      limit_ns=147710000,
                                      within_limit=total_median <= 147710000,
                                      matched=single["matched"], saturated=single["saturated"],
                                      slack_source=math.fsum(single["leftover"]["source"]),
                                      slack_target=math.fsum(single["leftover"]["target"]),
                                      residual=single["residual"],
                                      converged=outcome["converged"],
                                      theta=update["theta"], velocity=update["velocity"])),
                    indent=2))


if __name__ == "__main__":
    main()
