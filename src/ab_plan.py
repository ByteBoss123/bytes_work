"""A/B test plan for rolling out profile-based recommendations to first-time
visitors, sized from the measured offline effect (no assumed rates).

Primary metric: share of first-time customers who rent an item shown in their
top-10 recommendations ("hit"). Offline test window values are used as the
planning baseline and effect; the live rate will differ, so the plan also
reports the minimum detectable effect for a range of sample sizes.
Guardrail: expected misfit rate of recommended items (from item fit history).
"""
import json

import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from config import OUT


def main():
    m = json.load(open(OUT / "recs_metrics.json"))
    p0 = m["test"]["popularity"]["first_time"]["hit"]
    p1 = m["test"]["segment_routed_accuracy"]["first_time"]["hit"]
    power = NormalIndPower()
    es = proportion_effectsize(p1, p0)
    n = power.solve_power(effect_size=abs(es), alpha=0.05, power=0.8, ratio=1.0, alternative="two-sided")
    mde = []
    for n_arm in [5_000, 10_000, 25_000, 50_000, 100_000]:
        h = power.solve_power(nobs1=n_arm, alpha=0.05, power=0.8, ratio=1.0, alternative="two-sided")
        # invert Cohen's h to a rate above p0
        p = np.sin(np.arcsin(np.sqrt(p0)) + h / 2) ** 2
        mde.append({"users_per_arm": n_arm, "mde_absolute": round(p - p0, 5),
                    "mde_relative": round((p - p0) / p0, 4)})
    plan = {
        "baseline_hit_rate_popularity": p0,
        "treatment_hit_rate_profile_recs": p1,
        "measured_relative_lift": round((p1 - p0) / p0, 4),
        "users_per_arm_for_80pct_power": int(np.ceil(n)),
        "alpha": 0.05, "power": 0.8, "test": "two-sided two-proportion z-test",
        "mde_table": mde,
        "guardrail": "expected misfit of recommended items must not rise > 1pp vs control",
        "randomization_unit": "customer (first visit), sticky assignment",
        "first_time_users_in_offline_test_window": m["first_time_users"],
    }
    (OUT / "ab_plan.json").write_text(json.dumps(plan, indent=2))
    pd.DataFrame(mde).to_csv(OUT / "ab_mde_table.csv", index=False)
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
