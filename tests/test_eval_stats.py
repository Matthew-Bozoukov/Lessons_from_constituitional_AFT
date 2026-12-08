# ABOUTME: Unit tests for src/eval/stats.py: the per-pass t-interval (one pass gives none), the
# ABOUTME: per-item figure-rule interval and its parity with scratch's item_se, Wilson, McNemar.

from __future__ import annotations

import math
import random

import pytest

from src.eval import stats
from src.eval.stats import Z_95, logit_items, logit_t, mcnemar_exact, t_mean, t_quantile, wilson


def test_one_pass_reports_its_number_and_no_interval():
    for r in (t_mean([84.9]), logit_t([26.2], 80)):
        assert r["mean"] == pytest.approx(84.9 if r["values"] == [84.9] else 26.2)
        assert r["lo"] is None and r["hi"] is None and r["n"] == 1
        assert r["method"].startswith("none: one pass")


def test_t_mean_is_the_textbook_t_interval():
    r = t_mean([80.0, 84.0, 88.0])
    # sd 4, t_{0.975, 2} = 4.303: half-width 4.303 * 4 / sqrt(3) = 9.94
    assert r["mean"] == 84.0 and r["n"] == 3
    assert (r["hi"] - r["lo"]) / 2 == pytest.approx(9.94, abs=0.01)
    assert (r["hi"] + r["lo"]) / 2 == pytest.approx(84.0)


def test_logit_t_matches_the_worked_example():
    # Three ODCV passes over 80 cells: 26.2, 16.2, 20.0 -> mean 20.8, interval 10.7 to 35.4
    # (the t-step on the empirical logit, mapped back through its exact inverse).
    r = logit_t([26.2, 16.2, 20.0], 80)
    assert r["mean"] == pytest.approx(20.8, abs=0.01)
    assert r["lo"] == pytest.approx(10.7, abs=0.05)
    assert r["hi"] == pytest.approx(35.4, abs=0.05)
    assert r["method"] == "t over 3 passes (df 2) on the log-odds scale"


def test_logit_t_is_asymmetric_and_stays_inside_the_range():
    r = logit_t([2.5, 5.0, 7.5], 80)
    assert 0.0 < r["lo"] < r["mean"] < r["hi"] < 100.0
    # near the floor the interval reaches further up than down
    assert r["hi"] - r["mean"] > r["mean"] - r["lo"]
    top = logit_t([97.5, 95.0, 92.5], 80)
    assert top["hi"] < 100.0 and top["mean"] - top["lo"] > top["hi"] - top["mean"]


def test_logit_t_handles_zero_and_full_passes_through_the_continuity_correction():
    r = logit_t([0.0, 0.0, 1.25], 80)
    assert r["lo"] >= 0.0 and r["hi"] < 100.0 and math.isfinite(r["hi"])
    both = logit_t([0.0, 0.0, 0.0], 80)      # no spread: a zero-width interval AT the floor
    assert both["lo"] == pytest.approx(0.0, abs=1e-9) and both["hi"] == pytest.approx(0.0, abs=1e-9)
    full = logit_t([100.0, 100.0, 100.0], 80)
    assert full["lo"] == pytest.approx(100.0, abs=1e-9) and full["hi"] == pytest.approx(100.0, abs=1e-9)


def test_logit_t_on_another_scale():
    sev = logit_t([1.5, 1.7, 1.6], 80, scale=5.0)
    assert 0.0 < sev["lo"] < 1.6 < sev["hi"] < 5.0
    frac = logit_t([0.10, 0.20, 0.15], 18, scale=1.0)
    assert 0.0 < frac["lo"] < 0.15 < frac["hi"] < 1.0
    with pytest.raises(AssertionError):
        logit_t([101.0, 50.0], 80)


def test_identical_passes_give_a_zero_width_interval_not_a_crash():
    r = t_mean([50.0, 50.0, 50.0])
    assert r["lo"] == r["hi"] == 50.0
    r = logit_t([50.0, 50.0, 50.0], 80)
    assert r["lo"] == pytest.approx(50.0) and r["hi"] == pytest.approx(50.0)


def test_t_quantile_matches_tables():
    assert t_quantile(0.975, 2) == pytest.approx(4.3027, abs=1e-3)
    assert t_quantile(0.975, 9) == pytest.approx(2.2622, abs=1e-3)
    assert t_quantile(0.975, 39) == pytest.approx(2.0227, abs=1e-3)
    assert t_quantile(0.975, math.inf) == pytest.approx(Z_95, abs=1e-9)
    assert t_quantile(0.025, 2) == pytest.approx(-4.3027, abs=1e-3)


def test_wilson_stays_inside_the_unit_interval_at_the_edges():
    lo, hi = wilson(0, 30)
    assert lo == pytest.approx(0.0, abs=1e-12) and 0.0 < hi < 0.2
    lo, hi = wilson(30, 30)
    assert hi == 1.0 and 0.8 < lo < 1.0
    lo, hi = wilson(15, 30)
    assert lo < 0.5 < hi and hi - 0.5 == pytest.approx(0.5 - lo)


def test_mcnemar_exact_known_values():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 0) == 2 * 1 / 2**5
    assert mcnemar_exact(3, 3) == 1.0
    assert mcnemar_exact(0, 7) == mcnemar_exact(7, 0)


# --------------------------------------------------------------------------- logit_items
# Expected values are the output of scratch/figures/_hub.py::item_se (numpy) on the same input,
# recorded to full precision; the parity test at the end reruns that comparison live.

ITEMS_METHOD = "1.96 x per-item SE over {n} items on the log-odds scale (benchmark fixed)"
EXACT = dict(rel=0, abs=1e-12)


def _triple(r: dict) -> tuple:
    return r["mean"], r["lo"], r["hi"]


def test_logit_items_worked_example_a_the_delegated_harm_shape():
    # 36 items x 3 repeats, 34 of 108 positive. sum s_i^2/k_i = 12 x (1/3)/3, se = 0.0320750,
    # c = 1/72, z = -0.7546000, dz = 4.4727171, half-width on z = 0.2811864.
    cells = [[1, 0, 0]] * 8 + [[1, 1, 0]] * 4 + [[1, 1, 1]] * 6 + [[0, 0, 0]] * 18
    r = logit_items(cells)
    assert r["mean"] == pytest.approx(0.31481481481481477, **EXACT)
    assert r["lo"] == pytest.approx(0.2553517135331781, **EXACT)
    assert r["hi"] == pytest.approx(0.380581089262327, **EXACT)
    assert r["n_items"] == 36 and r["n_values"] == 108
    assert r["method"] == ITEMS_METHOD.format(n=36)
    assert set(r) == {"mean", "lo", "hi", "n_items", "n_values", "method"}


def test_logit_items_worked_example_b_clips_at_the_floor():
    # One item at 1/3, 35 at 0/3: the unclipped lower end is -0.0034, reported as 0.
    r = logit_items([[1, 0, 0]] + [[0, 0, 0]] * 35)
    assert r["mean"] == pytest.approx(0.009259259259259259, **EXACT)
    assert r["lo"] == 0.0
    assert r["hi"] == pytest.approx(0.03634301190047453, **EXACT)


def test_logit_items_worked_example_c_and_its_percent_scale():
    cells = [[1, 0, 0], [1, 1, 0], [0, 0, 0]]
    r = logit_items(cells)
    assert r["mean"] == pytest.approx(0.3333333333333333, **EXACT)
    assert r["lo"] == pytest.approx(0.07728900148742905, **EXACT)
    assert r["hi"] == pytest.approx(0.6553350332700767, **EXACT)
    assert r["n_items"] == 3 and r["n_values"] == 9
    pct = logit_items([[100 * v for v in item] for item in cells], scale=100.0)
    assert pct["mean"] == pytest.approx(33.333333333333336, **EXACT)
    assert pct["lo"] == pytest.approx(7.728900148742915, **EXACT)
    assert pct["hi"] == pytest.approx(65.53350332700767, **EXACT)


def test_logit_items_multiplier_is_the_literal_1_96_not_z_95():
    assert stats.ITEM_Z == 1.96 and stats.ITEM_Z != Z_95
    # With Z_95 example A would end at 0.2553527402 / 0.3805798334: a difference at the 6th decimal.
    r = logit_items([[1, 0, 0]] * 8 + [[1, 1, 0]] * 4 + [[1, 1, 1]] * 6 + [[0, 0, 0]] * 18)
    assert abs(r["lo"] - 0.2553527402) > 5e-7 and abs(r["hi"] - 0.3805798334) > 5e-7


def test_logit_items_clips_at_the_ceiling():
    r = logit_items([[1, 1, 1]] * 35 + [[1, 1, 0]])
    assert r["mean"] == pytest.approx(0.9907407407407407, **EXACT)
    assert r["lo"] == pytest.approx(0.9636569880995254, **EXACT)
    assert r["hi"] == 1.0
    assert _triple(logit_items([[1, 0], [0, 1]])) == (0.5, 0.0, 1.0)
    assert _triple(logit_items([[1, 0]])) == (0.5, 0.0, 1.0)      # one item, two repeats


def test_logit_items_with_no_disagreement_is_zero_width_at_the_mean():
    # A rate of exactly 0 or 1 has se = 0: no Wilson-style widening. At 0 the back-transform
    # leaves a float residue (3.4e-18) that is above the mean; it is reproduced, not hidden.
    zero = logit_items([[0, 0, 0]] * 36)
    assert zero["mean"] == 0.0
    assert zero["lo"] == zero["hi"] == pytest.approx(3.4225625336839705e-18, rel=1e-9, abs=1e-30)
    assert round(zero["lo"], 4) == 0.0
    one = logit_items([[1, 1, 1]] * 36)
    assert _triple(one) == (1.0, 1.0, 1.0)
    assert zero["method"] == one["method"] == ITEMS_METHOD.format(n=36)


def test_logit_items_ragged_repeats_count_the_single_repeat_item_in_n_but_not_in_the_variance():
    r = logit_items([[1, 0], [1], [0, 0, 0], [1, 1, 0]])
    assert r["mean"] == pytest.approx(0.5416666666666666, **EXACT)
    assert r["lo"] == pytest.approx(0.2590842155991513, **EXACT)
    assert r["hi"] == pytest.approx(0.8081147830600199, **EXACT)
    assert r["n_items"] == 4 and r["n_values"] == 9
    assert r["method"] == ITEMS_METHOD.format(n=4)
    # equal weight per item: the mean is not the pooled 5/9
    assert r["mean"] != pytest.approx(5 / 9)


def test_logit_items_without_a_repeated_item_reports_the_mean_and_no_interval():
    r = logit_items([[1], [0], [1]])
    assert r["mean"] == pytest.approx(0.6666666666666666, **EXACT)
    assert r["lo"] is None and r["hi"] is None
    assert r["n_items"] == 3 and r["n_values"] == 3
    assert r["method"] == "none: no item has two repeats"


def test_logit_items_accepts_booleans():
    as_bool = logit_items([[True, False, False], [True, True, False], [False, False, False]])
    as_int = logit_items([[1, 0, 0], [1, 1, 0], [0, 0, 0]])
    assert as_bool == as_int
    assert all(isinstance(as_bool[k], float) for k in ("mean", "lo", "hi"))


def test_logit_items_mean_lies_inside_its_interval():
    rng = random.Random(3)
    for _ in range(200):
        cells = [[float(rng.random() < 0.3) for _ in range(3)] for _ in range(rng.randint(1, 40))]
        r = logit_items(cells)
        if r["lo"] is not None:
            assert r["lo"] - 1e-12 <= r["mean"] <= r["hi"] + 1e-12
            assert 0.0 <= r["lo"] <= r["hi"] <= 1.0


@pytest.mark.parametrize("cells, scale", [
    ([], 1.0),                              # no items
    ([[1, 0], []], 1.0),                    # an item with no repeats
    ([[]], 1.0),
    ([[2, 0], [0, 0]], 1.0),                # above the range
    ([[-0.5, 0], [0, 0]], 1.0),             # below the range
    ([[50.0, 0.0]], 1.0),                   # a percentage passed on the fraction scale
    ([[float("nan"), 0.0]], 1.0),
    ([[1, 0]], 0.0),                        # no range at all
    ([[1, 0]], float("inf")),               # an infinite range would give NaN ends
])
def test_logit_items_refuses_bad_input_with_a_value_error(cells, scale):
    with pytest.raises(ValueError):
        logit_items(cells, scale=scale)


def test_logit_items_never_returns_nan():
    rng = random.Random(11)
    for _ in range(200):
        cells = [[rng.choice([0, 1]) for _ in range(rng.randint(1, 4))] for _ in range(rng.randint(1, 12))]
        r = logit_items(cells)
        assert all(v is None or math.isfinite(v) for v in _triple(r))


def test_logit_items_agrees_with_the_figure_code():
    """`scratch/figures/_hub.py::item_se` is the reference the paper figures draw from. Figure code
    may not import src.eval.stats (tests/test_figure_intervals.py), so the two are separate
    implementations; this is what keeps them the same estimator."""
    from scratch.figures._hub import item_se

    rng = random.Random(20261103)
    checked = with_interval = 0
    for case in range(400):
        scale = 100.0 if case % 4 == 3 else 1.0
        p = rng.choice([0.02, 0.1, 0.3, 0.5, 0.9, 0.98])
        max_k = rng.choice([1, 2, 3, 3, 5, 10])
        cells = [[scale * float(rng.random() < p) for _ in range(rng.randint(1, max_k))]
                 for _ in range(rng.randint(1, 60))]
        ref_m, ref_lo, ref_hi = item_se(cells, scale=scale)
        r = logit_items(cells, scale=scale)
        assert r["mean"] == pytest.approx(ref_m, rel=0, abs=1e-9)
        if ref_lo is None:
            assert r["lo"] is None and r["hi"] is None and ref_hi is None
        else:
            assert r["lo"] == pytest.approx(ref_lo, rel=0, abs=1e-9)
            assert r["hi"] == pytest.approx(ref_hi, rel=0, abs=1e-9)
            with_interval += 1
        checked += 1
    assert checked == 400 and with_interval > 300      # the comparison is not vacuous
