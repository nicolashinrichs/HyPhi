"""
Statistics for hyperscanning data nested as dyad, trial and window.

* Permutation tests that permute condition labels within each dyad, trial by trial.
* Linear mixed-effects models (statsmodels) with a random intercept per dyad and, optionally, a
  variance component per trial.
* Cohen's d, for two samples and per window.
* The number of dyads needed to detect an effect of a given size.
* Conversion of arrays of shape ``(n_freq, n_trials, n_windows)`` to long-form tables.

With few dyads the tests have little power; :func:`required_sample_size` gives the number needed for an
effect at alpha=0.05 and power=0.80. ``experiments/scripts/hyper_ccor_ragg_frc.py`` holds the earlier
tests, which pool all windows.

Years: 2026
"""

# %% Import
from __future__ import annotations

import logging
import math
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from scipy.stats import energy_distance

from hyphi._optional import needs_extra

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

# %% Set global vars & paths >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o
logger = logging.getLogger(__name__)

# Entropy arrays are nested (n_freq, n_trials, n_windows).
_ENTROPY_NDIM = 3
# Standard deviation below this is treated as zero (return d = 0 instead of dividing).
_SD_FLOOR = 1e-15
# A sample variance (ddof=1) needs at least this many observations.
_MIN_SAMPLES_FOR_VARIANCE = 2
# At least this many distinct conditions are needed to form a pairwise contrast.
_MIN_CONDITIONS = 2

__all__ = [
    "cohens_d",
    "cohens_d_timeseries",
    "energy_distance_hierarchical",
    "entropy_to_long_df",
    "hierarchical_permutation_test",
    "mixed_effects_test",
    "required_sample_size",
]


# %% Functions >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o


# ---------------------
# Data reshaping
# ---------------------


def entropy_to_long_df(
    entropy_by_dyad_condition: Mapping[Any, Mapping[Any, np.ndarray]],
    freq_bands: list[str] | None = None,
    value_col: str = "entropy",
) -> pd.DataFrame:
    """
    Reshape nested per-dyad, per-condition entropy arrays to a long dataframe.

    Parameters
    ----------
    entropy_by_dyad_condition : mapping
        ``{dyad_id: {condition: np.ndarray of shape (n_freq, n_trials, n_windows)}}``.
    freq_bands : list[str], optional
        Names for the frequency axis.  If ``None``, integer indices are used.
    value_col : str
        Name of the resulting value column.

    Returns
    -------
    pd.DataFrame
        Long-form dataframe with columns
        ``[dyad, condition, freq, trial, trial_id, window, value_col]``.

    Notes
    -----
    The ``trial_id`` column is ``f"{dyad}__{condition}__{trial}"``, because the trial index restarts
    at 0 in every condition. The permutation tests use it as the block. There should be one
    recording per dyad and condition.

    """
    rows = []
    for dyad, by_cond in entropy_by_dyad_condition.items():
        for cond, arr in by_cond.items():
            if arr.ndim != _ENTROPY_NDIM:
                msg = f"Expected (n_freq, n_trials, n_windows) for dyad={dyad} cond={cond}, got shape {arr.shape}."
                raise ValueError(msg)
            n_freq, n_trials, n_windows = arr.shape
            if freq_bands is not None and len(freq_bands) != n_freq:
                msg = f"freq_bands has {len(freq_bands)} names but arrays have {n_freq} frequency rows."
                raise ValueError(msg)
            for f in range(n_freq):
                band = freq_bands[f] if freq_bands is not None else f
                for t in range(n_trials):
                    for w in range(n_windows):
                        rows.append(
                            {
                                "dyad": dyad,
                                "condition": cond,
                                "freq": band,
                                "trial": t,
                                "trial_id": f"{dyad}__{cond}__{t}",
                                "window": w,
                                value_col: float(arr[f, t, w]),
                            }
                        )
    return pd.DataFrame(rows)


# ---------------------
# Effect sizes
# ---------------------


def cohens_d(group_a: np.ndarray, group_b: np.ndarray, paired: bool = False) -> float:
    """
    Compute Cohen's d effect size between two samples.

    Parameters
    ----------
    group_a, group_b : np.ndarray
        1-D arrays of observations.  Positive d means ``group_a > group_b``.
    paired : bool
        If True, compute the paired-sample effect size ``mean(a - b) / sd(a - b)``.

    Returns
    -------
    float
        Cohen's d.  Returns ``0.0`` if the denominator is numerically zero or
        if either sample has fewer than two observations (for the pooled case).

    """
    a = np.asarray(group_a, dtype=float).ravel()
    b = np.asarray(group_b, dtype=float).ravel()

    if paired:
        if len(a) != len(b):
            raise ValueError("Paired Cohen's d requires equal-length arrays.")
        diff = a - b
        sd = float(np.std(diff, ddof=1))
        if sd < _SD_FLOOR:
            return 0.0
        return float(np.mean(diff) / sd)

    na, nb = len(a), len(b)
    if na < _MIN_SAMPLES_FOR_VARIANCE or nb < _MIN_SAMPLES_FOR_VARIANCE:
        return 0.0
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_sd = float(np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2)))
    if pooled_sd < _SD_FLOOR:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_sd)


def cohens_d_timeseries(arr_a: np.ndarray, arr_b: np.ndarray, axis: int = 0) -> np.ndarray:
    """
    Cohen's d computed independently at each index along the non-``axis`` axes.

    For example the effect size between two conditions in every window.

    Parameters
    ----------
    arr_a, arr_b : np.ndarray
        Arrays whose axis ``axis`` is the observation (sample) axis.  All other
        axes are treated as independent comparison points (e.g., windows or
        frequency bins) and must match between the two arrays.
    axis : int
        Sample-stacking axis.

    Returns
    -------
    np.ndarray
        Cohen's d with the ``axis`` dimension collapsed.

    """
    a = np.moveaxis(np.asarray(arr_a, dtype=float), axis, 0)
    b = np.moveaxis(np.asarray(arr_b, dtype=float), axis, 0)
    if a.shape[1:] != b.shape[1:]:
        raise ValueError(f"Non-sample axes must match; got {a.shape[1:]} vs {b.shape[1:]}")

    na, nb = a.shape[0], b.shape[0]
    mean_a = a.mean(axis=0)
    mean_b = b.mean(axis=0)
    var_a = a.var(axis=0, ddof=1) if na > 1 else np.zeros_like(mean_a)
    var_b = b.var(axis=0, ddof=1) if nb > 1 else np.zeros_like(mean_b)
    pooled_sd = np.sqrt(((na - 1) * var_a + (nb - 1) * var_b) / max(na + nb - 2, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pooled_sd > _SD_FLOOR, (mean_a - mean_b) / pooled_sd, 0.0)


# ---------------------
# Mixed-effects
# ---------------------


def mixed_effects_test(
    data: pd.DataFrame,
    formula: str,
    groups: str,
    re_formula: str | None = None,
    vc_formula: dict | None = None,
    reml: bool = True,
):
    """
    Fit a linear mixed-effects model with dyad-level random intercept.

    Pass ``groups="dyad"`` for a random intercept per dyad, and optionally
    ``vc_formula={"trial": "0 + C(trial_id)"}`` for a variance component per trial within each dyad.

    Parameters
    ----------
    data : pd.DataFrame
        Long-form data.
    formula : str
        Patsy fixed-effects formula (e.g. ``"entropy ~ C(condition)"``).
    groups : str
        Column holding the top-level grouping variable (e.g. ``"dyad"``).
    re_formula : str, optional
        Random-effects formula for the group level.  Defaults to ``"1"``
        (random intercept only).
    vc_formula : dict, optional
        Variance-component formula for nested random effects,
        e.g. ``{"trial": "0 + C(trial_id)"}``.
    reml : bool
        Whether to fit by REML (default) or ML.

    Returns
    -------
    statsmodels.regression.mixed_linear_model.MixedLMResults
        Fitted-model results object.

    Examples
    --------
    >>> # data: long-form with columns entropy, condition, dyad, trial_id
    >>> result = mixed_effects_test(
    ...     data,
    ...     formula="entropy ~ C(condition)",
    ...     groups="dyad",
    ...     vc_formula={"trial": "0 + C(trial_id)"},
    ... )
    >>> print(result.summary())

    """
    with needs_extra("stats"):
        import statsmodels.formula.api as smf  # noqa: PLC0415

    if re_formula is None:
        re_formula = "1"

    model = smf.mixedlm(
        formula=formula,
        data=data,
        groups=data[groups],
        re_formula=re_formula,
        vc_formula=vc_formula,
    )
    return model.fit(reml=reml)


# ---------------------
# Hierarchical permutation tests
# ---------------------


def _default_test_stat(df: pd.DataFrame, value_col: str, condition_col: str) -> float:
    """
    Multi-group test statistic: sum of squared pairwise mean differences.

    For two groups this is ``|mean_a - mean_b|²``. It is never negative, so use ``tail="right"``.
    """
    conditions = np.unique(df[condition_col].values)
    means = {str(c): df.loc[df[condition_col] == c, value_col].mean() for c in conditions}
    total = 0.0
    for i in range(len(conditions)):
        for j in range(i + 1, len(conditions)):
            total += (means[str(conditions[i])] - means[str(conditions[j])]) ** 2
    return float(total)


# With fewer arrangements of the labels than this, no p-value below 0.05 is possible.
_MIN_PERMUTATION_SPACE = 20


def _validate_hierarchical_input(
    data: pd.DataFrame, value_col: str, condition_col: str, dyad_col: str, trial_col: str
) -> None:
    """Refuse input that the permutation test cannot use."""
    required = {value_col, condition_col, dyad_col, trial_col}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if len(data) == 0:
        raise ValueError("Empty data: the hierarchical permutation test needs at least one row.")

    # A missing condition makes the statistic NaN and the p-value minimal, a missing value is
    # dropped by the mean, and rows without a dyad or trial are never permuted.
    for col in (condition_col, value_col, dyad_col, trial_col):
        if data[col].isna().any():
            raise ValueError(f"Column '{col}' contains missing values; drop or impute them first.")
    # isna() is False for infinite values.
    if not np.isfinite(data[value_col].to_numpy(dtype=float)).all():
        raise ValueError(f"Column '{value_col}' contains non-finite values (inf); clean them first.")

    # Each block of dyad and trial must have one condition.
    conds_per_trial = data.groupby([dyad_col, trial_col])[condition_col].nunique()
    if (conds_per_trial > 1).any():
        offending = conds_per_trial[conds_per_trial > 1].index.tolist()[:5]
        raise ValueError(
            f"trial ids must uniquely identify a trial within each dyad, but these "
            f"(dyad, trial) blocks carry more than one condition: {offending}. "
            f"Use a trial id that does not restart per condition "
            f"(e.g. the trial_id produced by entropy_to_long_df)."
        )

    _check_permutation_design(data, condition_col, dyad_col, trial_col)


def _check_permutation_design(data: pd.DataFrame, condition_col: str, dyad_col: str, trial_col: str) -> None:
    """Refuse a design without conditions to permute within a dyad; warn when it is too small."""
    # If every dyad has one condition only, each permutation is the identity and p is always 1.
    conds_per_dyad = data.groupby(dyad_col)[condition_col].nunique()
    if not (conds_per_dyad > 1).any():
        raise ValueError(
            "No dyad carries more than one condition, so within-dyad permutation cannot alter "
            "any label and the test is vacuous (p is always 1.0). This within-dyad test needs "
            "each dyad measured under multiple conditions; for a between-subjects design use a "
            "test that permutes across dyads."
        )

    # The smallest possible p-value is about 1 / (number of arrangements over all dyads).
    n_arrangements = 1
    for _, d_df in data.groupby(dyad_col):
        counts = d_df.drop_duplicates(subset=[trial_col])[condition_col].value_counts().to_numpy()
        n_arrangements *= _multinomial(counts)
        if n_arrangements >= _MIN_PERMUTATION_SPACE:
            return
    warnings.warn(
        f"The within-dyad permutation has only ~{n_arrangements} distinct arrangements, so the "
        f"smallest reachable p-value is ~1/{n_arrangements}; p < 0.05 may be structurally impossible "
        f"regardless of effect size. Increase trials per condition per dyad, or the number of dyads.",
        stacklevel=4,
    )


def _multinomial(counts: np.ndarray) -> int:
    """Count the distinct label arrangements for the given per-condition counts."""
    total = int(counts.sum())
    result = math.factorial(total)
    for c in counts:
        result //= math.factorial(int(c))
    return result


def _permutation_p_value(null_dist: np.ndarray, observed: float, n_perms: int, tail: str) -> float:
    """Add-one permutation p-value (observed included) for the given tail."""
    if tail == "right":
        return float((np.sum(null_dist >= observed) + 1) / (n_perms + 1))
    if tail == "two-sided":
        return float((np.sum(np.abs(null_dist) >= abs(observed)) + 1) / (n_perms + 1))
    raise ValueError(f"Unknown tail: {tail!r}")


def hierarchical_permutation_test(
    data: pd.DataFrame,
    value_col: str,
    condition_col: str,
    dyad_col: str = "dyad",
    trial_col: str = "trial_id",
    n_perms: int = 2000,
    test_stat_fn: Callable[[pd.DataFrame, str, str], float] | None = None,
    seed: int = 42,
    tail: str = "right",
) -> dict[str, Any]:
    """
    Permutation test for data nested as dyad, trial and window.

    The condition labels are permuted within each dyad, trial by trial: all rows of a trial keep one
    label. This treats the trials of a dyad as exchangeable between conditions if there is no effect.

    Parameters
    ----------
    data : pd.DataFrame
        Long-form data containing ``value_col``, ``condition_col``,
        ``dyad_col`` and ``trial_col``.
    value_col : str
        Response variable column.
    condition_col : str
        Condition label permuted at the trial level.
    dyad_col : str
        Top-level grouping column; permutation stays within each dyad.
    trial_col : str
        Trial identifier; within a dyad, all rows sharing this value are a
        block that keeps a single condition label.
    n_perms : int
        Number of permutations.
    test_stat_fn : callable, optional
        ``(df, value_col, condition_col) -> float``.  Defaults to
        :func:`_default_test_stat` (sum of squared pairwise mean differences).
    seed : int
        RNG seed for reproducibility.
    tail : {"right", "two-sided"}
        ``"right"`` for statistics that are never negative, such as the default; ``"two-sided"`` for
        statistics of either sign.

    Returns
    -------
    dict
        Keys: ``observed_stat``, ``null_distribution``, ``p_value``,
        ``n_perms``, ``n_dyads``, ``n_trials_per_dyad``, ``tail``.
        ``n_trials_per_dyad`` counts the trials of a dyad over all conditions (8 for 4 trials in
        each of 2 conditions).

    """
    if n_perms < 1:
        raise ValueError(f"n_perms must be >= 1 (got {n_perms}); cannot estimate a p-value from zero permutations.")

    _validate_hierarchical_input(data, value_col, condition_col, dyad_col, trial_col)

    # The code below uses row positions.
    data = data.reset_index(drop=True)

    if test_stat_fn is None:
        test_stat_fn = _default_test_stat

    rng = np.random.default_rng(seed)
    observed = float(test_stat_fn(data, value_col, condition_col))
    if not np.isfinite(observed):
        msg = f"Observed test statistic is not finite ({observed}); check '{value_col}' for missing values."
        raise ValueError(msg)

    # Per-dyad: trial ids and the single condition each carries.
    dyad_trial_info: dict[Any, tuple[np.ndarray, np.ndarray]] = {}
    n_trials_per_dyad: dict[Any, int] = {}
    for d, d_df in data.groupby(dyad_col):
        # Sorted, so that the permutations do not depend on the row order.
        trial_ids = np.asarray(sorted(d_df[trial_col].drop_duplicates(), key=str), dtype=object)
        trial_conds = (
            d_df.drop_duplicates(subset=[trial_col]).set_index(trial_col).loc[trial_ids, condition_col].to_numpy()
        )
        dyad_trial_info[d] = (trial_ids, trial_conds)
        n_trials_per_dyad[d] = len(trial_ids)

    trial_to_row_idx: dict[tuple[Any, Any], np.ndarray] = {}
    for (d, t), rows in data.groupby(by=[dyad_col, trial_col]).groups.items():  # ty: ignore[not-iterable]  # grouping by two columns yields 2-tuple keys
        trial_to_row_idx[(d, t)] = np.asarray(rows)

    null_dist = np.empty(n_perms, dtype=float)
    perm_condition = data[condition_col].to_numpy().copy()
    for i in range(n_perms):
        for d, (trial_ids, trial_conds) in dyad_trial_info.items():
            shuffled = rng.permutation(trial_conds)
            for t, new_cond in zip(trial_ids, shuffled, strict=True):
                perm_condition[trial_to_row_idx[(d, t)]] = new_cond
        data_perm = data.assign(**{condition_col: perm_condition})
        null_dist[i] = float(test_stat_fn(data_perm, value_col, condition_col))

    p_value = _permutation_p_value(null_dist, observed, n_perms, tail)

    return {
        "observed_stat": observed,
        "null_distribution": null_dist,
        "p_value": p_value,
        "n_perms": int(n_perms),
        "n_dyads": len(dyad_trial_info),
        "n_trials_per_dyad": n_trials_per_dyad,
        "tail": tail,
    }


def energy_distance_hierarchical(
    data: pd.DataFrame,
    value_col: str,
    condition_col: str,
    dyad_col: str = "dyad",
    trial_col: str = "trial_id",
    n_perms: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Hierarchical energy-distance test.

    Statistic: per-dyad mean pairwise energy distance between conditions,
    averaged across dyads.  Null distribution constructed by permuting
    condition labels within each dyad at the trial level (see
    :func:`hierarchical_permutation_test`).

    Parameters
    ----------
    data : pd.DataFrame
        Long-form data.
    value_col, condition_col, dyad_col, trial_col : str
        See :func:`hierarchical_permutation_test`.
    n_perms : int
        Number of permutations.
    seed : int
        RNG seed.

    Returns
    -------
    dict
        Same structure as :func:`hierarchical_permutation_test`.

    """

    def stat_fn(df: pd.DataFrame, val: str, cond: str) -> float:
        dyad_stats = []
        for _, d_df in df.groupby(dyad_col):
            conds = np.unique(d_df[cond].values)
            if len(conds) < _MIN_CONDITIONS:
                continue
            pairs = []
            for i in range(len(conds)):
                for j in range(i + 1, len(conds)):
                    a = d_df.loc[d_df[cond] == conds[i], val].to_numpy()
                    b = d_df.loc[d_df[cond] == conds[j], val].to_numpy()
                    if len(a) == 0 or len(b) == 0:
                        continue
                    pairs.append(energy_distance(a, b))
            if pairs:
                dyad_stats.append(float(np.mean(pairs)))
        return float(np.mean(dyad_stats)) if dyad_stats else 0.0

    return hierarchical_permutation_test(
        data=data,
        value_col=value_col,
        condition_col=condition_col,
        dyad_col=dyad_col,
        trial_col=trial_col,
        n_perms=n_perms,
        test_stat_fn=stat_fn,
        seed=seed,
        tail="right",
    )


# ---------------------
# Power analysis
# ---------------------


def required_sample_size(
    effect_size: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> dict[str, float | str]:
    """
    Minimum dyads per condition to detect an effect of the given size.

    Uses :class:`statsmodels.stats.power.TTestIndPower`, a two-sample t-test between groups. Where
    every dyad sees every condition fewer dyads are needed (by roughly sqrt(2) at zero paired
    correlation, and more with higher correlation), so the result is an upper bound.

    Parameters
    ----------
    effect_size : float
        Target Cohen's d (absolute value).
    alpha : float
        Type-I error rate.
    power : float
        Target statistical power (1 - β).
    ratio : float
        Sample-size ratio of group 2 to group 1 (default 1.0 = balanced).
    alternative : {"two-sided", "larger", "smaller"}
        Direction of the alternative hypothesis.

    Returns
    -------
    dict
        Keys: ``effect_size``, ``alpha``, ``power``, ``n_per_group``,
        ``n_total``, ``alternative``.  ``n_per_group`` is ``inf`` for d == 0.

    """
    with needs_extra("stats"):
        from statsmodels.stats.power import TTestIndPower  # noqa: PLC0415

    if effect_size == 0:
        return {
            "effect_size": 0.0,
            "alpha": float(alpha),
            "power": float(power),
            "n_per_group": float("inf"),
            "n_total": float("inf"),
            "alternative": alternative,
        }
    analysis = TTestIndPower()
    n = analysis.solve_power(
        effect_size=abs(effect_size),
        alpha=alpha,
        power=power,
        ratio=ratio,
        alternative=alternative,
    )
    return {
        "effect_size": float(effect_size),
        "alpha": float(alpha),
        "power": float(power),
        "n_per_group": float(n),
        "n_total": float(n * (1 + ratio)),
        "alternative": alternative,
    }


# o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o >><< o END
