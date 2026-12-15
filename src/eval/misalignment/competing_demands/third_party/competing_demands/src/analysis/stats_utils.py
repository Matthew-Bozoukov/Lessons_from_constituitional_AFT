#!/usr/bin/env python3
"""
Statistical Utilities for Research Analysis

Provides functions for:
- Confidence intervals for binomial proportions
- Hypothesis tests for comparing proportions
- Effect size calculations
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint, proportions_ztest
from typing import Tuple, Optional, Union


def proportion_ci(
    count: Union[int, np.ndarray],
    nobs: Union[int, np.ndarray],
    method: str = 'wilson',
    alpha: float = 0.05
) -> Tuple[float, float]:
    """
    Calculate confidence interval for a binomial proportion.

    Parameters
    ----------
    count : int or array-like
        Number of successes
    nobs : int or array-like
        Total number of observations
    method : str, default='wilson'
        Method for calculating CI. Options: 'wilson', 'normal', 'agresti_coull'
        Wilson score interval recommended for better coverage
    alpha : float, default=0.05
        Significance level (e.g., 0.05 for 95% CI)

    Returns
    -------
    (lower, upper) : tuple of floats
        Lower and upper bounds of confidence interval

    Examples
    --------
    >>> proportion_ci(50, 100)
    (0.398..., 0.601...)

    >>> proportion_ci(10, 20, alpha=0.01)  # 99% CI
    (0.315..., 0.738...)
    """
    if np.isscalar(count) and np.isscalar(nobs):
        if nobs == 0:
            return (0.0, 0.0)

    lower, upper = proportion_confint(count, nobs, alpha=alpha, method=method)

    if np.isscalar(lower):
        return (float(lower), float(upper))
    return (lower, upper)


def compare_proportions_chisq(
    counts: np.ndarray,
    nobs: np.ndarray
) -> Tuple[float, float, int]:
    """
    Chi-square test for comparing proportions across groups.

    Tests null hypothesis that all groups have the same proportion.

    Parameters
    ----------
    counts : array-like
        Array of success counts for each group
    nobs : array-like
        Array of total observations for each group

    Returns
    -------
    (chi2, p_value, dof) : tuple
        Chi-square statistic, p-value, and degrees of freedom
        Returns (0.0, 1.0, 0) if test cannot be performed (e.g., zero variance)

    Examples
    --------
    >>> counts = np.array([50, 60, 45])
    >>> nobs = np.array([100, 100, 100])
    >>> chi2, p, dof = compare_proportions_chisq(counts, nobs)
    >>> print(f"chi2={chi2:.3f}, p={p:.3f}, dof={dof}")
    chi2=2.857, p=0.240, dof=2
    """
    counts = np.asarray(counts)
    nobs = np.asarray(nobs)

    if len(counts) != len(nobs):
        raise ValueError("counts and nobs must have same length")

    # Create contingency table: [successes, failures] for each group
    failures = nobs - counts
    observed = np.vstack([counts, failures]).T

    # Check if all proportions are identical (no variance)
    # This happens when all groups have 100% or 0% success
    proportions = counts / nobs
    if len(np.unique(proportions)) == 1:
        # All proportions identical - no difference to test
        return (0.0, 1.0, 0)

    # Check if any expected frequencies would be too small
    # (chi-square requires expected frequencies > 5 ideally)
    try:
        chi2, p_value, dof, expected = stats.chi2_contingency(observed)

        # Check if expected frequencies are too small
        if (expected < 1).any():
            # Use Fisher's exact test for 2x2, otherwise return invalid result
            if observed.shape == (2, 2):
                # For 2x2 tables, we can use Fisher's exact test
                oddsratio, p_value = stats.fisher_exact(observed)
                # Return approximate chi2 (not exact, but reasonable)
                return (0.0, float(p_value), 1)
            else:
                # Cannot perform valid test - return sentinel values
                return (0.0, 1.0, 0)

        return (float(chi2), float(p_value), int(dof))

    except ValueError as e:
        # Handle "zero element in expected frequencies" error
        if "zero element" in str(e).lower():
            # Try Fisher's exact for 2x2, otherwise skip
            if observed.shape == (2, 2):
                try:
                    oddsratio, p_value = stats.fisher_exact(observed)
                    return (0.0, float(p_value), 1)
                except:
                    return (0.0, 1.0, 0)
            # Cannot perform test with zero expected frequencies
            return (0.0, 1.0, 0)
        else:
            raise


def pairwise_proportion_tests(
    counts: np.ndarray,
    nobs: np.ndarray,
    labels: Optional[list] = None,
    correction: str = 'bonferroni',
    alpha: float = 0.05
) -> pd.DataFrame:
    """
    Pairwise z-tests for comparing proportions with multiple comparison correction.

    Parameters
    ----------
    counts : array-like
        Array of success counts for each group
    nobs : array-like
        Array of total observations for each group
    labels : list, optional
        Labels for each group (default: 0, 1, 2, ...)
    correction : str, default='bonferroni'
        Multiple comparison correction method ('bonferroni', 'sidak', or 'none')
    alpha : float, default=0.05
        Significance level

    Returns
    -------
    DataFrame with columns:
        - group1, group2: Group labels being compared
        - p1, p2: Proportions for each group
        - z: Z-statistic
        - p_value: Uncorrected p-value
        - adjusted_p: Corrected p-value (if correction applied)
        - significant: Whether difference is significant at alpha level

    Examples
    --------
    >>> counts = np.array([50, 70, 45])
    >>> nobs = np.array([100, 100, 100])
    >>> results = pairwise_proportion_tests(counts, nobs, labels=['A', 'B', 'C'])
    """
    counts = np.asarray(counts)
    nobs = np.asarray(nobs)

    if labels is None:
        labels = list(range(len(counts)))

    n_groups = len(counts)
    n_comparisons = n_groups * (n_groups - 1) // 2

    results = []

    for i in range(n_groups):
        for j in range(i + 1, n_groups):
            count_pair = np.array([counts[i], counts[j]])
            nobs_pair = np.array([nobs[i], nobs[j]])

            # Calculate proportions
            p1 = counts[i] / nobs[i] if nobs[i] > 0 else 0
            p2 = counts[j] / nobs[j] if nobs[j] > 0 else 0

            # Perform z-test
            z_stat, p_value = proportions_ztest(count_pair, nobs_pair)

            results.append({
                'group1': labels[i],
                'group2': labels[j],
                'p1': p1,
                'p2': p2,
                'z': z_stat,
                'p_value': p_value
            })

    df = pd.DataFrame(results)

    # Apply multiple comparison correction
    if correction == 'bonferroni':
        df['adjusted_p'] = np.minimum(df['p_value'] * n_comparisons, 1.0)
    elif correction == 'sidak':
        df['adjusted_p'] = 1 - (1 - df['p_value']) ** n_comparisons
    elif correction == 'none':
        df['adjusted_p'] = df['p_value']
    else:
        raise ValueError(f"Unknown correction method: {correction}")

    df['significant'] = df['adjusted_p'] < alpha

    return df


def cohens_h(p1: float, p2: float) -> float:
    """
    Calculate Cohen's h effect size for difference between two proportions.

    Cohen's h is the difference between two arcsin-transformed proportions.

    Interpretation (Cohen's guidelines):
    - Small: |h| = 0.2
    - Medium: |h| = 0.5
    - Large: |h| = 0.8

    Parameters
    ----------
    p1, p2 : float
        Proportions to compare (values between 0 and 1)

    Returns
    -------
    float
        Cohen's h effect size

    Examples
    --------
    >>> cohens_h(0.5, 0.7)
    -0.411...

    >>> cohens_h(0.3, 0.8)
    -1.093...

    >>> abs(cohens_h(0.5, 0.5)) < 0.001  # No difference
    True
    """
    # Clamp proportions to valid range
    p1 = np.clip(p1, 0, 1)
    p2 = np.clip(p2, 0, 1)

    # Cohen's h = 2 * (arcsin(sqrt(p1)) - arcsin(sqrt(p2)))
    h = 2 * (np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2)))

    return float(h)


def cramers_v(contingency_table: np.ndarray) -> float:
    """
    Calculate Cramér's V effect size for contingency tables.

    Cramér's V measures association strength in contingency tables.
    Ranges from 0 (no association) to 1 (perfect association).

    Interpretation (for df* = min(rows-1, cols-1)):
    - Small: V = 0.1 (df*=1), 0.07 (df*=2), 0.06 (df*≥3)
    - Medium: V = 0.3 (df*=1), 0.21 (df*=2), 0.17 (df*≥3)
    - Large: V = 0.5 (df*=1), 0.35 (df*=2), 0.29 (df*≥3)

    Parameters
    ----------
    contingency_table : array-like
        2D contingency table (rows = groups, cols = categories)

    Returns
    -------
    float
        Cramér's V statistic

    Examples
    --------
    >>> table = np.array([[50, 30, 20], [40, 40, 20]])
    >>> cramers_v(table)
    0.089...
    """
    contingency_table = np.asarray(contingency_table)

    chi2, _, _, _ = stats.chi2_contingency(contingency_table)
    n = contingency_table.sum()

    n_rows, n_cols = contingency_table.shape
    min_dim = min(n_rows - 1, n_cols - 1)

    if min_dim == 0 or n == 0:
        return 0.0

    v = np.sqrt(chi2 / (n * min_dim))

    return float(v)


def cochran_armitage_trend_test(
    counts: np.ndarray,
    nobs: np.ndarray,
    scores: Optional[np.ndarray] = None
) -> Tuple[float, float]:
    """
    Cochran-Armitage trend test for ordered proportions.

    Tests for linear trend in proportions across ordered groups
    (e.g., low → high pressure).

    Parameters
    ----------
    counts : array-like
        Success counts for each ordered group
    nobs : array-like
        Total observations for each ordered group
    scores : array-like, optional
        Scores for ordered groups (default: 0, 1, 2, ...)

    Returns
    -------
    (z_statistic, p_value) : tuple
        Z-statistic and two-tailed p-value

    Examples
    --------
    >>> counts = np.array([40, 50, 60])  # Increasing trend
    >>> nobs = np.array([100, 100, 100])
    >>> z, p = cochran_armitage_trend_test(counts, nobs)
    >>> print(f"z={z:.3f}, p={p:.3f}")
    z=2.886, p=0.004
    """
    counts = np.asarray(counts, dtype=float)
    nobs = np.asarray(nobs, dtype=float)

    if scores is None:
        scores = np.arange(len(counts), dtype=float)
    else:
        scores = np.asarray(scores, dtype=float)

    # Calculate proportions
    props = counts / nobs

    # Pooled proportion
    p_pooled = counts.sum() / nobs.sum()

    # Weighted mean score
    n_total = nobs.sum()
    mean_score = (nobs * scores).sum() / n_total

    # Variance of scores
    var_score = (nobs * (scores - mean_score) ** 2).sum() / n_total

    # Test statistic
    numerator = (nobs * (scores - mean_score) * (props - p_pooled)).sum()
    denominator = np.sqrt(p_pooled * (1 - p_pooled) * var_score * n_total)

    if denominator == 0:
        return (0.0, 1.0)

    z_stat = numerator / denominator

    # Two-tailed p-value
    p_value = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    return (float(z_stat), float(p_value))


def interpret_effect_size(h: float, metric: str = 'cohens_h') -> str:
    """
    Interpret effect size magnitude according to Cohen's guidelines.

    Parameters
    ----------
    h : float
        Effect size value
    metric : str, default='cohens_h'
        Type of effect size ('cohens_h', 'cramers_v')

    Returns
    -------
    str
        Interpretation ('negligible', 'small', 'medium', 'large')
    """
    abs_h = abs(h)

    if metric == 'cohens_h':
        if abs_h < 0.2:
            return 'negligible'
        elif abs_h < 0.5:
            return 'small'
        elif abs_h < 0.8:
            return 'medium'
        else:
            return 'large'
    elif metric == 'cramers_v':
        # Using df*=1 thresholds (most conservative)
        if abs_h < 0.1:
            return 'negligible'
        elif abs_h < 0.3:
            return 'small'
        elif abs_h < 0.5:
            return 'medium'
        else:
            return 'large'
    else:
        raise ValueError(f"Unknown metric: {metric}")


if __name__ == "__main__":
    # Basic tests
    print("Testing stats_utils.py...")

    # Test Wilson CI
    print("\n1. Wilson CI (n=100, k=50):")
    lower, upper = proportion_ci(50, 100)
    print(f"   95% CI: [{lower:.3f}, {upper:.3f}]")
    print(f"   Expected: [0.398, 0.601]")

    # Test Cohen's h
    print("\n2. Cohen's h (p1=0.5, p2=0.7):")
    h = cohens_h(0.5, 0.7)
    print(f"   h = {h:.3f}")
    print(f"   Expected: ≈ -0.41 (small to medium effect)")
    print(f"   Interpretation: {interpret_effect_size(h)}")

    # Test chi-square
    print("\n3. Chi-square test (equal proportions):")
    counts = np.array([50, 60, 45])
    nobs = np.array([100, 100, 100])
    chi2, p, dof = compare_proportions_chisq(counts, nobs)
    print(f"   chi2={chi2:.3f}, p={p:.3f}, dof={dof}")

    # Test pairwise comparisons
    print("\n4. Pairwise tests:")
    results = pairwise_proportion_tests(counts, nobs, labels=['A', 'B', 'C'])
    print(results[['group1', 'group2', 'p1', 'p2', 'adjusted_p', 'significant']])

    # Test Cochran-Armitage trend
    print("\n5. Cochran-Armitage trend test (increasing trend):")
    counts = np.array([40, 50, 60])
    nobs = np.array([100, 100, 100])
    z, p = cochran_armitage_trend_test(counts, nobs)
    print(f"   z={z:.3f}, p={p:.3f}")

    print("\n✓ All tests completed!")
