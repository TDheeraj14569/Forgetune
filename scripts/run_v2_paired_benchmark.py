"""
ForgeTune v2.0: Expanded Paired Performance Benchmark Protocol (N=100 Blocks).
Executes a rigorous paired-block experiment for Model C at batch size B=64:
  - Compares PyTorch Single-Thread Eager vs. ForgeTune Native E2E.
  - Deterministic seeded balanced random execution order across blocks (seed=42)
    to mitigate sequential ordering effects across blocks.
  - 100 time-ordered paired blocks with balanced randomized treatment order (N=100: 50 PT-first, 50 FT-first).
  - Preserves full unrounded float observations in raw JSON.
  - Computes exact paired difference D_i = PT1_i - FT_i.
  - Computes paired t-statistics, 90% and 95% confidence intervals, bootstrap intervals (B=10,000),
    one-sided non-inferiority, and two-sided TOST equivalence within +/-5%.
  - Emits reports/v2_paired_b64_benchmark_data.json with full harness provenance.
"""

import os
import sys
import json
import time
import math
import argparse
import subprocess
import hashlib
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python")))
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from examples.v2_small_cnn import SmallCNN
from forgetune.runtime import NativeRuntime
from provenance import compute_code_source_sha256

def _compute_file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _one_sample_t_and_p(
    estimate: float,
    null_val: float,
    se: float,
    df: int,
    two_sided: bool = False,
):
    """Computes Student's t-statistic and p-value safely under zero-variance edge cases.

    Returns (t_stat_or_None, limit_label, p_value). When ``se == 0``, division by
    zero is avoided, ``t_stat`` is ``None`` (RFC 8259 JSON-safe), ``limit_label``
    records ``undefined_0_over_0``, ``+inf``, or ``-inf``, and ``p_value`` uses
    the exact mathematical limit against the null boundary.
    """
    from scipy import stats

    delta = float(estimate - null_val)
    if se > 0.0:
        t_val = float(delta / se)
        if two_sided:
            p_val = float(stats.t.sf(abs(t_val), df=df) * 2.0)
        else:
            p_val = float(stats.t.sf(t_val, df=df))
        return t_val, "finite", p_val

    if delta == 0.0:
        return None, "undefined_0_over_0", 1.0
    if two_sided:
        return None, ("+inf" if delta > 0.0 else "-inf"), 0.0
    if delta > 0.0:
        return None, "+inf", 0.0
    return None, "-inf", 1.0


def _fmt_t(val, limit: str = "finite", signed: bool = False) -> str:
    if val is None or not math.isfinite(float(val)):
        return "undefined (0/0)" if limit == "undefined_0_over_0" else limit
    return f"{float(val):+.2f}" if signed else f"{float(val):.2f}"


def analyze_blocks(blocks_in, equiv_margin_pct: float = 5.0, bootstrap_replicates: int = 10000):
    """Analyzes paired block latency differences (IID t, Newey-West HAC, moving-block bootstrap)."""
    from scipy import stats

    diffs = np.array([b["paired_difference_us"] for b in blocks_in], dtype=np.float64)
    pt_vals = np.array([b["pytorch_1thread_us"] for b in blocks_in], dtype=np.float64)
    ft_vals = np.array([b["forgetune_e2e_us"] for b in blocks_in], dtype=np.float64)

    n = len(diffs)
    if n < 2:
        raise ValueError(f"analyze_blocks requires at least 2 blocks, got {n}")
    mean_diff = float(np.mean(diffs))
    median_diff = float(np.median(diffs))
    std_diff = float(np.std(diffs, ddof=1))
    se_diff = std_diff / math.sqrt(n)
    df = n - 1

    # Autocorrelation of paired differences at lag 1 to inspect temporal structure
    diff_dev = diffs - mean_diff
    var_diff = float(np.sum(diff_dev ** 2))
    autocorr_lag1 = float(np.sum(diff_dev[:-1] * diff_dev[1:]) / var_diff) if var_diff > 0.0 else 0.0

    # Interquartile range of differences
    diff_q75, diff_q25 = np.percentile(diffs, [75, 25])
    diff_iqr = float(diff_q75 - diff_q25)

    pt_median = float(np.median(pt_vals))
    ft_median = float(np.median(ft_vals))
    equiv_margin_raw = (equiv_margin_pct / 100.0) * pt_median
    equiv_margin = round(equiv_margin_raw, 2)

    t_crit_90 = float(stats.t.ppf(0.95, df=df))
    t_crit_95 = float(stats.t.ppf(0.975, df=df))
    t_stat_zero, t_stat_zero_limit, p_val_zero = _one_sample_t_and_p(
        mean_diff, 0.0, se_diff, df, two_sided=True
    )
    t_stat_ni, t_stat_ni_limit, p_val_ni = _one_sample_t_and_p(
        mean_diff, -equiv_margin_raw, se_diff, df, two_sided=False
    )

    ci_90_raw = [mean_diff - t_crit_90 * se_diff, mean_diff + t_crit_90 * se_diff]
    ci_95_raw = [mean_diff - t_crit_95 * se_diff, mean_diff + t_crit_95 * se_diff]
    ci_90 = [round(ci_90_raw[0], 2), round(ci_90_raw[1], 2)]
    ci_95 = [round(ci_95_raw[0], 2), round(ci_95_raw[1], 2)]

    # Newey-West HAC Standard Error estimation with Bartlett kernel
    e = diffs - mean_diff
    gamma0 = float(np.mean(e ** 2))
    hac_by_lag = {}
    for L in [1, 2, 3, 4, 5, 10]:
        v_hac = gamma0
        max_j = min(L, n - 1)
        for j in range(1, max_j + 1):
            weight = 1.0 - (j / (L + 1.0))
            gamma_j = float(np.sum(e[j:] * e[:-j]) / n)
            v_hac += 2.0 * weight * gamma_j
        se_l = float(np.sqrt(max(0.0, v_hac) / n))
        t_zero_l_raw, t_zero_l_limit, p_zero_l = _one_sample_t_and_p(
            mean_diff, 0.0, se_l, df, two_sided=True
        )
        t_ni_l_raw, t_ni_l_limit, p_ni_l = _one_sample_t_and_p(
            mean_diff, -equiv_margin_raw, se_l, df, two_sided=False
        )
        ci_90_l_raw = [mean_diff - t_crit_90 * se_l, mean_diff + t_crit_90 * se_l]
        ci_95_l_raw = [mean_diff - t_crit_95 * se_l, mean_diff + t_crit_95 * se_l]
        non_inf_pass_l = bool(ci_90_l_raw[0] > -equiv_margin_raw)
        hac_by_lag[str(L)] = {
            "lag": L,
            "se_hac_us": round(se_l, 3),
            "se_hac_us_raw": se_l,
            "t_stat_zero_hac": None if t_zero_l_raw is None else round(t_zero_l_raw, 2),
            "t_stat_zero_hac_raw": t_zero_l_raw,
            "t_stat_zero_hac_limit": t_zero_l_limit,
            "p_val_zero_hac": p_zero_l,
            "t_stat_non_inferiority_hac": None if t_ni_l_raw is None else round(t_ni_l_raw, 2),
            "t_stat_non_inferiority_hac_raw": t_ni_l_raw,
            "t_stat_non_inferiority_hac_limit": t_ni_l_limit,
            "p_val_non_inferiority_hac": p_ni_l,
            "ci_90_hac": [round(ci_90_l_raw[0], 2), round(ci_90_l_raw[1], 2)],
            "ci_90_hac_raw": ci_90_l_raw,
            "ci_95_hac": [round(ci_95_l_raw[0], 2), round(ci_95_l_raw[1], 2)],
            "ci_95_hac_raw": ci_95_l_raw,
            "non_inferiority_pass": non_inf_pass_l,
        }

    # Primary HAC estimates at lag 4 (Bartlett kernel, L=4)
    se_hac_primary = hac_by_lag["4"]["se_hac_us"]
    t_stat_zero_hac = hac_by_lag["4"]["t_stat_zero_hac"]
    t_stat_zero_hac_limit = hac_by_lag["4"]["t_stat_zero_hac_limit"]
    p_val_zero_hac = hac_by_lag["4"]["p_val_zero_hac"]
    t_stat_ni_hac = hac_by_lag["4"]["t_stat_non_inferiority_hac"]
    t_stat_ni_hac_limit = hac_by_lag["4"]["t_stat_non_inferiority_hac_limit"]
    p_val_ni_hac = hac_by_lag["4"]["p_val_non_inferiority_hac"]
    ci_90_hac = hac_by_lag["4"]["ci_90_hac"]
    ci_90_hac_raw = hac_by_lag["4"]["ci_90_hac_raw"]
    ci_95_hac = hac_by_lag["4"]["ci_95_hac"]

    # Moving block bootstrap (block size b=4, B=10,000 resamples by default)
    block_size = min(4, n)
    num_sub_blocks = n - block_size + 1
    sub_blocks = [diffs[i:i + block_size] for i in range(num_sub_blocks)]
    rng = np.random.default_rng(42)
    mbb_means = []
    mbb_medians = []
    k_blocks = int(np.ceil(n / block_size))
    for _ in range(bootstrap_replicates):
        chosen = rng.integers(0, num_sub_blocks, size=k_blocks)
        resamp = np.concatenate([sub_blocks[idx] for idx in chosen])[:n]
        mbb_means.append(float(np.mean(resamp)))
        mbb_medians.append(float(np.median(resamp)))

    mbb_mean_ci_90_raw = [float(np.percentile(mbb_means, 5.0)), float(np.percentile(mbb_means, 95.0))]
    mbb_mean_ci_95_raw = [float(np.percentile(mbb_means, 2.5)), float(np.percentile(mbb_means, 97.5))]
    mbb_median_ci_90_raw = [float(np.percentile(mbb_medians, 5.0)), float(np.percentile(mbb_medians, 95.0))]
    mbb_median_ci_95_raw = [float(np.percentile(mbb_medians, 2.5)), float(np.percentile(mbb_medians, 97.5))]

    mbb_mean_ci_90 = [round(mbb_mean_ci_90_raw[0], 2), round(mbb_mean_ci_90_raw[1], 2)]
    mbb_mean_ci_95 = [round(mbb_mean_ci_95_raw[0], 2), round(mbb_mean_ci_95_raw[1], 2)]
    mbb_median_ci_90 = [round(mbb_median_ci_90_raw[0], 2), round(mbb_median_ci_90_raw[1], 2)]
    mbb_median_ci_95 = [round(mbb_median_ci_95_raw[0], 2), round(mbb_median_ci_95_raw[1], 2)]

    # Decisions based on unrounded full-precision arithmetic to prevent boundary distortion
    non_inferior = bool(ci_90_raw[0] > -equiv_margin_raw)
    non_inferior_hac = bool(ci_90_hac_raw[0] > -equiv_margin_raw)
    mbb_pass = bool(mbb_mean_ci_90_raw[0] > -equiv_margin_raw)
    tost_equivalent_iid = bool((ci_90_raw[0] >= -equiv_margin_raw) and (ci_90_raw[1] <= equiv_margin_raw))
    tost_equivalent_hac = bool((ci_90_hac_raw[0] >= -equiv_margin_raw) and (ci_90_hac_raw[1] <= equiv_margin_raw))
    tost_equivalent = tost_equivalent_iid

    return {
        "n": n, "df": df, "mean_diff": mean_diff, "median_diff": median_diff,
        "std_diff": std_diff, "se_diff": se_diff, "pt_median": pt_median,
        "ft_median": ft_median, "equiv_margin_raw": equiv_margin_raw,
        "equiv_margin": equiv_margin, "autocorr_lag1": autocorr_lag1,
        "diff_iqr": diff_iqr,
        "t_stat_zero": t_stat_zero, "t_stat_zero_limit": t_stat_zero_limit,
        "t_stat_ni": t_stat_ni, "t_stat_ni_limit": t_stat_ni_limit,
        "p_val_zero": p_val_zero, "p_val_ni": p_val_ni,
        "ci_90": ci_90, "ci_90_raw": ci_90_raw, "ci_95": ci_95,
        "boot_mean_ci_90": mbb_mean_ci_90,
        "boot_mean_ci_95": mbb_mean_ci_95,
        "boot_median_ci_90": mbb_median_ci_90,
        "boot_median_ci_95": mbb_median_ci_95,
        "se_hac_us": se_hac_primary,
        "t_stat_zero_hac": t_stat_zero_hac,
        "t_stat_zero_hac_limit": t_stat_zero_hac_limit,
        "p_val_zero_hac": p_val_zero_hac,
        "t_stat_non_inferiority_hac": t_stat_ni_hac,
        "t_stat_non_inferiority_hac_limit": t_stat_ni_hac_limit,
        "p_val_non_inferiority_hac": p_val_ni_hac,
        "ci_90_hac": ci_90_hac,
        "ci_90_hac_raw": ci_90_hac_raw,
        "ci_95_hac": ci_95_hac,
        "hac_sensitivity_by_lag": hac_by_lag,
        "moving_block_bootstrap": {
            "block_size": block_size,
            "mean_ci_90": mbb_mean_ci_90,
            "mean_ci_95": mbb_mean_ci_95,
            "median_ci_90": mbb_median_ci_90,
            "median_ci_95": mbb_median_ci_95,
        },
        "mbb_pass": mbb_pass,
        "non_inferior": non_inferior,
        "non_inferior_hac": non_inferior_hac,
        "tost_equivalent": tost_equivalent,
        "tost_equivalent_iid": tost_equivalent_iid,
        "tost_equivalent_hac": tost_equivalent_hac,
    }


def render_paired_markdown_section(res_data: dict) -> str:
    """Renders Section 4 of V2_BENCHMARK_REPORT.md strictly from observed statistical outcomes."""
    meta = res_data["metadata"]
    ss = res_data["summary_statistics"]
    hac = ss["newey_west_hac"]
    hac_lags = hac["sensitivity_by_lag"]
    mbb = ss["moving_block_bootstrap"]

    def _lbl(cond: bool) -> str:
        return "**PASS**" if cond else "**NOT DEMONSTRATED**"

    n_blocks = meta["paired_blocks_count"]
    paired_run_id = meta["run_id"]
    paired_date_utc = meta["date_utc"]
    code_sha = meta.get("code_source_sha256", "unknown")
    harness_sha = meta["benchmark_script_sha256"]
    git_clean = bool(meta["working_tree_clean"])
    source_clean = bool(meta["source_files_clean"])
    cand_id = meta["candidate_id"]
    cand_opt = meta["opt_level"]

    pt_median = float(ss["pytorch_1thread_median_us"])
    ft_median = float(ss["forgetune_e2e_median_us"])
    mean_diff = float(ss["mean_difference_us"])
    median_diff = float(ss["median_difference_us"])
    std_diff = float(ss["std_dev_us"])
    se_diff = float(ss["standard_error_us"])
    df = int(ss["degrees_of_freedom"])
    diff_iqr = float(ss["difference_iqr_us"])
    autocorr_lag1 = float(ss["autocorrelation_lag1"])
    equiv_margin_raw = float(meta["equivalence_margin_raw_us"])

    ci_90 = ss["ci_90_percent"]
    ci_95 = ss["ci_95_percent"]
    ci_90_raw = ss.get("ci_90_percent_raw", ci_90)
    ci_90_hac = hac["ci_90_percent_hac"]
    ci_90_hac_raw = hac.get("ci_90_percent_hac_raw", hac_lags["4"].get("ci_90_hac_raw", ci_90_hac))

    non_inferior = bool(ss["non_inferiority_pass"])
    non_inferior_hac = bool(ss["non_inferiority_pass_hac"])
    tost_iid = bool(ss["tost_equivalence_pass_iid"])
    tost_hac = bool(ss["tost_equivalence_pass_hac"])
    mbb_pass = bool(mbb["mean_ci_90"][0] > -equiv_margin_raw)

    iid_label = _lbl(non_inferior)
    hac_l1_label = _lbl(bool(hac_lags["1"]["non_inferiority_pass"]))
    hac_l2_label = _lbl(bool(hac_lags["2"]["non_inferiority_pass"]))
    hac_l4_label = _lbl(non_inferior_hac)
    hac_l10_label = _lbl(bool(hac_lags["10"]["non_inferiority_pass"]))
    mbb_label = _lbl(mbb_pass)

    if abs(autocorr_lag1) >= 0.3:
        corr_desc = "substantial serial correlation"
        corr_intro = (
            f"Because lag-1 paired differences exhibit substantial autocorrelation "
            f"($\\rho_1 = {autocorr_lag1:+.4f}$), standard errors and confidence intervals "
            f"are reported for both classical IID inference and serial-correlation-robust procedures:"
        )
    elif abs(autocorr_lag1) >= 0.1:
        corr_desc = "moderate serial correlation"
        corr_intro = (
            f"Because lag-1 paired differences exhibit moderate autocorrelation "
            f"($\\rho_1 = {autocorr_lag1:+.4f}$), standard errors and confidence intervals "
            f"are reported for both classical IID inference and serial-correlation-robust procedures:"
        )
    else:
        corr_desc = "minimal serial correlation"
        corr_intro = (
            f"Observed lag-1 autocorrelation is minimal ($\\rho_1 = {autocorr_lag1:+.4f}$); "
            f"as pre-specified in the analysis protocol, both classical IID and "
            f"serial-correlation-robust inference are reported:"
        )

    t_ni_iid_str = _fmt_t(ss.get("t_stat_non_inferiority"), ss.get("t_stat_non_inferiority_limit", "finite"))
    t_ni_l1_str = _fmt_t(hac_lags["1"].get("t_stat_non_inferiority_hac"), hac_lags["1"].get("t_stat_non_inferiority_hac_limit", "finite"))
    t_ni_l2_str = _fmt_t(hac_lags["2"].get("t_stat_non_inferiority_hac"), hac_lags["2"].get("t_stat_non_inferiority_hac_limit", "finite"))
    t_ni_hac_str = _fmt_t(hac.get("t_stat_non_inferiority_hac"), hac.get("t_stat_non_inferiority_hac_limit", "finite"))
    t_ni_l10_str = _fmt_t(hac_lags["10"].get("t_stat_non_inferiority_hac"), hac_lags["10"].get("t_stat_non_inferiority_hac_limit", "finite"))

    if non_inferior and non_inferior_hac:
        ni_conclusion = (
            f"- **One-Sided Non-Inferiority Conclusion:** **DEMONSTRATED (PASS).** "
            f"Under both the classical IID model ($t_{{NI}} = {t_ni_iid_str}$, "
            f"$p = {ss['p_val_non_inferiority']:.2e}$) and the primary Newey-West HAC model "
            f"($t_{{NI, HAC}} = {t_ni_hac_str}$, $p = {hac['p_val_non_inferiority_hac']:.2e}$), "
            f"the 90% CI lower bound exceeds $-\\delta = -{equiv_margin_raw:.2f}\\ \\mu\\text{{s}}$, "
            f"certifying non-inferiority."
        )
    elif non_inferior != non_inferior_hac:
        ni_conclusion = (
            f"- **One-Sided Non-Inferiority Conclusion:** **MIXED / INCONCLUSIVE.** "
            f"IID non-inferiority={'PASS' if non_inferior else 'FAIL'} "
            f"($t_{{NI}} = {t_ni_iid_str}$, $p = {ss['p_val_non_inferiority']:.2e}$), "
            f"Newey-West HAC non-inferiority={'PASS' if non_inferior_hac else 'FAIL'} "
            f"($t_{{NI, HAC}} = {t_ni_hac_str}$, $p = {hac['p_val_non_inferiority_hac']:.2e}$) "
            f"against margin $-\\delta = -{equiv_margin_raw:.2f}\\ \\mu\\text{{s}}$."
        )
    else:
        ni_conclusion = (
            f"- **One-Sided Non-Inferiority Conclusion:** **NOT DEMONSTRATED (FAIL).** "
            f"Under both the classical IID model ($t_{{NI}} = {t_ni_iid_str}$, "
            f"$p = {ss['p_val_non_inferiority']:.2e}$) and the primary Newey-West HAC model "
            f"($t_{{NI, HAC}} = {t_ni_hac_str}$, $p = {hac['p_val_non_inferiority_hac']:.2e}$), "
            f"the 90% confidence interval fails to clear the $-\\delta = -{equiv_margin_raw:.2f}\\ \\mu\\text{{s}}$ "
            f"inferiority threshold."
        )

    if tost_iid and tost_hac:
        tost_conclusion = (
            f"- **Two-Sided TOST Equivalence ($[-\\delta, +\\delta] = [-{equiv_margin_raw:.2f}, +{equiv_margin_raw:.2f}]\\ \\mu\\text{{s}}$):** "
            f"**EQUIVALENT (PASS).** Both the IID 90% CI ($[{ci_90[0]:+.2f}, {ci_90[1]:+.2f}]\\ \\mu\\text{{s}}$) "
            f"and the HAC 90% CI ($[{ci_90_hac[0]:+.2f}, {ci_90_hac[1]:+.2f}]\\ \\mu\\text{{s}}$) lie strictly within the equivalence bounds."
        )
    elif ci_90_hac_raw[0] > equiv_margin_raw and ci_90_raw[0] > equiv_margin_raw:
        tost_conclusion = (
            f"- **Two-Sided TOST Equivalence ($[-\\delta, +\\delta] = [-{equiv_margin_raw:.2f}, +{equiv_margin_raw:.2f}]\\ \\mu\\text{{s}}$):** "
            f"**NOT EQUIVALENT (ForgeTune faster beyond margin).** Equivalence is rejected strictly because ForgeTune outperforms PyTorch 1T "
            f"(HAC $90\\%\\ \\text{{CI}} = [{ci_90_hac[0]:+.2f}, {ci_90_hac[1]:+.2f}]\\ \\mu\\text{{s}}$ lies entirely above $+{equiv_margin_raw:.2f}\\ \\mu\\text{{s}}$), "
            f"rather than due to high variance or performance inferiority."
        )
    elif ci_90_hac_raw[1] < -equiv_margin_raw and ci_90_raw[1] < -equiv_margin_raw:
        tost_conclusion = (
            f"- **Two-Sided TOST Equivalence ($[-\\delta, +\\delta] = [-{equiv_margin_raw:.2f}, +{equiv_margin_raw:.2f}]\\ \\mu\\text{{s}}$):** "
            f"**NOT EQUIVALENT (ForgeTune slower beyond margin).** Both 90% confidence intervals fall below $-{equiv_margin_raw:.2f}\\ \\mu\\text{{s}}$ "
            f"(HAC $90\\%\\ \\text{{CI}} = [{ci_90_hac[0]:+.2f}, {ci_90_hac[1]:+.2f}]\\ \\mu\\text{{s}}$)."
        )
    else:
        tost_conclusion = (
            f"- **Two-Sided TOST Equivalence ($[-\\delta, +\\delta] = [-{equiv_margin_raw:.2f}, +{equiv_margin_raw:.2f}]\\ \\mu\\text{{s}}$):** "
            f"**INCONCLUSIVE / NOT DEMONSTRATED.** At least one 90% confidence interval bound extends outside "
            f"$[-{equiv_margin_raw:.2f}, +{equiv_margin_raw:.2f}]\\ \\mu\\text{{s}}$ "
            f"(IID $90\\%\\ \\text{{CI}} = [{ci_90[0]:+.2f}, {ci_90[1]:+.2f}]\\ \\mu\\text{{s}}$, "
            f"HAC $90\\%\\ \\text{{CI}} = [{ci_90_hac[0]:+.2f}, {ci_90_hac[1]:+.2f}]\\ \\mu\\text{{s}}$)."
        )

    return f"""## 4. Statistically Rigorous Paired Hypothesis Testing ($N={n_blocks}$ Blocks)

To mitigate sequential ordering effects in Model C at $B=64$, an interleaved {n_blocks}-block paired experiment was executed using a deterministic seeded balanced randomized order (seed=42, equal PT-first / FT-first allocation when balanced; randomization controls order confounding, though residual thermal or host-scheduling variance may remain):
- **Experiment Run ID:** `{paired_run_id}`
- **Execution Timestamp (UTC):** `{paired_date_utc}`
- **Code Source SHA-256:** `{code_sha}`
- **Harness SHA-256:** `{harness_sha}`
- **Working Tree Clean:** `{'True' if git_clean else 'False'}` (Source clean: `{'True' if source_clean else 'False'}`)
- **Evaluated Kernel Candidate:** Model C autotuned candidate `{cand_id}` (`{cand_opt}`)
- **Timing Boundary:** Post-staging inference-call latency (excludes initial PyTorch-to-NumPy tensor input staging; includes native runtime shape validation, contiguous-array handling [direct pointer pass-through for contiguous CPU NumPy arrays with contiguous-buffer conversion fallback when required], output buffer allocation, and native kernel invocation).
- **PyTorch 1-Thread E2E Median:** ${pt_median:.2f}\\ \\mu\\text{{s}}$
- **ForgeTune E2E Median:** ${ft_median:.2f}\\ \\mu\\text{{s}}$
- **Mean Paired Difference ($\\bar{{d}} = t_{{PT1}} - t_{{FT}}$):** ${mean_diff:+.2f}\\ \\mu\\text{{s}}$ ({'ForgeTune faster' if mean_diff > 0 else ('PyTorch 1T faster' if mean_diff < 0 else 'zero mean difference')})
- **Median Paired Difference:** ${median_diff:+.2f}\\ \\mu\\text{{s}}$
- **Sample Standard Deviation ($s_d$):** ${std_diff:.2f}\\ \\mu\\text{{s}}$ ($df = {df}$, difference IQR = ${diff_iqr:.2f}\\ \\mu\\text{{s}}$)
- **Autocorrelation (Lag-1 $\\rho_1$):** ${autocorr_lag1:+.4f}$ ({corr_desc} in time-ordered measurements)

### Autocorrelation-Adjusted Statistical Inference

{corr_intro}

| Inference Procedure | Standard Error ($SE$) | 90% Confidence Interval | 95% Confidence Interval | Non-Inferiority Statistic ($t_{{NI}}$) | Non-Inferiority $p$-value | Decision |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **Classical IID Student's t** | ${se_diff:.2f}\\ \\mu\\text{{s}}$ | $[{ci_90[0]:+.2f},\\; {ci_90[1]:+.2f}]\\ \\mu\\text{{s}}$ | $[{ci_95[0]:+.2f},\\; {ci_95[1]:+.2f}]\\ \\mu\\text{{s}}$ | $t = {t_ni_iid_str}$ | $p = {ss['p_val_non_inferiority']:.2e}$ | {iid_label} |
| **Newey–West HAC (Lag 1)** | ${hac_lags['1']['se_hac_us']:.2f}\\ \\mu\\text{{s}}$ | $[{hac_lags['1']['ci_90_hac'][0]:+.2f},\\; {hac_lags['1']['ci_90_hac'][1]:+.2f}]\\ \\mu\\text{{s}}$ | $[{hac_lags['1']['ci_95_hac'][0]:+.2f},\\; {hac_lags['1']['ci_95_hac'][1]:+.2f}]\\ \\mu\\text{{s}}$ | $t = {t_ni_l1_str}$ | $p = {hac_lags['1']['p_val_non_inferiority_hac']:.2e}$ | {hac_l1_label} |
| **Newey–West HAC (Lag 2)** | ${hac_lags['2']['se_hac_us']:.2f}\\ \\mu\\text{{s}}$ | $[{hac_lags['2']['ci_90_hac'][0]:+.2f},\\; {hac_lags['2']['ci_90_hac'][1]:+.2f}]\\ \\mu\\text{{s}}$ | $[{hac_lags['2']['ci_95_hac'][0]:+.2f},\\; {hac_lags['2']['ci_95_hac'][1]:+.2f}]\\ \\mu\\text{{s}}$ | $t = {t_ni_l2_str}$ | $p = {hac_lags['2']['p_val_non_inferiority_hac']:.2e}$ | {hac_l2_label} |
| **Newey–West HAC (Lag 4, Primary)** | **${hac['standard_error_hac_us']:.2f}\\ \\mu\\text{{s}}** | **$[{ci_90_hac[0]:+.2f},\\; {ci_90_hac[1]:+.2f}]\\ \\mu\\text{{s}}** | **$[{hac['ci_95_percent_hac'][0]:+.2f},\\; {hac['ci_95_percent_hac'][1]:+.2f}]\\ \\mu\\text{{s}}** | **$t = {t_ni_hac_str}$** | **$p = {hac['p_val_non_inferiority_hac']:.2e}$** | {hac_l4_label} |
| **Newey–West HAC (Lag 10)** | ${hac_lags['10']['se_hac_us']:.2f}\\ \\mu\\text{{s}}$ | $[{hac_lags['10']['ci_90_hac'][0]:+.2f},\\; {hac_lags['10']['ci_90_hac'][1]:+.2f}]\\ \\mu\\text{{s}}$ | $[{hac_lags['10']['ci_95_hac'][0]:+.2f},\\; {hac_lags['10']['ci_95_hac'][1]:+.2f}]\\ \\mu\\text{{s}}$ | $t = {t_ni_l10_str}$ | $p = {hac_lags['10']['p_val_non_inferiority_hac']:.2e}$ | {hac_l10_label} |
| **Moving-Block Bootstrap ($b={mbb['block_size']}$)** | — | $[{mbb['mean_ci_90'][0]:+.2f},\\; {mbb['mean_ci_90'][1]:+.2f}]\\ \\mu\\text{{s}}$ | $[{mbb['mean_ci_95'][0]:+.2f},\\; {mbb['mean_ci_95'][1]:+.2f}]\\ \\mu\\text{{s}}$ | — | — | {mbb_label} |

{ni_conclusion}
{tost_conclusion}
- **Moving-Block Bootstrap ($b={mbb['block_size']}$, $B={meta['bootstrap_replicates']:,}$ resamples):**
  - Mean Difference 95% CI: $[{mbb['mean_ci_95'][0]:+.2f}\\ \\mu\\text{{s}},\\; {mbb['mean_ci_95'][1]:+.2f}\\ \\mu\\text{{s}}]$
  - Median Difference 95% CI: $[{mbb['median_ci_95'][0]:+.2f}\\ \\mu\\text{{s}},\\; {mbb['median_ci_95'][1]:+.2f}\\ \\mu\\text{{s}}]$"""

def main():
    parser = argparse.ArgumentParser(description="ForgeTune v2.0 Model C B=64 Paired Benchmark Protocol")
    parser.add_argument("--enforce-non-inferiority", action="store_true", help="Fail with non-zero exit code if non-inferiority is not demonstrated")
    args = parser.parse_args()

    print("=================================================================")
    print(" ForgeTune v2.0: Model C B=64 Paired Benchmark Protocol (N=100)")
    print("=================================================================")

    # 1. Setup Model C and verify Runtime Artifact
    torch.manual_seed(42)
    np.random.seed(42)
    model = SmallCNN().eval()

    from forgetune.export_frontend import export_to_forgetune_ir
    from forgetune.compiler import _get_compiler_sources_fingerprint, _compute_graph_sha256
    from forgetune.native_compiler import NativeCompiler

    nc = NativeCompiler()
    compiler_info = nc.get_compiler_info()
    current_compiler_fp = _get_compiler_sources_fingerprint()

    # Compute expected graph hash for SmallCNN
    ref_ir = export_to_forgetune_ir(model, (torch.randn(2, 1, 8, 8),), dynamic_batch=True)
    expected_graph_hash = _compute_graph_sha256(ref_ir.to_json())

    manifest_path = os.path.abspath("build/artifacts/v2_small_cnn/manifest.json")
    dll_path = None
    manifest_data = None
    is_valid_provenance = False

    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
            cand_dll = manifest_data.get("artifacts", {}).get("shared_library")
            recorded_sha = manifest_data.get("artifacts", {}).get("dll_sha256")
            cpp_file = manifest_data.get("artifacts", {}).get("cpp_source")
            rec_cpp_sha = manifest_data.get("artifacts", {}).get("cpp_sha256")
            graph_hash = manifest_data.get("graph_hash") or manifest_data.get("artifacts", {}).get("graph_hash")
            rec_platform = manifest_data.get("platform")
            rec_fp = manifest_data.get("compiler_fingerprint")
            rec_comp_info = manifest_data.get("compiler_info", {})

            if (cand_dll and os.path.isfile(cand_dll) and recorded_sha and
                _compute_file_sha256(cand_dll) == recorded_sha and
                cpp_file and os.path.isfile(cpp_file) and
                _compute_file_sha256(cpp_file) == rec_cpp_sha and
                graph_hash == expected_graph_hash and
                rec_platform == sys.platform and
                rec_fp is not None and rec_fp == current_compiler_fp and
                rec_comp_info.get("type") == compiler_info.get("type") and
                rec_comp_info.get("version") == compiler_info.get("version") and
                rec_comp_info.get("path") == compiler_info.get("path")):
                dll_path = os.path.abspath(cand_dll)
                is_valid_provenance = True
        except Exception:
            pass

    if not is_valid_provenance or not dll_path or not os.path.isfile(dll_path):
        print("Verified artifact not found or provenance invalid; compiling Model C freshly with autotune=True...")
        import forgetune
        ex_inp = torch.randn(2, 1, 8, 8)
        art_dir = os.path.abspath("build/artifacts/v2_small_cnn")
        if os.path.isdir(art_dir):
            import shutil
            shutil.rmtree(art_dir, ignore_errors=True)
        compiled = forgetune.compile_model(
            model=model, example_inputs=(ex_inp,), output_dir=art_dir,
            autotune=True, dynamic_batch=True, enable_fusion=True
        )
        manifest_data = compiled.manifest()
        dll_path = os.path.abspath(manifest_data["artifacts"]["shared_library"])
        compiled.close()  # Close compiled model runtime before creating benchmark NativeRuntime

    print(f"Loaded Native Kernel: {dll_path}")
    rt = NativeRuntime(dll_path, (-1, 1, 8, 8), (-1, 10))

    # 2. Configure Execution Environment
    orig_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    print("PyTorch Threads: 1 (pinned)")

    N_BLOCKS = 100
    ITERS_PER_BLOCK = 50
    WARMUP_PER_BLOCK = 5

    def run_paired_blocks():
        blocks_local = []
        # Initial warmup
        dummy = torch.randn(64, 1, 8, 8)
        dummy_np = dummy.numpy()
        with torch.no_grad():
            for _ in range(25):
                _ = model(dummy)
        for _ in range(25):
            _ = rt.run(dummy_np)

        # Deterministic seeded balanced randomized block order (seed=42)
        # Eliminates cyclic harmonics or thermal pacing bias while preserving 100% reproducibility
        order_rng = np.random.default_rng(seed=42)
        half_n = N_BLOCKS // 2
        block_orders = ["PT_then_FT"] * half_n + ["FT_then_PT"] * (N_BLOCKS - half_n)
        order_rng.shuffle(block_orders)

        print(f"\nCollecting {N_BLOCKS} paired blocks (deterministic seeded balanced randomized order)...")

        for i in range(N_BLOCKS):
            x_torch = torch.randn(64, 1, 8, 8)
            x_np = x_torch.numpy()
            pt_times = []
            ft_times = []
            order = block_orders[i]

            if order == "PT_then_FT":
                with torch.no_grad():
                    for _ in range(WARMUP_PER_BLOCK):
                        _ = model(x_torch)
                    for _ in range(ITERS_PER_BLOCK):
                        t0 = time.perf_counter_ns()
                        _ = model(x_torch)
                        t1 = time.perf_counter_ns()
                        pt_times.append((t1 - t0) / 1000.0)

                for _ in range(WARMUP_PER_BLOCK):
                    _ = rt.run(x_np)
                for _ in range(ITERS_PER_BLOCK):
                    t0 = time.perf_counter_ns()
                    _ = rt.run(x_np)
                    t1 = time.perf_counter_ns()
                    ft_times.append((t1 - t0) / 1000.0)
            else:
                for _ in range(WARMUP_PER_BLOCK):
                    _ = rt.run(x_np)
                for _ in range(ITERS_PER_BLOCK):
                    t0 = time.perf_counter_ns()
                    _ = rt.run(x_np)
                    t1 = time.perf_counter_ns()
                    ft_times.append((t1 - t0) / 1000.0)

                with torch.no_grad():
                    for _ in range(WARMUP_PER_BLOCK):
                        _ = model(x_torch)
                    for _ in range(ITERS_PER_BLOCK):
                        t0 = time.perf_counter_ns()
                        _ = model(x_torch)
                        t1 = time.perf_counter_ns()
                        pt_times.append((t1 - t0) / 1000.0)

            pt_med = float(np.median(pt_times))
            ft_med = float(np.median(ft_times))
            diff = pt_med - ft_med

            # Store full-precision unrounded observations in raw data
            blocks_local.append({
                "block_index": i + 1,
                "order": order,
                "pytorch_1thread_us": float(pt_med),
                "forgetune_e2e_us": float(ft_med),
                "paired_difference_us": float(diff)
            })

            if (i + 1) % 20 == 0:
                print(f"  Processed block {i + 1} / {N_BLOCKS} [{order}] (latest diff: {diff:+.2f} us)")

        return blocks_local

    blocks = []
    st = {}
    try:
        # Execute the predeclared 100-block experiment once with zero outcome-dependent selection bias
        blocks = run_paired_blocks()
        st = analyze_blocks(blocks)
    finally:
        torch.set_num_threads(orig_threads)
        if hasattr(rt, "close"):
            rt.close()

    pt_median = st["pt_median"]
    ft_median = st["ft_median"]
    mean_diff = st["mean_diff"]
    median_diff = st["median_diff"]
    std_diff = st["std_diff"]
    se_diff = st["se_diff"]
    df = st["df"]
    n = st["n"]
    equiv_margin_raw = st["equiv_margin_raw"]
    equiv_margin = st["equiv_margin"]
    autocorr_lag1 = st["autocorr_lag1"]
    diff_iqr = st["diff_iqr"]
    t_stat_zero = st["t_stat_zero"]
    t_stat_zero_limit = st["t_stat_zero_limit"]
    t_stat_ni = st["t_stat_ni"]
    t_stat_ni_limit = st["t_stat_ni_limit"]
    p_val_zero = st["p_val_zero"]
    p_val_ni = st["p_val_ni"]
    ci_90 = st["ci_90"]
    ci_95 = st["ci_95"]
    boot_mean_ci_90 = st["boot_mean_ci_90"]
    boot_mean_ci_95 = st["boot_mean_ci_95"]
    boot_median_ci_90 = st["boot_median_ci_90"]
    boot_median_ci_95 = st["boot_median_ci_95"]
    non_inferior = st["non_inferior"]
    tost_equivalent = st["tost_equivalent"]

    t_zero_str = _fmt_t(t_stat_zero, t_stat_zero_limit)
    t_ni_str = _fmt_t(t_stat_ni, t_stat_ni_limit)
    t_ni_hac_str = _fmt_t(st["t_stat_non_inferiority_hac"], st["t_stat_non_inferiority_hac_limit"])

    print("\n=================================================================")
    print(" STATISTICAL EVALUATION RESULTS (N=100 Paired Blocks)")
    print("=================================================================")
    print(f"  PyTorch 1T Median:        {pt_median:.2f} us")
    print(f"  ForgeTune E2E Median:     {ft_median:.2f} us")
    print(f"  Sample Mean Diff (d_bar): {mean_diff:+.2f} us (Positive => FT is faster)")
    print(f"  Sample Median Diff:       {median_diff:+.2f} us")
    print(f"  Sample Std Dev (s_d):     {std_diff:.2f} us")
    print(f"  Standard Error (SE):      {se_diff:.2f} us")
    print(f"  Difference IQR:           {diff_iqr:.2f} us")
    print(f"  Difference Autocorr (L1): {autocorr_lag1:+.4f}")
    print(f"  Degrees of Freedom (df):  {df}")
    print(f"  90% Paired t-CI (IID):    [{ci_90[0]:.2f}, {ci_90[1]:.2f}] us")
    print(f"  95% Paired t-CI (IID):    [{ci_95[0]:.2f}, {ci_95[1]:.2f}] us")
    print(f"  90% Bootstrap Mean CI:    [{boot_mean_ci_90[0]:.2f}, {boot_mean_ci_90[1]:.2f}] us")
    print(f"  95% Bootstrap Mean CI:    [{boot_mean_ci_95[0]:.2f}, {boot_mean_ci_95[1]:.2f}] us")
    print(f"  90% Bootstrap Median CI:  [{boot_median_ci_90[0]:.2f}, {boot_median_ci_90[1]:.2f}] us")
    print(f"  95% Bootstrap Median CI:  [{boot_median_ci_95[0]:.2f}, {boot_median_ci_95[1]:.2f}] us")
    print(f"  Equivalence Margin (5%):  +/- {equiv_margin:.2f} us (raw: {equiv_margin_raw:.4f} us)")
    print(f"  Zero Difference Test:     t = {t_zero_str}, p = {p_val_zero:.4e}")
    print(f"  One-Sided NI Test (IID):  t = {t_ni_str}, p = {p_val_ni:.4e}")
    print(f"  Non-Inferiority (IID):    {'DEMONSTRATED (PASS)' if non_inferior else 'NOT DEMONSTRATED'}")
    print("-----------------------------------------------------------------")
    print(" NEWEY-WEST HAC & RESAMPLING INFERENCE (Primary Robust Baseline)")
    print("-----------------------------------------------------------------")
    print(f"  HAC Bandwidth (Lag):      L=4 (Bartlett kernel)")
    print(f"  HAC Standard Error:       {st['se_hac_us']:.3f} us")
    print(f"  HAC Non-Inferiority Test: t = {t_ni_hac_str}, p = {st['p_val_non_inferiority_hac']:.4e}")
    print(f"  HAC 90% Confidence Int:   [{st['ci_90_hac'][0]:+.2f}, {st['ci_90_hac'][1]:+.2f}] us")
    print(f"  HAC 95% Confidence Int:   [{st['ci_95_hac'][0]:+.2f}, {st['ci_95_hac'][1]:+.2f}] us")
    print(f"  Non-Inferiority (HAC):    {'DEMONSTRATED (PASS)' if st['non_inferior_hac'] else 'NOT DEMONSTRATED'}")
    print(f"  Moving-Block Boot ($b=4$):{'DEMONSTRATED (PASS)' if st['mbb_pass'] else 'NOT DEMONSTRATED'}")
    print(f"  TOST Equivalence (IID):   {'DEMONSTRATED (PASS)' if st['tost_equivalent_iid'] else 'INCONCLUSIVE (CI exceeds margin)'}")
    print(f"  TOST Equivalence (HAC):   {'DEMONSTRATED (PASS)' if st['tost_equivalent_hac'] else 'INCONCLUSIVE (CI exceeds margin)'}")
    print("=================================================================")

    git_sha = "unknown"
    git_clean = False
    dirty_files = []
    source_clean = True
    try:
        git_res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
        if git_res.returncode == 0:
            git_sha = git_res.stdout.strip()
        git_st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True)
        if git_st.returncode == 0:
            raw_dirty = git_st.stdout.strip()
            git_clean = (len(raw_dirty) == 0)
            if not git_clean:
                for line in raw_dirty.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split(maxsplit=1)
                    fpath = parts[1] if len(parts) > 1 else parts[0]
                    dirty_files.append(fpath.replace("\\", "/"))
                    norm_f = fpath.replace("\\", "/")
                    if not (norm_f.startswith("reports/") or norm_f.startswith("build/")):
                        source_clean = False
    except Exception:
        pass

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    repo_tree_sha = "unknown"
    try:
        ls_res = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            cwd=repo_root,
        )
        if ls_res.returncode == 0:
            excluded_prefixes = ("build/", "reports/", ".venv/", ".pytest_cache/", "__pycache__/", "bin/")
            h_tree = hashlib.sha256()
            files = []
            for fn in ls_res.stdout.splitlines():
                fn_norm = fn.strip().replace("\\", "/")
                if not fn_norm or any(fn_norm.startswith(p) for p in excluded_prefixes):
                    continue
                if fn_norm.endswith((".pyc", ".build_meta.json")):
                    continue
                full_p = os.path.join(repo_root, fn_norm)
                if os.path.isfile(full_p):
                    files.append(fn_norm)
            for fn_norm in sorted(set(files)):
                full_p = os.path.join(repo_root, fn_norm)
                f_size = os.path.getsize(full_p)
                h_tree.update(fn_norm.encode("utf-8"))
                h_tree.update(b"\0")
                h_tree.update(str(f_size).encode("ascii"))
                h_tree.update(b"\0")
                with open(full_p, "rb") as f_in:
                    while chunk := f_in.read(65536):
                        h_tree.update(chunk)
            repo_tree_sha = h_tree.hexdigest()
    except Exception:
        pass

    import scipy
    cpu_count_logical = os.cpu_count() or 1

    # Write output JSON
    rel_dll_path = os.path.relpath(dll_path, repo_root).replace("\\", "/") if os.path.isabs(dll_path) else dll_path.replace("\\", "/")

    import uuid
    import platform as sys_platform
    cpp_path = manifest_data.get("artifacts", {}).get("cpp_source") if manifest_data else None
    rel_cpp_path = (os.path.relpath(cpp_path, repo_root).replace("\\", "/") if cpp_path and os.path.isabs(cpp_path) else str(cpp_path).replace("\\", "/")) if cpp_path else "unknown"
    cpp_sha = _compute_file_sha256(cpp_path) if (cpp_path and os.path.isfile(cpp_path)) else (manifest_data.get("artifacts", {}).get("cpp_sha256", "unknown") if manifest_data else "unknown")
    harness_path = os.path.abspath(__file__)
    harness_sha = _compute_file_sha256(harness_path) if os.path.isfile(harness_path) else "unknown"
    paired_run_id = str(uuid.uuid4())
    paired_date_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    cand_id = manifest_data.get("kernel_config", {}).get("candidate_id", "unknown") if manifest_data else "unknown"
    cand_opt = manifest_data.get("kernel_config", {}).get("opt_level", "unknown") if manifest_data else "unknown"

    res_data = {
        "metadata": {
            "run_id": paired_run_id,
            "experiment": "model_c_batch64_paired_100_blocks",
            "date_utc": paired_date_utc,
            "date": paired_date_utc,
            "model": "Model C (Small CNN)",
            "batch_size": 64,
            "paired_blocks_count": n,
            "iters_per_block": ITERS_PER_BLOCK,
            "warmup_per_block": WARMUP_PER_BLOCK,
            "seed": 42,
            "bootstrap_replicates": 10000,
            "alpha": 0.05,
            "equivalence_margin_percent": 5.0,
            "equivalence_margin_us": equiv_margin,
            "equivalence_margin_raw_us": equiv_margin_raw,
            "pytorch_threads": 1,
            "timing_boundary": "Excludes initial PyTorch-to-NumPy tensor input staging; includes native runtime shape validation, contiguous-array handling, output buffer allocation, and native kernel invocation.",
            "autocorrelation_interpretation": "Diagnostic lag-1 measurement; does not independently establish absence of temporal drift or thermal skew.",
            "native_kernel_path": rel_dll_path,
            "cpp_source_path": rel_cpp_path,
            "candidate_id": cand_id,
            "opt_level": cand_opt,
            "candidate_config": manifest_data.get("kernel_config", {}) if manifest_data else {},
            "kernel_sha256": _compute_file_sha256(dll_path) if os.path.isfile(dll_path) else "unknown",
            "cpp_sha256": cpp_sha,
            "graph_hash": expected_graph_hash,
            "compiler_sources_fingerprint": current_compiler_fp,
            "compiler_info": compiler_info,
            "git_commit": git_sha,
            "code_source_sha256": compute_code_source_sha256(repo_root),
            "working_tree_clean": git_clean,
            "source_files_clean": source_clean,
            "dirty_files": dirty_files,
            "repo_source_tree_sha256": repo_tree_sha,
            "benchmark_script_sha256": harness_sha,
            "artifact_manifest_sha256": _compute_file_sha256(manifest_path) if os.path.isfile(manifest_path) else "unknown",
            "execution_order_strategy": "deterministic_seeded_balanced_random_blocks (seed=42, 50 PT-first, 50 FT-first)",
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "cpu_count_logical": cpu_count_logical,
            "platform": sys.platform,
            "os_name": sys_platform.system(),
            "os_release": sys_platform.release(),
            "machine": sys_platform.machine(),
            "processor": sys_platform.processor()
        },
        "summary_statistics": {
            "pytorch_1thread_median_us": pt_median,
            "forgetune_e2e_median_us": ft_median,
            "mean_difference_us": mean_diff,
            "median_difference_us": median_diff,
            "std_dev_us": std_diff,
            "standard_error_us": round(se_diff, 2),
            "degrees_of_freedom": df,
            "autocorrelation_lag1": round(autocorr_lag1, 4),
            "difference_iqr_us": round(diff_iqr, 2),
            "t_stat_zero": None if t_stat_zero is None else round(t_stat_zero, 2),
            "t_stat_zero_limit": t_stat_zero_limit,
            "p_val_zero": p_val_zero,
            "t_stat_non_inferiority": None if t_stat_ni is None else float(t_stat_ni),
            "t_stat_non_inferiority_display": None if t_stat_ni is None else round(float(t_stat_ni), 2),
            "t_stat_non_inferiority_limit": t_stat_ni_limit,
            "p_val_non_inferiority": p_val_ni,
            "ci_90_percent": ci_90,
            "ci_90_percent_raw": st["ci_90_raw"],
            "ci_95_percent": ci_95,
            "newey_west_hac": {
                "primary_bandwidth_lag": 4,
                "kernel": "Bartlett",
                "standard_error_hac_us": st["se_hac_us"],
                "t_stat_zero_hac": st["t_stat_zero_hac"],
                "t_stat_zero_hac_limit": st["t_stat_zero_hac_limit"],
                "p_val_zero_hac": st["p_val_zero_hac"],
                "t_stat_non_inferiority_hac": st["t_stat_non_inferiority_hac"],
                "t_stat_non_inferiority_hac_limit": st["t_stat_non_inferiority_hac_limit"],
                "p_val_non_inferiority_hac": st["p_val_non_inferiority_hac"],
                "ci_90_percent_hac": st["ci_90_hac"],
                "ci_90_percent_hac_raw": st["ci_90_hac_raw"],
                "ci_95_percent_hac": st["ci_95_hac"],
                "non_inferiority_pass_hac": bool(st["non_inferior_hac"]),
                "sensitivity_by_lag": st["hac_sensitivity_by_lag"]
            },
            "moving_block_bootstrap": st["moving_block_bootstrap"],
            "bootstrap_ci_90": st["moving_block_bootstrap"]["mean_ci_90"],
            "bootstrap_ci_95": st["moving_block_bootstrap"]["mean_ci_95"],
            "bootstrap_mean_ci_90": st["moving_block_bootstrap"]["mean_ci_90"],
            "bootstrap_mean_ci_95": st["moving_block_bootstrap"]["mean_ci_95"],
            "bootstrap_median_ci_90": st["moving_block_bootstrap"]["median_ci_90"],
            "bootstrap_median_ci_95": st["moving_block_bootstrap"]["median_ci_95"],
            "non_inferiority_pass": bool(non_inferior),
            "non_inferiority_pass_hac": bool(st["non_inferior_hac"]),
            "tost_equivalence_pass": bool(tost_equivalent),
            "tost_equivalence_pass_iid": bool(st["tost_equivalent_iid"]),
            "tost_equivalence_pass_hac": bool(st["tost_equivalent_hac"])
        },
        "paired_blocks": blocks
    }

    out_json = os.path.abspath("reports/v2_paired_b64_benchmark_data.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res_data, f, indent=2, allow_nan=False)
    print(f"\nWrote full paired benchmark data to: {out_json}")

    # Synchronize Section 4 of reports/V2_BENCHMARK_REPORT.md
    bm_report_path = os.path.abspath("reports/V2_BENCHMARK_REPORT.md")
    if os.path.isfile(bm_report_path):
        try:
            with open(bm_report_path, "r", encoding="utf-8") as f:
                content = f.read()

            s4_marker = "## 4. Statistically Rigorous Paired Hypothesis Testing"
            s4_text = render_paired_markdown_section(res_data)

            if s4_marker in content:
                idx = content.find(s4_marker)
                new_content = content[:idx] + s4_text + "\n"
            else:
                new_content = content.rstrip() + "\n\n---\n\n" + s4_text + "\n"
            with open(bm_report_path, "w", encoding="utf-8") as f:
                f.write(new_content)
            print(f"[+] Synchronized Section 4 of {bm_report_path}")
        except Exception as ex:
            print(f"[-] Warning: Failed to synchronize Section 4: {ex}")

    if args.enforce_non_inferiority and not st["non_inferior_hac"]:
        print("\nERROR: HAC-adjusted non-inferiority gate FAILED (--enforce-non-inferiority specified).")
        sys.exit(1)

if __name__ == "__main__":
    main()
