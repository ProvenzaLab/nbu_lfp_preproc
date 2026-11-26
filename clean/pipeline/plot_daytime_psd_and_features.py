from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from config import FEATURES, PUBLICATION, VISIT_SPECTRA
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats
from statsmodels.stats.multitest import multipletests


RESPONDER_PALETTE = {False: "#785286", True: "#DAE319"}
RANDOM_STATE = 42
ALPHA = 0.05
# Benjamini-Hochberg adjusted p-values keyed by (grouping, hemisphere, feature, visit_key or None).
BH_Q: dict[tuple, float] = {}
PEAK_BANDS = ("delta", "theta", "alpha", "low_beta", "high_beta", "low_gamma", "high_gamma")
VISIT_STYLES_BY_DATE = {
    "2025-06-03": ("day 0", "#440154"),
    "2025-06-05": ("day 1", "#414487"),
    "2025-06-10": ("week 1", "#2A788E"),
    "2025-11-04": ("month 6", "#22A884"),
    "2026-02-19": ("month 9", "#7AD151"),
    "2026-05-12": ("month 12", "#FDE725"),
}


def _plot_psd_overlays(
    fits: list[dict],
    output_dir: Path,
    color_by_madrs: bool = False,
) -> list[Path]:
    madrs_values = np.asarray([fit["madrs"] for fit in fits], dtype=float)
    finite_madrs = madrs_values[np.isfinite(madrs_values)]
    if finite_madrs.size:
        low, high = float(finite_madrs.min()), float(finite_madrs.max())
        if low == high:
            high = low + 1.0
    else:
        low, high = 0.0, 1.0
    madrs_norm = plt.Normalize(low, high)
    madrs_cmap = plt.get_cmap("viridis_r")
    date_cmap = plt.get_cmap("viridis")
    outputs = []

    for hemisphere in ("left", "right"):
        hemi_fits = [fit for fit in fits if fit["hemisphere"] == hemisphere]
        dates = sorted({str(fit["date"]) for fit in hemi_fits})
        date_positions = np.linspace(0.05, 0.95, len(dates)) if len(dates) > 1 else [0.5]
        date_colors = {
            day: date_cmap(float(position))
            for day, position in zip(dates, date_positions)
        }
        fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.0))
        panels = [
            (axes[0, 0], "raw_log_power", (0, 100), "Mean 10-second fit | Raw"),
            (axes[0, 1], "aperiodic_removed_log_power", (0, 100), "Mean 10-second fit | Aperiodic removed"),
            (axes[1, 0], "raw_log_power", (0, 40), "Mean 10-second fit | Raw"),
            (axes[1, 1], "aperiodic_removed_log_power", (0, 40), "Mean 10-second fit | Aperiodic removed"),
        ]
        for axis, value_key, x_range, title in panels:
            for fit in hemi_fits:
                score = fit["madrs"]
                if color_by_madrs:
                    color = madrs_cmap(madrs_norm(score)) if np.isfinite(score) else "0.5"
                else:
                    color = date_colors[str(fit["date"])]
                label = (
                    f"{fit['date']} | MADRS={score:g}"
                    if np.isfinite(score)
                    else f"{fit['date']} | MADRS=NA"
                )
                axis.plot(
                    fit["freqs"],
                    fit[value_key],
                    color=color,
                    linewidth=0.9,
                    alpha=0.9,
                    label=label,
                )
            axis.set_xlim(*x_range)
            axis.set_title(title)
            axis.set_xlabel("Frequency (Hz)")
            axis.set_ylabel("Log10 Power")

        axes[0, 0].legend(fontsize=6, frameon=False, loc="best")
        color_label = "MADRS" if color_by_madrs else "date/condition"
        fig.suptitle(
            f"{hemisphere.title()} hemisphere | Mean of individual daytime fits by visit | color: {color_label}"
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        png_path = output_dir / f"daytime_mean_psd_{hemisphere}.png"
        pdf_path = output_dir / f"daytime_mean_psd_{hemisphere}.pdf"
        fig.savefig(png_path, dpi=200)
        fig.savefig(pdf_path)
        plt.close(fig)
        outputs.extend([png_path, pdf_path])

    return outputs


CHANNEL_IDS: dict[str, str] = {}
CHANNEL_FILE_RE = re.compile(r"spectra_highres_spectra_(?P<contacts>.+?)_(?P<side>LEFT|RIGHT)_visit")


def _load_channel_ids(channel_dir: Path) -> None:
    CHANNEL_IDS.clear()
    for path in sorted(channel_dir.glob("spectra_highres_spectra_*.pkl")):
        match = CHANNEL_FILE_RE.match(path.stem)
        if match:
            CHANNEL_IDS.setdefault(match["side"].lower(), f"{match['contacts']}_{match['side']}")


def _channel_id(hemisphere: str) -> str:
    return CHANNEL_IDS.get(hemisphere, hemisphere)


def _permutation_p(group_no: np.ndarray, group_yes: np.ndarray) -> float:
    if len(group_no) < 2 or len(group_yes) < 2:
        return np.nan
    result = stats.permutation_test(
        (group_no, group_yes),
        statistic=lambda x, y, axis: np.mean(x, axis=axis) - np.mean(y, axis=axis),
        vectorized=True,
        n_resamples=10000,
        alternative="two-sided",
        random_state=RANDOM_STATE,
    )
    return float(result.pvalue)


def _bh_adjust(p_values: list[float]) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    finite = np.isfinite(p_values)
    if finite.any():
        adjusted[finite] = multipletests(p_values[finite], method="fdr_bh")[1]
    return adjusted


def _compute_bh_q(
    features: pd.DataFrame,
    features_to_plot: list[str],
    visit_styles: dict[tuple[int, str], dict[str, object]],
    boxplot_grouping: str,
) -> None:
    """Benjamini-Hochberg adjust main-figure tests within the plotted comparison family."""
    keys, p_values = [], []
    for hemisphere in ("left", "right"):
        hemi_features = features.loc[features["hemisphere"] == hemisphere]
        for feature in features_to_plot:
            values = _feature_value_frame(hemi_features, feature, visit_styles)
            if values.empty:
                continue
            if boxplot_grouping == "response":
                no = values.loc[~values["responder"], feature].to_numpy(dtype=float)
                yes = values.loc[values["responder"], feature].to_numpy(dtype=float)
                keys.append((boxplot_grouping, hemisphere, feature, None))
                p_values.append(_permutation_p(no, yes))
            else:
                _, comparisons = _collect_visit_vs_first_stats(values, feature, "", "", "", hemisphere)
                for row in comparisons:
                    if np.isfinite(row["p_value"]):
                        keys.append((boxplot_grouping, hemisphere, feature, (row["visit"], row["date"])))
                        p_values.append(row["p_value"])
    BH_Q.clear()
    BH_Q.update(zip(keys, _bh_adjust(p_values)))


def _visit_date_sort_key(date_label: str) -> tuple[pd.Timestamp, str]:
    label = str(date_label)
    date_prefix = label.split()[0]
    try:
        parsed = pd.Timestamp(date_prefix)
    except (TypeError, ValueError):
        parsed = pd.Timestamp.max
    return parsed, label


def _build_visit_styles(features: pd.DataFrame, fits: list[dict]) -> dict[tuple[int, str], dict[str, object]]:
    categories = set()
    if {"visit", "date"}.issubset(features.columns):
        visit_frame = features.loc[:, ["visit", "date"]].dropna().drop_duplicates()
        for row in visit_frame.itertuples(index=False):
            categories.add((int(row.visit), str(row.date)))
    for fit in fits:
        categories.add((int(fit["visit"]), str(fit["date"])))

    ordered_categories = sorted(categories, key=lambda category: (category[0], *_visit_date_sort_key(category[1])))
    unmapped = [
        category for category in ordered_categories
        if category[1].split()[0] not in VISIT_STYLES_BY_DATE
    ]
    fallback_cmap = plt.get_cmap("viridis", max(len(unmapped), 1))
    visit_styles = {}
    for index, category in enumerate(ordered_categories):
        date_key = category[1].split()[0]
        if date_key in VISIT_STYLES_BY_DATE:
            label, color = VISIT_STYLES_BY_DATE[date_key]
        else:
            label = f"visit {category[0]}"
            color = fallback_cmap(unmapped.index(category))
        visit_styles[category] = {"label": label, "color": color, "order": index}
    return visit_styles


def _median_5min_features(features: pd.DataFrame) -> pd.DataFrame:
    """Collapse the 10 s feature rows to one median row per 5-minute window."""
    window = pd.to_datetime(features["datetime"], utc=True).dt.floor("5min")
    group_columns = [c for c in ("hemisphere", "visit", "date", "responder") if c in features.columns]
    value_columns = [
        c for c in features.columns
        if c not in group_columns and c != "datetime" and pd.api.types.is_numeric_dtype(features[c])
    ]
    grouped = features.assign(window=window).groupby(group_columns + ["window"], sort=False)
    medians = grouped[value_columns].median().reset_index()
    return medians.rename(columns={"window": "datetime"})


def _mean_std(values: np.ndarray) -> tuple[float, float]:
    if len(values) == 0:
        return np.nan, np.nan
    return float(np.mean(values)), float(np.std(values))


def _feature_value_frame(
    frame: pd.DataFrame,
    feature: str,
    visit_styles: dict[tuple[int, str], dict[str, object]],
) -> pd.DataFrame:
    columns = ["responder", feature]
    if {"visit", "date"}.issubset(frame.columns):
        columns.extend(["visit", "date"])
    values = frame.loc[:, columns].copy()
    values[feature] = pd.to_numeric(values[feature], errors="coerce")
    values = values.dropna(subset=[feature])
    if values.empty:
        return values

    values["responder"] = values["responder"].astype(bool)
    if {"visit", "date"}.issubset(values.columns):
        values["visit"] = pd.to_numeric(values["visit"], errors="coerce")
        values = values.dropna(subset=["visit", "date"])
        values["visit"] = values["visit"].astype(int)
        values["date"] = values["date"].astype(str)
        values["visit_key"] = list(zip(values["visit"], values["date"]))
        values["visit_label"] = values["visit_key"].map(lambda key: visit_styles[key]["label"])
        values["visit_color"] = values["visit_key"].map(lambda key: visit_styles[key]["color"])
        values["visit_order"] = values["visit_key"].map(lambda key: visit_styles[key]["order"])
    return values


def _collect_feature_stats(
    values: pd.DataFrame,
    feature: str,
    feature_label: str,
    figure_name: str,
    hemisphere: str,
) -> tuple[list[dict], list[dict]]:
    if values.empty:
        return [], []

    summary_rows = []
    comparison_rows = []
    group_no = values.loc[~values["responder"], feature].to_numpy(dtype=float)
    group_yes = values.loc[values["responder"], feature].to_numpy(dtype=float)
    for group_name, group in (("non_responder", group_no), ("responder", group_yes)):
        mean_value, std_value = _mean_std(group)
        summary_rows.append(
            {
                "figure": figure_name,
                "hemisphere": hemisphere,
                "feature": feature,
                "feature_label": feature_label,
                "summary_scope": "response_group",
                "response_group": group_name,
                "visit": pd.NA,
                "date": pd.NA,
                "visit_label": pd.NA,
                "visit_order": pd.NA,
                "n": len(group),
                "mean": mean_value,
                "std": std_value,
            }
        )

    comparison_rows.append(
        {
            "figure": figure_name,
            "hemisphere": hemisphere,
            "feature": feature,
            "feature_label": feature_label,
            "comparison": "non_responder_vs_responder",
            "visit": pd.NA,
            "date": pd.NA,
            "visit_label": pd.NA,
            "visit_order": pd.NA,
            "reference_group": "non_responder",
            "comparison_group": "responder",
            "reference_n": len(group_no),
            "comparison_n": len(group_yes),
            "p_value": _permutation_p(group_no, group_yes),
            "note": pd.NA,
        }
    )

    if {"visit", "date", "visit_label", "visit_order"}.issubset(values.columns):
        baseline = group_no
        grouped = values.groupby(["visit", "date", "visit_label", "visit_order", "responder"], sort=False)
        for (visit, date, visit_label, visit_order, responder_value), visit_frame in grouped:
            visit_values = visit_frame[feature].to_numpy(dtype=float)
            mean_value, std_value = _mean_std(visit_values)
            summary_rows.append(
                {
                    "figure": figure_name,
                    "hemisphere": hemisphere,
                    "feature": feature,
                    "feature_label": feature_label,
                    "summary_scope": "visit",
                    "response_group": "responder" if responder_value else "non_responder",
                    "visit": visit,
                    "date": date,
                    "visit_label": visit_label,
                    "visit_order": visit_order,
                    "n": len(visit_values),
                    "mean": mean_value,
                    "std": std_value,
                }
            )
            comparison_rows.append(
                {
                    "figure": figure_name,
                    "hemisphere": hemisphere,
                    "feature": feature,
                    "feature_label": feature_label,
                    "comparison": "visit_vs_non_responder",
                    "visit": visit,
                    "date": date,
                    "visit_label": visit_label,
                    "visit_order": visit_order,
                    "reference_group": "non_responder_visits",
                    "comparison_group": visit_label,
                    "reference_n": len(baseline),
                    "comparison_n": len(visit_values),
                    "p_value": _permutation_p(baseline, visit_values) if responder_value else np.nan,
                    "note": pd.NA if responder_value else "reference non-responder visit",
                }
            )

    return summary_rows, comparison_rows


def _collect_visit_vs_first_stats(
    values: pd.DataFrame,
    feature: str,
    feature_label: str,
    figure_name: str,
    channel: str,
    hemisphere: str,
) -> tuple[list[dict], list[dict]]:
    """Per-visit mean/std plus a permutation test of each visit against the first visit."""
    summary_rows = []
    comparison_rows = []
    if values.empty or "visit_order" not in values.columns:
        return summary_rows, comparison_rows

    visits = values.sort_values("visit_order").groupby(["visit", "date", "visit_label", "visit_order"], sort=False)
    reference = None
    for (visit, date, visit_label, visit_order), frame in visits:
        data = frame[feature].to_numpy(dtype=float)
        if reference is None:
            reference = (visit_label, data)
        mean_value, std_value = _mean_std(data)
        base = {
            "figure": figure_name,
            "channel": channel,
            "hemisphere": hemisphere,
            "feature": feature,
            "feature_label": feature_label,
            "visit": visit,
            "date": date,
            "visit_label": visit_label,
            "visit_order": visit_order,
        }
        summary_rows.append({**base, "summary_scope": "visit", "response_group": pd.NA, "n": len(data),
                             "mean": mean_value, "std": std_value})
        is_reference = data is reference[1]
        comparison_rows.append(
            {
                **base,
                "comparison": "visit_vs_first_visit",
                "reference_group": reference[0],
                "comparison_group": visit_label,
                "reference_n": len(reference[1]),
                "comparison_n": len(data),
                "p_value": np.nan if is_reference else _permutation_p(reference[1], data),
                "note": "reference (first visit)" if is_reference else pd.NA,
            }
        )
    return summary_rows, comparison_rows


def _collect_pooled_visit_stats(
    features: pd.DataFrame,
    feature: str,
    feature_label: str,
    figure_name: str,
    visit_styles: dict[tuple[int, str], dict[str, object]],
) -> tuple[list[dict], list[dict]]:
    values = _feature_value_frame(features, feature, visit_styles)
    summary_rows, comparison_rows = _collect_visit_vs_first_stats(
        values, feature, feature_label, figure_name, "all_channels", "all"
    )
    # Left vs right channel comparison within each visit
    for (visit, date, visit_label, visit_order), frame in values.groupby(
        ["visit", "date", "visit_label", "visit_order"], sort=False
    ):
        hemispheres = features.loc[frame.index, "hemisphere"]
        left = frame.loc[hemispheres == "left", feature].to_numpy(dtype=float)
        right = frame.loc[hemispheres == "right", feature].to_numpy(dtype=float)
        comparison_rows.append(
            {
                "figure": figure_name,
                "channel": "all_channels",
                "hemisphere": "all",
                "feature": feature,
                "feature_label": feature_label,
                "visit": visit,
                "date": date,
                "visit_label": visit_label,
                "visit_order": visit_order,
                "comparison": "left_channel_vs_right_channel",
                "reference_group": _channel_id("left"),
                "comparison_group": _channel_id("right"),
                "reference_n": len(left),
                "comparison_n": len(right),
                "p_value": _permutation_p(left, right),
                "note": pd.NA,
            }
        )
    return summary_rows, comparison_rows


def _draw_visit_brackets(axis, values: pd.DataFrame, feature: str, visit_keys: list, p_values: dict) -> None:
    whisker_max = []
    whisker_min = []
    for key in visit_keys:
        group = values.loc[values["visit_key"] == key, feature].to_numpy(dtype=float)
        q1, q3 = np.quantile(group, [0.25, 0.75])
        iqr = q3 - q1
        inliers = group[(group >= q1 - 1.5 * iqr) & (group <= q3 + 1.5 * iqr)]
        whisker_min.append(inliers.min())
        whisker_max.append(inliers.max())
    low, high = float(min(whisker_min)), float(max(whisker_max))
    span = max(high - low, np.finfo(float).eps)
    step = 0.09 * span
    y = high + 0.05 * span
    for index, key in enumerate(visit_keys[1:], start=1):
        p_value = p_values.get(key, np.nan)
        if not np.isfinite(p_value):
            continue
        axis.plot([0, 0, index, index], [y, y + 0.3 * step, y + 0.3 * step, y], linewidth=0.4, color="black")
        axis.annotate(
            "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < ALPHA else "n.s.",
            xy=((index) / 2, y + 0.3 * step),
            xytext=(0, 1),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5,
        )
        y += step
    axis.set_ylim(low - 0.04 * span, y + 0.3 * step)


def _draw_feature_panel(
    axis,
    frame: pd.DataFrame,
    feature: str,
    title: str,
    figure_name: str,
    hemisphere: str,
    visit_styles: dict[tuple[int, str], dict[str, object]],
    boxplot_grouping: str,
) -> tuple[list[dict], list[dict]]:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    feature_label = title
    values = _feature_value_frame(frame, feature, visit_styles)
    if values.empty:
        axis.set_title(title)
        axis.text(0.5, 0.5, "No fitted peaks", transform=axis.transAxes, ha="center", va="center")
        if boxplot_grouping == "response":
            axis.set_xticks([0, 1], ["NR", "R"])
        axis.set_ylabel("")
        return [], []

    if boxplot_grouping == "visits":
        if "visit_key" not in values.columns:
            raise ValueError("Visit-grouped boxplots require visit and date columns in the feature table")
        visit_keys = sorted(
            values["visit_key"].unique(),
            key=lambda key: visit_styles[key]["order"],
        )
        visit_labels = {
            key: f"{visit_styles[key]['label']}\n{key[1]}"
            for key in visit_keys
        }
        values["visit_plot_label"] = values["visit_key"].map(visit_labels)
        label_order = [visit_labels[key] for key in visit_keys]
        palette = {
            visit_labels[key]: visit_styles[key]["color"]
            for key in visit_keys
        }
        sns.boxplot(
            data=values,
            x="visit_plot_label",
            y=feature,
            order=label_order,
            hue="visit_plot_label",
            hue_order=label_order,
            palette=palette,
            dodge=False,
            boxprops={"alpha": 0.4, "linewidth": 0.45},
            whiskerprops={"linewidth": 0.45},
            capprops={"linewidth": 0.45},
            medianprops={"linewidth": 0.5},
            showfliers=False,
            showmeans=True,
            meanprops={
                "marker": "^",
                "markerfacecolor": "green",
                "markeredgecolor": "green",
                "markersize": 2,
                "markeredgewidth": 0.3,
            },
            legend=False,
            ax=axis,
        )
        # Draw the arithmetic mean explicitly so it remains easy to distinguish
        # from the median line and Seaborn's default mean marker.
        visit_means = values.groupby("visit_plot_label", sort=False)[feature].mean()
        # axis.scatter(
        #     [label_order.index(label) for label in visit_means.index],
        #     visit_means.to_numpy(dtype=float),
        #     marker="^",
        #     s=24,
        #     facecolor="green",
        #     edgecolor="black",
        #     linewidth=0.9,
        #     zorder=6,
        # )
        axis.tick_params(axis="x", labelrotation=45)
        for tick in axis.get_xticklabels():
            tick.set_ha("right")
        visit_summary, visit_comparison = _collect_visit_vs_first_stats(
            values, feature, feature_label, figure_name, _channel_id(hemisphere), hemisphere
        )
        p_values = {
            (row["visit"], row["date"]): BH_Q.get((boxplot_grouping, hemisphere, feature, (row["visit"], row["date"])), np.nan)
            for row in visit_comparison
        }
        _draw_visit_brackets(axis, values, feature, visit_keys, p_values)
    elif boxplot_grouping == "response":
        sns.boxplot(
            data=values,
            x="responder",
            y=feature,
            order=[False, True],
            hue="responder",
            hue_order=[False, True],
            palette=RESPONDER_PALETTE,
            dodge=False,
            boxprops={"alpha": 0.4, "linewidth": 0.45},
            whiskerprops={"linewidth": 0.45},
            capprops={"linewidth": 0.45},
            medianprops={"linewidth": 0.5},
            showfliers=False,
            legend=False,
            showmeans=True,
            ax=axis,
        )
    else:
        raise ValueError(f"Unsupported boxplot grouping: {boxplot_grouping}")

    group_no = values.loc[~values["responder"], feature].to_numpy(dtype=float)
    group_yes = values.loc[values["responder"], feature].to_numpy(dtype=float)
    no_mean, no_std = _mean_std(group_no)
    yes_mean, yes_std = _mean_std(group_yes)
    if boxplot_grouping == "response":
        axis.scatter(
            [0, 1],
            [no_mean, yes_mean],
            marker="^",
            color="green",
            edgecolors="black",
            s=20,
            zorder=5,
        )
        p_value = BH_Q.get((boxplot_grouping, hemisphere, feature, None), np.nan)
    else:
        p_value = np.nan
    if boxplot_grouping == "response" and np.isfinite(p_value):
        whisker_ranges = []
        for group in (group_no, group_yes):
            lower_quartile, upper_quartile = np.quantile(group, [0.25, 0.75])
            interquartile_range = upper_quartile - lower_quartile
            inliers = group[
                (group >= lower_quartile - 1.5 * interquartile_range)
                & (group <= upper_quartile + 1.5 * interquartile_range)
            ]
            whisker_ranges.append((float(inliers.min()), float(inliers.max())))

        visible_min = min(bounds[0] for bounds in whisker_ranges)
        visible_max = max(bounds[1] for bounds in whisker_ranges)
        visible_span = max(visible_max - visible_min, np.finfo(float).eps)
        gap = max(0.035 * visible_span, 0.015)
        bracket_y = visible_max + 0.15 * gap
        bracket_top = bracket_y + 0.8 * gap
        axis.plot(
            [0, 0, 1, 1],
            [bracket_y, bracket_top, bracket_top, bracket_y],
            linewidth=0.8,
            color="black",
        )
        axis.annotate(
            "*" if p_value < ALPHA else "n.s.",
            xy=(0.5, bracket_top),
            xytext=(0, 1),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5,
        )
        axis.set_ylim(visible_min - 0.04 * visible_span, bracket_top + 1.5 * gap)
        title = (
            f"{title}\np={p_value:.3g}"
            f"\nNR {no_mean:.2f} ± {no_std:.2f}"
            f"\nR {yes_mean:.2f} ± {yes_std:.2f}"
        )
    elif boxplot_grouping == "response":
        title = f"{title}\np=NA (n<2 in a group)"

    axis.set_title(title, fontsize=5, pad=3)
    axis.set_xlabel("")
    axis.set_ylabel("")
    axis.tick_params(axis="x", labelbottom=False)
    if boxplot_grouping == "response":
        axis.set_xticks([0, 1], ["NR", "R"])
    axis.tick_params(axis="both", labelsize=5, length=1.75, width=0.4)
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
    axis.grid(False)
    if boxplot_grouping == "visits":
        return visit_summary, visit_comparison
    return _collect_feature_stats(values, feature, feature_label, figure_name, hemisphere)


def _plot_feature_boxplots(
    features: pd.DataFrame,
    output_dir: Path,
    visit_styles: dict[tuple[int, str], dict[str, object]],
    boxplot_grouping: str,
    name_suffix: str = "",
) -> tuple[list[Path], list[dict], list[dict]]:
    metric_suffix = next(
        (
            suffix
            for suffix in ("peak_height", "band_power_sum")
            if all(f"{band}_{suffix}" in features.columns for band in PEAK_BANDS)
        ),
        None,
    )
    if metric_suffix is None:
        raise ValueError("Feature table must contain peak-height or band-power-sum columns for every band")

    metric_label = "Peak height" if metric_suffix == "peak_height" else "Band power sum"
    features_to_plot = [f"{band}_{metric_suffix}" for band in PEAK_BANDS]
    feature_labels = {
        f"{band}_{metric_suffix}": f"{band.replace('_', ' ').title()} {metric_label.lower()}"
        for band in PEAK_BANDS
    }
    features_to_plot.extend(["aperiodic_offset", "aperiodic_exponent"])
    feature_labels.update(
        {
            "aperiodic_offset": "Aperiodic offset",
            "aperiodic_exponent": "Aperiodic exponent",
        }
    )

    _compute_bh_q(features, features_to_plot, visit_styles, boxplot_grouping)
    # Use the standard hyphen-minus glyph for negative tick labels so minus
    # signs survive export consistently across PNG and PDF viewers.
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 5
    fig, axes = plt.subplots(4, 5, figsize=(6.5, 6.2), squeeze=False)
    summary_rows = []
    comparison_rows = []
    for hemi_index, hemisphere in enumerate(("left", "right")):
        hemi_features = features.loc[features["hemisphere"] == hemisphere]
        for feature_index, feature in enumerate(features_to_plot):
            row = hemi_index * 2 + feature_index // 5
            column = feature_index % 5
            panel_summary_rows, panel_comparison_rows = _draw_feature_panel(
                axes[row, column],
                hemi_features,
                feature,
                f"{hemisphere.title()} | {feature_labels[feature]}",
                f"daytime_specparam_features_by_{boxplot_grouping}{name_suffix}",
                hemisphere,
                visit_styles,
                boxplot_grouping=boxplot_grouping,
            )
            summary_rows.extend(panel_summary_rows)
            comparison_rows.extend(panel_comparison_rows)
        axes[hemi_index * 2, 0].set_ylabel("LFP feature [dB]", fontsize=5)
        axes[hemi_index * 2 + 1, 0].set_ylabel("LFP feature [dB]", fontsize=5)
    # There are nine features per hemisphere; leave the tenth slot blank in each block.
    axes[1, 4].set_visible(False)
    axes[3, 4].set_visible(False)

    if boxplot_grouping == "visits":
        for feature in features_to_plot:
            pooled_summary, pooled_comparison = _collect_pooled_visit_stats(
                features, feature, feature_labels[feature],
                f"daytime_specparam_features_by_{boxplot_grouping}{name_suffix}", visit_styles,
            )
            summary_rows.extend(pooled_summary)
            comparison_rows.extend(pooled_comparison)

    if boxplot_grouping == "response":
        responder_handles = [
            Patch(facecolor=RESPONDER_PALETTE[False], alpha=0.4, label="Non-responder"),
            Patch(facecolor=RESPONDER_PALETTE[True], alpha=0.4, label="Responder"),
        ]
        fig.legend(handles=responder_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False)
        title = "MADRS response"
        output_stem = f"daytime_specparam_features_by_response{name_suffix}"
    else:
        visit_handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=style["color"],
                markeredgecolor=style["color"],
                markersize=5,
                label=f"{style['label']} | {category[1]}",
            )
            for category, style in sorted(visit_styles.items(), key=lambda item: item[1]["order"])
        ]
        fig.legend(
            handles=visit_handles,
            loc="upper center",
            bbox_to_anchor=(0.73, 1.005),
            ncol=min(len(visit_handles), 4),
            frameon=False,
            fontsize=5,
        )
        title = "NBU visit"
        output_stem = f"daytime_specparam_features_by_visit{name_suffix}"
    fit_label = "5-min medians" if name_suffix else "all successful 10-second fits"
    if boxplot_grouping == "visits":
        fig.text(
            0.5, 0.005,
            "vs day 0; BH-adjusted q: * < 0.05, ** < 0.01, *** < 0.001; n.s. >= 0.05",
            ha="center", va="bottom", fontsize=5,
        )
    fig.suptitle(
        f"Daytime Specparam boxplots by {title} | {metric_label.lower()} | {fit_label}",
        y=1.08,
        fontsize=5,
    )
    fig.tight_layout(rect=[0, 0.025 if boxplot_grouping == "visits" else 0, 1, 0.92], h_pad=1.4, w_pad=0.7)
    png_path = output_dir / f"{output_stem}.png"
    pdf_path = output_dir / f"{output_stem}.pdf"
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path], summary_rows, comparison_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot individual daytime Specparam fits and feature summaries.")
    parser.add_argument("--input-dir", type=Path, default=FEATURES)
    parser.add_argument("--output-dir", type=Path, default=PUBLICATION)
    parser.add_argument(
        "--color-by-madrs",
        action="store_true",
        help="Color PSD overlays by MADRS; default assigns unique Viridis colors by date/condition (requires --run-psd).",
    )
    parser.add_argument(
        "--run-psd",
        action="store_true",
        help="Generate the left and right mean daytime PSD overlays.",
    )
    parser.add_argument(
        "--channel-dir",
        type=Path,
        default=VISIT_SPECTRA,
        help="Directory with single-channel spectra files, used to resolve channel IDs.",
    )
    parser.add_argument(
        "--boxplot-grouping",
        choices=("visits", "response"),
        default="visits",
        help="Group boxplots by NBU visit (default) or by responder status.",
    )
    parser.add_argument(
        "--median-5min",
        action="store_true",
        help="Run boxplot statistics on the median feature value of each 5-minute window instead of every 10 s fit.",
    )
    args = parser.parse_args()
    if args.color_by_madrs and not args.run_psd:
        parser.error("--color-by-madrs requires --run-psd")

    feature_path = args.input_dir / "daytime_specparam_10s_features.csv"
    curve_path = args.input_dir / "daytime_specparam_fits.pkl"
    features = pd.read_csv(feature_path)
    with curve_path.open("rb") as file:
        fits = pickle.load(file)
    if features.empty or not fits:
        raise ValueError(f"No fit results found in {args.input_dir}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    _load_channel_ids(args.channel_dir)
    visit_styles = _build_visit_styles(features, fits)
    for hemisphere in ("left", "right"):
        curve_frames = []
        for fit in fits:
            if fit["hemisphere"] != hemisphere:
                continue
            curve_frames.append(pd.DataFrame({
                "hemisphere": hemisphere, "visit": fit["visit"], "date": fit["date"],
                "frequency_hz": fit["freqs"], "raw_log10_power": fit["raw_log_power"],
                "aperiodic_removed_log10_power": fit["aperiodic_removed_log_power"],
            }))
        pd.concat(curve_frames, ignore_index=True).to_csv(
            args.output_dir / f"daytime_psd_{hemisphere}.csv", index=False)
    name_suffix = "_median5min" if args.median_5min else ""
    if args.median_5min:
        features = _median_5min_features(features)
        features.to_csv(args.output_dir / "daytime_neural_features_5min.csv", index=False)
    outputs = []
    if args.run_psd:
        outputs.extend(_plot_psd_overlays(fits, args.output_dir, color_by_madrs=args.color_by_madrs))
    feature_outputs, feature_summary_rows, feature_comparison_rows = _plot_feature_boxplots(
        features,
        args.output_dir,
        visit_styles,
        boxplot_grouping=args.boxplot_grouping,
        name_suffix=name_suffix,
    )
    outputs.extend(feature_outputs)
    paper_summary_rows = []
    paper_comparison_rows = []
    summary_path = args.output_dir / f"boxplot_summary_stats{name_suffix}.csv"
    comparison_path = args.output_dir / f"boxplot_permutation_tests{name_suffix}.csv"
    summary_frame = pd.DataFrame(feature_summary_rows + paper_summary_rows).sort_values(
        ["figure", "hemisphere", "feature", "summary_scope", "visit_order", "response_group"],
        na_position="last",
    )
    comparison_frame = pd.DataFrame(feature_comparison_rows + paper_comparison_rows).sort_values(
        ["figure", "hemisphere", "feature", "comparison", "visit_order"],
        na_position="last",
    )
    summary_frame.to_csv(summary_path, index=False)
    comparison_frame.to_csv(comparison_path, index=False)
    outputs.extend([summary_path, comparison_path])
    if args.boxplot_grouping == "visits":
        keys = ["figure", "channel", "hemisphere", "feature", "feature_label", "visit", "date", "visit_label", "visit_order"]
        visit_comparison = comparison_frame.loc[comparison_frame["comparison"] == "visit_vs_first_visit"]
        merged = summary_frame.loc[summary_frame["summary_scope"] == "visit"].merge(
            visit_comparison[keys + ["reference_group", "p_value", "note"]], on=keys, how="left"
        )
        in_family = merged["channel"] != "all_channels"
        merged["q_value_bh"] = np.nan
        merged.loc[in_family, "q_value_bh"] = [
            BH_Q.get(("visits", row.hemisphere, row.feature, (row.visit, row.date)), np.nan)
            for row in merged.loc[in_family].itertuples()
        ]
        # Pooled (all channels) tests form their own BH family per figure.
        for _, group in merged.loc[~in_family].groupby("figure"):
            merged.loc[group.index, "q_value_bh"] = _bh_adjust(group["p_value"].to_numpy(dtype=float))
        merged["alpha_bh"] = ALPHA
        merged["significant_bh"] = merged["q_value_bh"] < ALPHA
        merged_path = args.output_dir / f"visit_vs_first_visit_stats{name_suffix}.csv"
        merged.drop(columns=["response_group", "summary_scope"]).to_csv(merged_path, index=False)
        outputs.append(merged_path)

    for output in outputs:
        print(f"Saved {output}")


if __name__ == "__main__":
    main()
