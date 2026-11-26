"""Plot the four-column NBU stimulation overview and export displayed settings."""

from __future__ import annotations

import pickle
import argparse
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import pandas as pd


from config import STIMULATION, PUBLICATION, SLEEP_ONSET
HERE = STIMULATION
import extract_stimulation_settings as stim  # noqa: E402


TIMEZONE = ZoneInfo(stim.LOCAL_TZ)
FEATURES = (
    ("stim_amplitude_mA", "Amplitude", "mA"),
    ("pulse_width_us", "Pulse width", "µs"),
    ("frequency_Hz", "Frequency", "Hz"),
    ("impedance_ohm", "Impedance", "Ω"),
    ("teed_uW", "TEED power", "µW"),
)
SIDE_COLORS = {"left": "#2864a5", "right": "#c15a27"}
VISIT_TITLES = {
    "day -1": "Day -1",
    "day 0": "Day 0",
    "week 1": "Week 1",
    "month 6": "Month 6",
    "month 9": "Month 9",
    "year 1": "Year 1",
}


def _as_local(value) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize(stim.LOCAL_TZ) if timestamp.tzinfo is None else timestamp.tz_convert(stim.LOCAL_TZ)


def _states_for_side(duration_frame: pd.DataFrame, side: str) -> pd.DataFrame:
    states = duration_frame.loc[duration_frame.hemisphere.eq(side)].drop_duplicates("setting_start", keep="first")
    states = states.copy()
    states["setting_start"] = pd.to_datetime(states["setting_start"], format="mixed", utc=True).dt.tz_convert(stim.LOCAL_TZ)
    states["setting_end"] = pd.to_datetime(states["setting_end"], format="mixed", utc=True).dt.tz_convert(stim.LOCAL_TZ)
    return states.sort_values("setting_start").reset_index(drop=True)


def _add_impedance_and_teed(states, impedance):
    """Split setting intervals at impedance updates; use latest prior measurement."""
    rows = []
    for _, setting in states.iterrows():
        updates = impedance.loc[(impedance.time > setting.setting_start) &
                                (impedance.time < setting.setting_end), 'time'].tolist()
        cuts = [setting.setting_start, *updates, setting.setting_end]
        for start, end in zip(cuts[:-1], cuts[1:]):
            prior = impedance.loc[impedance.time <= start]
            if prior.empty:
                raise ValueError(f'No prior impedance at {start}')
            measurement = prior.iloc[-1]
            row = setting.to_dict()
            row.update(setting_start=start, setting_end=end,
                       impedance_ohm=measurement.ResultValue, impedance_date=measurement.time)
            row['teed_uW'] = (row['stim_amplitude_mA']**2 * row['impedance_ohm'] *
                              row['pulse_width_us'] * row['frequency_Hz'] / 1e6)
            rows.append(row)
    return pd.DataFrame(rows)


def _draw_side(axis, states: pd.DataFrame, side: str, start: pd.Timestamp, end: pd.Timestamp, column: str):
    selected = states.loc[(states.setting_end > start) & (states.setting_start < end)].copy()
    if selected.empty:
        return
    starts = []
    ends = []
    values = []
    for row in selected.itertuples(index=False):
        left = max(start, row.setting_start)
        right = min(end, row.setting_end)
        if right <= left:
            continue
        starts.append(left)
        ends.append(right)
        values.append(float(getattr(row, column)) if pd.notna(getattr(row, column)) else float("nan"))
    if not values:
        return

    # These are setting intervals, so draw each setting as a horizontal step
    # and connect real parameter changes vertically.
    color = SIDE_COLORS[side]
    for index, (left, right, value) in enumerate(zip(starts, ends, values)):
        axis.hlines(value, left, right, color=color, linewidth=2.0)
        if index and starts[index] == ends[index - 1] and values[index] != values[index - 1]:
            axis.vlines(starts[index], values[index - 1], value, color=color, linewidth=1.5)


def _stacked_figure(figure_specs, fixed_impedance=None):
    """Four parameter columns with both hemispheres overlaid per visit."""
    plt.rcParams.update({"font.size": 5, "axes.titlesize": 5,
                         "axes.labelsize": 5, "xtick.labelsize": 5,
                         "ytick.labelsize": 5, "legend.fontsize": 5,
                         "figure.titlesize": 5, "pdf.fonttype": 42})
    # Both initial specs use the same complete state frames: join their windows.
    first, second = figure_specs[:2]
    specs = [("Day −1 / Day 0", first[1], first[2], first[3], second[4], first[5]),
             *figure_specs[2:]]
    def contact_label(cathode, anode):
        return f"{stim._compact_contact(cathode)}− / {stim._compact_contact(anode)}+"

    contact_labels = sorted({contact_label(c, a)
                             for spec in specs for states in spec[1:3]
                             for c, a in zip(states.cathode, states.anode)})
    contact_codes = {label: index for index, label in enumerate(contact_labels)}
    features = (*FEATURES[:2], ("teed_mW", "TEED power", "mW"),
                ("contact_code", "Contacts (cathode− / anode+)", ""))
    fig, axes = plt.subplots(len(specs), 4, figsize=(7.2, 4.8), squeeze=False)
    column_limits = {feature: [] for feature, _, _ in features}
    plotted_settings = []
    # Display assumption requested by the user: carry the first recorded ON
    # settings backward to the first logged therapy ON event.
    gap_end = _as_local("2025-06-04T22:56:14-05:00")
    first_logged_on = _as_local("2025-06-04T12:19:06-05:00")
    for row, (key, left, right, start, end, sleeps) in enumerate(specs):
        left, right = left.copy(), right.copy()
        if row == 0:
            shifted = []
            for states in (left, right):
                before_on = states.loc[states.setting_start < first_logged_on].copy()
                before_on["setting_end"] = before_on.setting_end.clip(upper=first_logged_on)
                before_on["stim_amplitude_mA"] = 0.0
                before_on["teed_uW"] = 0.0
                for feature in ("pulse_width_us", "frequency_Hz"):
                    before_on[feature] = float("nan")
                after_on = states.loc[states.setting_end > gap_end].copy()
                after_on.loc[after_on.setting_start.eq(gap_end), "setting_start"] = first_logged_on
                shifted.append(pd.concat([before_on, after_on], ignore_index=True))
            left, right = shifted
        for states in (left, right):
            states["teed_mW"] = states["teed_uW"] / 1000
            states["contact_code"] = [contact_codes[contact_label(c, a)]
                                      for c, a in zip(states.cathode, states.anode)]
            if row == 0:
                states.loc[states.setting_start < first_logged_on, "contact_code"] = float("nan")
            exported = states.copy()
            exported["display_visit"] = key
            exported.loc[exported.contact_code.isna(), ["cathode", "anode"]] = None
            exported["settings_assumed_from_first_recorded_on"] = (row == 0) & (exported.setting_start >= first_logged_on) & (exported.setting_start < gap_end)
            plotted_settings.append(exported)
            for feature, _, _ in features:
                visible = states.loc[(states.setting_end > start) & (states.setting_start < end), feature]
                column_limits[feature].extend(visible.dropna().tolist())
        for col, (feature, label, unit) in enumerate(features):
            axis = axes[row, col]
            for sleep_start, sleep_end in sleeps:
                shade_start, shade_end = max(start, sleep_start), min(end, sleep_end)
                if shade_end > shade_start:
                    axis.axvspan(shade_start, shade_end, color="#9bb9d3", alpha=.34, linewidth=0)
            for side, states in (("left", left), ("right", right)):
                before = len(axis.collections)
                _draw_side(axis, states, side, start, end, feature)
                for collection in axis.collections[before:]:
                    collection.set_linewidth(.75)
                    # Dashes keep identical left/right settings visible.
                    if side == "right":
                        collection.set_linestyle((0, (3, 2)))
            if row == 0:
                axis.axvline(first_logged_on, color="#555555", linestyle="--", linewidth=.6)
                axis.annotate("Stim ON", xy=(first_logged_on, .96),
                              xycoords=("data", "axes fraction"), xytext=(2, 0),
                              textcoords="offset points", ha="left", va="top",
                              fontsize=5, color="#555555")
            axis.set_xlim(start, end)
            axis.set_ylabel({
                "stim_amplitude_mA": "[mA]",
                "pulse_width_us": "[µs]",
                "frequency_Hz": "Frequency [Hz]",
                "teed_mW": "[mW]",
                "contact_code": "",
            }[feature], labelpad=1)
            axis.grid(axis="y", alpha=.25, linewidth=.35)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(width=.4, length=2, pad=1)
            hour_step = max(1, int((end - start).total_seconds() / 3600 / 2.5))
            ticks = pd.date_range(start.ceil("h"), end.floor("h"), freq=f"{hour_step}h")
            axis.set_xticks(ticks)
            tick_labels = axis.get_xticklabels()
            for tick_label in tick_labels:
                tick_label.set_ha("center")
            axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=TIMEZONE))
            if row == 0:
                axis.set_title(label, pad=4)
        axes[row, 0].annotate(
            VISIT_TITLES.get(key, key), xy=(-.29, .5), xycoords="axes fraction",
            rotation=90, ha="center", va="center", fontsize=5, fontweight="bold",
        )
    for col, (feature, _, _) in enumerate(features):
        values = column_limits[feature]
        low, high = min(values), max(values)
        padding = (high - low) * .06 if high > low else max(abs(low) * .05, .05)
        for axis in axes[:, col]:
            if feature == "pulse_width_us":
                axis.set_ylim(80, 130)
            elif feature == "stim_amplitude_mA":
                axis.set_ylim(3, 5)
                axis.set_yticks([3, 3.5, 4, 4.5, 5])
                if axis is axes[0, col]:
                    axis.set_ylim(0, 5)
                    axis.set_yticks(range(6))
            else:
                axis.set_ylim(low - padding, high + padding)
            if feature == "contact_code":
                axis.set_yticks(range(len(contact_labels)), contact_labels)
                axis.set_ylim(-.4, len(contact_labels) - .6)
                axis.tick_params(axis="y", labelsize=5)
    pd.concat(plotted_settings, ignore_index=True).to_csv(PUBLICATION / "nbu_stimulation_settings.csv", index=False)
    fig.suptitle("NBU stimulation settings", y=.99)
    fig.supxlabel("Time of day", fontsize=5, y=.008)
    handles = [Line2D([], [], color=SIDE_COLORS["left"], lw=.75, label="Left"),
               Line2D([], [], color=SIDE_COLORS["right"], lw=.75, ls="--", label="Right"),
               Patch(facecolor="#9bb9d3", alpha=.5, label="Sleep / nighttime"),
               Line2D([], [], color="#555555", lw=.6, ls="--", label="First stimulation ON timepoint")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .968),
               frameon=False, ncol=4)
    fig.subplots_adjust(left=.075, right=.98, top=.89, bottom=.075, hspace=.48, wspace=.25)
    # Compact numeric columns; reserve a wider label gutter for contacts.
    for col, (x, width) in enumerate(((.075, .17), (.295, .17), (.515, .17), (.81, .17))):
        for axis in axes[:, col]:
            position = axis.get_position()
            axis.set_position([x, position.y0, width, position.height])
    return fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed-impedance-ohm', type=float, default=1000)
    parser.add_argument('--stacked-parameters', action='store_true',
                        help='One page with four parameter columns and colored hemispheres per visit.')
    args = parser.parse_args()
    if args.fixed_impedance_ohm is not None and args.fixed_impedance_ohm <= 0:
        parser.error('Impedance must be positive')
    impedance = pd.DataFrame({'SessionDate': ['1900-01-01T00:00:00Z'] * 2,
                              'Hemisphere': ['Left', 'Right'],
                              'ResultValue': [args.fixed_impedance_ohm] * 2})
    impedance['time'] = pd.to_datetime(impedance.SessionDate, utc=True).dt.tz_convert(stim.LOCAL_TZ)
    impedance['hemisphere'] = impedance.Hemisphere.str.lower()
    impedance = impedance.groupby(['hemisphere', 'time'], as_index=False).ResultValue.mean()
    duration_frames = {}
    for folder, _ in stim.VISITS:
        duration_frames[folder] = pd.read_csv(HERE / f"{folder}_stim_setting_durations.csv")

    with stim.OURA_PATH.open("rb") as file:
        oura = pickle.load(file)
    with SLEEP_ONSET.open("rb") as file:
        onset_data = pickle.load(file)

    figure_specs = []
    for folder, visit_label in stim.VISITS:
        duration_frame = duration_frames[folder]
        left_states = _states_for_side(duration_frame, "left")
        right_states = _states_for_side(duration_frame, "right")
        left_states = _add_impedance_and_teed(left_states, impedance[impedance.hemisphere.eq('left')].sort_values('time'))
        right_states = _add_impedance_and_teed(right_states, impedance[impedance.hemisphere.eq('right')].sort_values('time'))
        start_date, end_date = (pd.Timestamp(value) for value in folder.split("_"))
        sleep_intervals = stim._sleep_intervals(oura, start_date, end_date, onset_data)

        if folder == stim.VISITS[0][0]:
            change_frame = pd.read_csv(HERE / f"{folder}_stim_parameter_changes.csv")
            left_amp = pd.to_numeric(change_frame.left_stim_amplitude_mA, errors="coerce")
            right_amp = pd.to_numeric(change_frame.right_stim_amplitude_mA, errors="coerce")
            onset = _as_local(change_frame.loc[(left_amp > 0) | (right_amp > 0), "timestamp"].min())
            visit_start = min(left_states.setting_start.min(), right_states.setting_start.min())
            visit_end = max(left_states.setting_end.max(), right_states.setting_end.max())
            figure_specs.extend([
                ("day -1", left_states, right_states, visit_start, onset, sleep_intervals),
                ("day 0", left_states, right_states, onset, visit_end, sleep_intervals),
            ])
        else:
            visit_start = min(left_states.setting_start.min(), right_states.setting_start.min())
            visit_end = max(left_states.setting_end.max(), right_states.setting_end.max())
            figure_specs.append((visit_label, left_states, right_states, visit_start, visit_end, sleep_intervals))

    PUBLICATION.mkdir(parents=True, exist_ok=True)
    output_pdf = PUBLICATION / "nbu_stimulation_settings.pdf"
    fig = _stacked_figure(figure_specs, args.fixed_impedance_ohm)
    fig.savefig(output_pdf)
    fig.savefig(output_pdf.with_suffix(".png"), dpi=180)
    plt.close(fig)
    print(f"Wrote {output_pdf}")


if __name__ == "__main__":
    main()
