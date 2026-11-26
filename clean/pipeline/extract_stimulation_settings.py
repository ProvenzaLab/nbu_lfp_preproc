"""Extract verified stim transitions and elapsed setting durations per visit."""

from __future__ import annotations

import pickle
import json
from functools import lru_cache
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


from config import PROJECT_ROOT, NBU_ROOT, JSON_ROOT, OURA as OURA_PATH, STIMULATION as OUTPUT_DIR, SLEEP_ONSET
VISITS = (
    ("2025-06-03_2025-06-05", "day -1/day 0"),
    ("2025-06-10_2025-06-11", "week 1"),
    ("2025-11-04_2025-11-05", "month 6"),
    ("2026-02-19_2026-02-20", "month 9"),
    ("2026-05-12_2026-05-13", "year 1"),
)
SIDES = ("left", "right")
PARAMS = ("stim_cathode", "stim_anode", "pulse_width", "suspend_amplitude", "frequency")
SIDE_COLUMNS = {
    side: [f"{side}_{parameter}" for parameter in PARAMS]
    for side in SIDES
}
READ_COLUMNS = [column for side in SIDES for column in SIDE_COLUMNS[side]] + ["CT_times", "filename"]
BATCH_SIZE = 500_000
LOCAL_TZ = "America/Chicago"
SAMPLE_TICK = pd.Timedelta(milliseconds=4)

# These reports were annotated with stale GroupHistory settings in the input
# parquet. Their streaming telemetry and therapy snapshots are constant, so
# filename is sufficient to map settings onto the existing corrected timeline.
VERIFIED_STREAM_REPORTS = {
    "Report_Json_Session_Report_20250611T105723.json",
    "Report_Json_Session_Report_20250611T110131.json",
}



@lru_cache(maxsize=None)
def _verified_stream_settings(filename):
    with (JSON_ROOT / filename).open() as file:
        report = json.load(file)
    streams = report["BrainSenseLfp"]
    if not streams or any(report["Stimulation"][key] != "StimStatusDef.ON"
                          for key in ("InitialStimStatus", "FinalStimStatus")):
        raise ValueError(f"Cannot apply verified ON correction for {filename}")
    result = {}
    for side in SIDES:
        hemisphere = side.title()
        amplitudes = {row[hemisphere]["mA"] for stream in streams for row in stream["LfpData"]}
        snapshots = []
        for stream in streams:
            snapshot = stream["TherapySnapshot"][hemisphere]
            contacts = lambda polarity: tuple(
                electrode["Electrode"].removeprefix("ElectrodeDef.")
                for electrode in snapshot["ElectrodeState"]
                if electrode["ElectrodeStateResult"] == f"ElectrodeStateDef.{polarity}"
            )
            snapshots.append((contacts("Negative"), contacts("Positive"),
                              snapshot["PulseWidthInMicroSecond"], snapshot["RateInHertz"]))
        if len(amplitudes) != 1 or len(set(snapshots)) != 1:
            raise ValueError(f"Variable stream settings in {filename}; needs time alignment")
        amplitude = next(iter(amplitudes))
        if amplitude <= 0:
            raise ValueError(f"Expected nonzero telemetry in {filename}")
        cathode, anode, width, frequency = snapshots[0]
        result[side] = (cathode, anode, width, amplitude, frequency)
    return result


def _correct_verified_streams(frame):
    """Use actual stream telemetry for the two audited week 1 reports."""
    for filename in VERIFIED_STREAM_REPORTS.intersection(frame["filename"].unique()):
        mask = frame["filename"].eq(filename)
        for side, values in _verified_stream_settings(filename).items():
            for column, value in zip(SIDE_COLUMNS[side], values):
                if isinstance(value, tuple):
                    frame.loc[mask, column] = pd.Series(
                        [value] * int(mask.sum()), index=frame.index[mask], dtype=object
                    )
                else:
                    frame.loc[mask, column] = value
    return frame


def _as_contacts(value) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple, np.ndarray)):
        return tuple(str(item) for item in value if item is not None)
    return (str(value),)


def _same(left, right) -> bool:
    if isinstance(left, tuple) or isinstance(right, tuple):
        return left == right
    left_missing = pd.isna(left)
    right_missing = pd.isna(right)
    if left_missing and right_missing:
        return True
    return bool(left == right)


def _oura_sleep_intervals(oura: dict, start_date: pd.Timestamp, end_date: pd.Timestamp):
    """Build candidate Oura sleep windows from contiguous sleeping-phase epochs."""
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for day in pd.date_range(start_date - pd.Timedelta(days=1), end_date + pd.Timedelta(days=1), freq="D"):
        entry = oura.get(f"TRBD001_{day:%Y-%m-%d}", {})
        phases = entry.get("sleep_phases") if isinstance(entry, dict) else None
        if not isinstance(phases, (pd.DataFrame, pd.Series)) or phases.empty:
            continue
        if isinstance(phases, pd.DataFrame):
            column = "sleep_phase_5_min" if "sleep_phase_5_min" in phases else phases.columns[0]
            phases = phases[column]
        phases = pd.to_numeric(phases, errors="coerce").dropna().sort_index()
        asleep = pd.DatetimeIndex(phases.index[phases.isin([1, 2, 3])])
        if asleep.tz is None:
            asleep = asleep.tz_localize(LOCAL_TZ)
        else:
            asleep = asleep.tz_convert(LOCAL_TZ)
        if len(asleep) == 0:
            continue
        first = last = asleep[0]
        for timestamp in asleep[1:]:
            if timestamp - last > pd.Timedelta(minutes=30):
                intervals.append((first, last + pd.Timedelta(minutes=5)))
                first = timestamp
            last = timestamp
        intervals.append((first, last + pd.Timedelta(minutes=5)))
    return sorted(intervals)


def _sleep_intervals(oura: dict, start_date: pd.Timestamp, end_date: pd.Timestamp, onset_data: pd.DataFrame):
    """Prefer onset-pickle sleep intervals; fall back to Oura only overnight."""
    onset_data = onset_data.copy()
    onset_data["nbu_visit"] = pd.to_datetime(onset_data["nbu_visit"], errors="coerce").dt.strftime("%Y-%m-%d")
    onset_by_date = defaultdict(list)
    for row in onset_data.itertuples(index=False):
        if pd.isna(row.sleep_start) or pd.isna(row.sleep_end) or pd.isna(row.nbu_visit):
            continue
        sleep_start = pd.Timestamp(row.sleep_start)
        sleep_end = pd.Timestamp(row.sleep_end)
        if sleep_start.tzinfo is None:
            sleep_start = sleep_start.tz_localize(LOCAL_TZ)
        else:
            sleep_start = sleep_start.tz_convert(LOCAL_TZ)
        if sleep_end.tzinfo is None:
            sleep_end = sleep_end.tz_localize(LOCAL_TZ)
        else:
            sleep_end = sleep_end.tz_convert(LOCAL_TZ)
        if sleep_end <= sleep_start:
            sleep_end += pd.Timedelta(days=1)
        onset_by_date[str(row.nbu_visit)].append((sleep_start, sleep_end))

    fallback = _oura_sleep_intervals(oura, start_date - pd.Timedelta(days=1), end_date + pd.Timedelta(days=1))
    intervals = []
    for date in pd.date_range(start_date, end_date, freq="D"):
        date_key = date.strftime("%Y-%m-%d")
        exact = onset_by_date.get(date_key, [])
        valid_exact = [(left, right) for left, right in exact if right > left]
        if valid_exact:
            intervals.extend(valid_exact)
            continue

        overnight_start = date.tz_localize(LOCAL_TZ) + pd.Timedelta(hours=20)
        overnight_end = date.tz_localize(LOCAL_TZ) + pd.Timedelta(days=1, hours=8)
        for sleep_start, sleep_end in fallback:
            left = max(sleep_start, overnight_start)
            right = min(sleep_end, overnight_end)
            if right > left:
                intervals.append((left, right))

    # Merge overlapping intervals (including duplicates from adjacent Oura dates).
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


def _period_at(timestamp: pd.Timestamp, sleep_intervals) -> str:
    return "nighttime" if any(start <= timestamp < end for start, end in sleep_intervals) else "daytime"


def _split_interval(start, end, sleep_intervals, stim_on):
    """Partition a setting interval by Oura sleep windows and stim-on split."""
    cuts = {start, end}
    for sleep_start, sleep_end in sleep_intervals:
        if start < sleep_start < end:
            cuts.add(sleep_start)
        if start < sleep_end < end:
            cuts.add(sleep_end)
    if stim_on is not None and start < stim_on < end:
        cuts.add(stim_on)
    cuts = sorted(cuts)
    for left, right in zip(cuts[:-1], cuts[1:]):
        if right <= left:
            continue
        midpoint = left + (right - left) / 2
        segment = "visit" if stim_on is None else ("day -1" if midpoint < stim_on else "day 0")
        yield segment, _period_at(midpoint, sleep_intervals), left, right


def _daytime_and_sleep_splits(start, end, daytime_sleep, selected_sleep, stim_on):
    """Keep the prior daytime classification; use selected intervals for sleep."""
    for segment, period, left, right in _split_interval(start, end, daytime_sleep, stim_on):
        if period == "daytime":
            yield segment, period, left, right
    for segment, period, left, right in _split_interval(start, end, selected_sleep, stim_on):
        if period == "nighttime":
            yield segment, period, left, right


def _find_stim_on(path: Path) -> pd.Timestamp:
    """Find the first nonzero recorded amplitude, using row-group stats to skip off data."""
    parquet = pq.ParquetFile(path)
    left_index = parquet.schema_arrow.get_field_index("left_suspend_amplitude")
    right_index = parquet.schema_arrow.get_field_index("right_suspend_amplitude")
    columns = ["CT_times", "left_suspend_amplitude", "right_suspend_amplitude"]
    for row_group in range(parquet.metadata.num_row_groups):
        metadata = parquet.metadata.row_group(row_group)
        left_stats = metadata.column(left_index).statistics
        right_stats = metadata.column(right_index).statistics
        left_max = left_stats.max if left_stats else float("inf")
        right_max = right_stats.max if right_stats else float("inf")
        if max(left_max, right_max) <= 0:
            continue
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, row_groups=[row_group], columns=columns):
            values = batch.to_pydict()
            left = np.asarray(values["left_suspend_amplitude"], dtype=float)
            right = np.asarray(values["right_suspend_amplitude"], dtype=float)
            active = (np.nan_to_num(left, nan=0.0) > 0) | (np.nan_to_num(right, nan=0.0) > 0)
            if active.any():
                timestamp = pd.Timestamp(values["CT_times"][int(np.flatnonzero(active)[0])])
                return timestamp.tz_convert(LOCAL_TZ) if timestamp.tzinfo else timestamp.tz_localize(LOCAL_TZ)
    raise ValueError(f"No nonzero stimulation amplitude found in {path}")


def _settings_from_row(row, side):
    return {
        "cathode": row[f"{side}_stim_cathode"],
        "anode": row[f"{side}_stim_anode"],
        "pulse_width_us": row[f"{side}_pulse_width"],
        "stim_amplitude_mA": row[f"{side}_suspend_amplitude"],
        "frequency_Hz": row[f"{side}_frequency"],
    }


def _event_record(label, timestamp, row, stim_on):
    segment = "visit" if stim_on is None else ("day -1" if timestamp < stim_on else "day 0")
    record = {"visit": label, "segment": segment, "timestamp": timestamp.isoformat()}
    for side in SIDES:
        settings = _settings_from_row(row, side)
        record[f"{side}_cathode"] = ";".join(settings["cathode"])
        record[f"{side}_anode"] = ";".join(settings["anode"])
        record[f"{side}_pulse_width_us"] = settings["pulse_width_us"]
        record[f"{side}_stim_amplitude_mA"] = settings["stim_amplitude_mA"]
        record[f"{side}_frequency_Hz"] = settings["frequency_Hz"]
    return record


def _exact_changes(frame, previous):
    """Compare every parameter field directly; return side and joint change indices."""
    side_changes = {}
    for side in SIDES:
        changed = np.zeros(len(frame), dtype=bool)
        for column in SIDE_COLUMNS[side]:
            values = frame[column]
            field_changed = values.ne(values.shift()).fillna(True).to_numpy(dtype=bool, copy=True)
            if previous is not None:
                field_changed[0] = not _same(values.iloc[0], previous[column])
            changed |= field_changed
        if previous is None:
            changed[0] = True
        side_changes[side] = changed
    joint = side_changes["left"] | side_changes["right"]
    return side_changes, joint


def _process_visit(folder, label, oura, stim_on, previous_event_times, onset_data):
    parquet_path = NBU_ROOT / folder / "LFP" / "clean" / "timedomain_LFP.parq"
    parquet = pq.ParquetFile(parquet_path)
    start_date, end_date = (pd.Timestamp(value) for value in folder.split("_"))
    sleep_intervals = _sleep_intervals(oura, start_date, end_date, onset_data)
    daytime_sleep = _oura_sleep_intervals(oura, start_date, end_date)

    side_events = {side: [] for side in SIDES}
    joint_events = []
    previous = None
    previous_time = None
    first_time = None
    last_time = None

    for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=READ_COLUMNS):
        frame = batch.to_pandas()
        frame["CT_times"] = pd.to_datetime(frame["CT_times"], errors="coerce")
        frame = frame.dropna(subset=["CT_times"]).reset_index(drop=True)
        if frame.empty:
            continue
        for side in SIDES:
            for contact_column in (f"{side}_stim_cathode", f"{side}_stim_anode"):
                frame[contact_column] = frame[contact_column].map(_as_contacts)
        frame = _correct_verified_streams(frame)
        if not frame["CT_times"].is_monotonic_increasing or (previous_time is not None and frame["CT_times"].iloc[0] < previous_time):
            raise ValueError(f"CT_times are not ordered in {parquet_path}; cannot assign interval durations safely")

        side_changes, joint_changes = _exact_changes(frame, previous)
        for side in SIDES:
            for index in np.flatnonzero(side_changes[side]):
                row = frame.iloc[index]
                timestamp = pd.Timestamp(row["CT_times"])
                side_events[side].append((timestamp, _settings_from_row(row, side)))
        for index in np.flatnonzero(joint_changes):
            row = frame.iloc[index]
            timestamp = pd.Timestamp(row["CT_times"])
            joint_events.append(_event_record(label, timestamp, row, stim_on))

        first_time = pd.Timestamp(frame["CT_times"].iloc[0]) if first_time is None else first_time
        last_time = pd.Timestamp(frame["CT_times"].iloc[-1])
        previous_time = last_time
        previous = {column: frame[column].iloc[-1] for side in SIDES for column in SIDE_COLUMNS[side]}

    if first_time is None:
        raise ValueError(f"No usable CT_times rows in {parquet_path}")

    changes = pd.DataFrame(joint_events)
    change_path = OUTPUT_DIR / f"{folder}_stim_parameter_changes.csv"
    changes.to_csv(change_path, index=False)
    new_times = set(changes["timestamp"].tolist())
    old_times = previous_event_times.get(folder)
    if old_times is not None:
        missing = sorted(old_times - new_times)
        added = sorted(new_times - old_times)
        if missing or added:
            print(f"{folder}: direct comparison differs from earlier log (removed={missing}, added={added})")
        else:
            print(f"{folder}: independently verified {len(new_times)} change timestamps")

    duration_rows = []
    final_end = last_time + SAMPLE_TICK
    for side in SIDES:
        events = side_events[side]
        for index, (setting_start, setting) in enumerate(events):
            setting_end = events[index + 1][0] if index + 1 < len(events) else final_end
            if setting_end <= setting_start:
                continue
            for segment, period, interval_start, interval_end in _daytime_and_sleep_splits(
                setting_start, setting_end, daytime_sleep, sleep_intervals,
                stim_on if folder == VISITS[0][0] else None,
            ):
                duration_seconds = (interval_end - interval_start).total_seconds()
                if duration_seconds <= 0:
                    continue
                amplitude = setting["stim_amplitude_mA"]
                duration_rows.append({
                    "visit": label,
                    "segment": segment,
                    "period": period,
                    "hemisphere": side,
                    "setting_start": setting_start.isoformat(),
                    "setting_end": setting_end.isoformat(),
                    "interval_start": interval_start.isoformat(),
                    "interval_end": interval_end.isoformat(),
                    "stim_status": "on" if pd.notna(amplitude) and float(amplitude) > 0 else "off",
                    "stim_amplitude_mA": amplitude,
                    "pulse_width_us": setting["pulse_width_us"],
                    "frequency_Hz": setting["frequency_Hz"],
                    "cathode": ";".join(setting["cathode"]),
                    "anode": ";".join(setting["anode"]),
                    "duration_seconds": duration_seconds,
                    "duration_minutes": duration_seconds / 60,
                    "duration_hours": duration_seconds / 3600,
                })

    duration_frame = pd.DataFrame(duration_rows)
    duration_path = OUTPUT_DIR / f"{folder}_stim_setting_durations.csv"
    duration_frame.to_csv(duration_path, index=False)
    total_seconds = duration_frame["duration_seconds"].sum()
    on_seconds = duration_frame.loc[duration_frame.stim_status.eq("on"), "duration_seconds"].sum()
    off_seconds = duration_frame.loc[duration_frame.stim_status.eq("off"), "duration_seconds"].sum()
    print(
        f"{label}: {len(changes)} verified transitions; setting intervals {total_seconds / 3600:.2f} h "
        f"(on {on_seconds / 3600:.2f} h, off {off_seconds / 3600:.2f} h)"
    )
    return changes, duration_frame


def _weighted_summary(durations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = ["visit", "segment", "period", "hemisphere"]
    for group_key, group in durations.groupby(group_columns, sort=False):
        visit, segment, period, hemisphere = group_key
        weights = group["duration_seconds"].to_numpy(dtype=float)
        row = {
            "visit": visit,
            "segment": segment,
            "period": period,
            "hemisphere": hemisphere,
            "stim_on_duration_hours": group.loc[group.stim_status.eq("on"), "duration_seconds"].sum() / 3600,
            "stim_off_duration_hours": group.loc[group.stim_status.eq("off"), "duration_seconds"].sum() / 3600,
            "classified_duration_hours": weights.sum() / 3600,
        }
        for output, column in (
            ("mean_stim_amplitude_mA", "stim_amplitude_mA"),
            ("mean_pulse_width_us", "pulse_width_us"),
            ("mean_frequency_Hz", "frequency_Hz"),
        ):
            values = pd.to_numeric(group[column], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(values)
            row[output] = float(np.average(values[valid], weights=weights[valid])) if valid.any() else np.nan
        pair_durations = group.groupby(["cathode", "anode"], dropna=False)["duration_seconds"].sum()
        if len(pair_durations):
            modal_pair = sorted(pair_durations.items(), key=lambda item: (-item[1], str(item[0][0]), str(item[0][1])))[0]
            row["most_common_cathode"], row["most_common_anode"] = modal_pair[0]
            row["most_common_contact_pair_duration_hours"] = modal_pair[1] / 3600
        else:
            row["most_common_cathode"] = ""
            row["most_common_anode"] = ""
            row["most_common_contact_pair_duration_hours"] = 0.0
        rows.append(row)
    summary = pd.DataFrame(rows)
    visit_order = {"day -1/day 0": 0, "week 1": 1, "month 6": 2, "month 9": 3, "year 1": 4}
    summary["_visit_order"] = summary.visit.map(visit_order)
    summary["_segment_order"] = summary.segment.map({"day -1": 0, "day 0": 1, "visit": 0})
    summary["_period_order"] = summary.period.map({"daytime": 0, "nighttime": 1})
    summary["_side_order"] = summary.hemisphere.map({"left": 0, "right": 1})
    return summary.sort_values(["_visit_order", "_segment_order", "_period_order", "_side_order"]).drop(
        columns=["_visit_order", "_segment_order", "_period_order", "_side_order"]
    ).reset_index(drop=True)


def _compact_contact(value):
    import re

    if pd.isna(value) or not str(value).strip():
        return ""
    original = str(value).strip()
    contacts = re.findall(r"(?i)(?:sensight_)?(\d+)([a-z])?", original)
    if not contacts:
        return original
    groups = defaultdict(list)
    for number, letter in contacts:
        groups[number].append(letter.lower() if letter else "")
    labels = []
    for number, letters in groups.items():
        letters = sorted(set(letter for letter in letters if letter))
        if letters == list("abc"):
            labels.append(f"{number}a-c")
        elif letters:
            labels.append(f"{number}{'-'.join(letters)}")
        else:
            labels.append(number)
    return " + ".join(labels)


def _write_tables(summary: pd.DataFrame):
    visit_order = ["day -1", "day 0", "week 1", "month 6", "month 9", "year 1"]
    visit_names = {key: value for key, value in (
        ("day -1", "Day -1"), ("day 0", "Day 0"), ("week 1", "Week 1"),
        ("month 6", "Month 6"), ("month 9", "Month 9"), ("year 1", "Year 1"),
    )}
    long = summary.copy()
    long["visit_row"] = long.apply(
        lambda row: row.segment if row.segment in ("day -1", "day 0") else row.visit, axis=1
    )
    long["Visit"] = long.visit_row.map(visit_names)

    def display(row):
        amplitude = f"{row.mean_stim_amplitude_mA:.1f}".rstrip("0").rstrip(".")
        width = f"{row.mean_pulse_width_us:.1f}".rstrip("0").rstrip(".")
        frequency = f"{row.mean_frequency_Hz:.1f}".rstrip("0").rstrip(".")
        cathode, anode = _compact_contact(row.most_common_cathode), _compact_contact(row.most_common_anode)
        contacts = f"{cathode}–{anode}" if cathode and anode else cathode or anode
        return f"{amplitude} mA/{width} µs/{frequency} Hz/{contacts}"

    long["Setting"] = long.apply(display, axis=1)
    tables = {}
    for period, sheet in (("daytime", "Daytime"), ("nighttime", "Nighttime")):
        part = long.loc[long.period.eq(period)]
        table = part.pivot(index="Visit", columns="hemisphere", values="Setting")
        table = table.rename(columns={"left": "Left", "right": "Right"})
        table = table.reindex([visit_names[v] for v in visit_order]).reset_index()
        table.columns.name = None
        tables[sheet] = table
    workbook = OUTPUT_DIR / "average_stim_parameters_by_visit_day_night.xlsx"
    with pd.ExcelWriter(workbook) as writer:
        for sheet, table in tables.items():
            table.to_excel(writer, sheet_name=sheet, index=False)
    for sheet, table in tables.items():
        table.to_csv(OUTPUT_DIR / f"average_stim_parameters_{sheet.lower()}.csv", index=False)


def reclassify_saved_duration_outputs():
    """Reapply the pickle-first/Oura-overnight sleep rule without rereading LFP rows."""
    with OURA_PATH.open("rb") as file:
        oura = pickle.load(file)
    with SLEEP_ONSET.open("rb") as file:
        onset_data = pickle.load(file)

    refreshed = []
    for folder, label in VISITS:
        input_path = OUTPUT_DIR / f"{folder}_stim_setting_durations.csv"
        saved = pd.read_csv(input_path)
        start_date, end_date = (pd.Timestamp(value) for value in folder.split("_"))
        sleep_intervals = _sleep_intervals(oura, start_date, end_date, onset_data)
        daytime_sleep = _oura_sleep_intervals(oura, start_date, end_date)
        stim_on = None
        if folder == VISITS[0][0]:
            changes_path = OUTPUT_DIR / f"{folder}_stim_parameter_changes.csv"
            changes = pd.read_csv(changes_path)
            left_amp = pd.to_numeric(changes["left_stim_amplitude_mA"], errors="coerce")
            right_amp = pd.to_numeric(changes["right_stim_amplitude_mA"], errors="coerce")
            active = changes.loc[(left_amp > 0) | (right_amp > 0), "timestamp"]
            stim_on = pd.Timestamp(active.min()).tz_convert(LOCAL_TZ)

        new_rows = []
        for side in SIDES:
            states = saved.loc[saved.hemisphere.eq(side)].drop_duplicates("setting_start", keep="first")
            states = states.sort_values("setting_start")
            for _, setting in states.iterrows():
                setting_start = pd.Timestamp(setting.setting_start)
                setting_end = pd.Timestamp(setting.setting_end)
                for segment, period, interval_start, interval_end in _daytime_and_sleep_splits(
                    setting_start, setting_end, daytime_sleep, sleep_intervals, stim_on
                ):
                    row = setting.to_dict()
                    row.update({
                        "visit": label,
                        "segment": segment,
                        "period": period,
                        "hemisphere": side,
                        "interval_start": interval_start.isoformat(),
                        "interval_end": interval_end.isoformat(),
                        "duration_seconds": (interval_end - interval_start).total_seconds(),
                    })
                    row["duration_minutes"] = row["duration_seconds"] / 60
                    row["duration_hours"] = row["duration_seconds"] / 3600
                    new_rows.append(row)
        current = pd.DataFrame(new_rows)
        current.to_csv(input_path, index=False)
        refreshed.append(current)

    durations = pd.concat(refreshed, ignore_index=True)
    durations.to_csv(OUTPUT_DIR / "stim_setting_durations_all_visits.csv", index=False)
    summary = _weighted_summary(durations)
    summary.to_csv(OUTPUT_DIR / "average_stim_parameters_by_oura_day_night.csv", index=False)
    _write_tables(summary)
    print(f"Reclassified {len(durations)} setting-duration intervals from saved state transitions.")
    print(f"Updated duration-weighted summary and Daytime/Nighttime tables from {OUTPUT_DIR}.")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OURA_PATH.open("rb") as file:
        oura = pickle.load(file)
    with SLEEP_ONSET.open("rb") as file:
        onset_data = pickle.load(file)
    old_event_times = {}
    for folder, _ in VISITS:
        old_path = OUTPUT_DIR / f"{folder}_stim_parameter_changes.csv"
        if old_path.exists():
            old_event_times[folder] = set(pd.read_csv(old_path)["timestamp"].astype(str))
    stim_on = _find_stim_on(NBU_ROOT / VISITS[0][0] / "LFP" / "clean" / "timedomain_LFP.parq")
    print(f"First recorded nonzero stim amplitude: {stim_on}")

    duration_frames = []
    for folder, label in VISITS:
        changes, durations = _process_visit(
            folder, label, oura, stim_on if folder == VISITS[0][0] else None, old_event_times, onset_data
        )
        duration_frames.append(durations)
    durations = pd.concat(duration_frames, ignore_index=True)
    duration_path = OUTPUT_DIR / "stim_setting_durations_all_visits.csv"
    durations.to_csv(duration_path, index=False)
    summary = _weighted_summary(durations)
    summary_path = OUTPUT_DIR / "average_stim_parameters_by_oura_day_night.csv"
    summary.to_csv(summary_path, index=False)
    _write_tables(summary)
    print(f"Wrote all setting intervals: {duration_path} ({len(durations)} rows)")
    print(f"Wrote duration-weighted averages: {summary_path} ({len(summary)} rows)")


if __name__ == "__main__":
    main()
