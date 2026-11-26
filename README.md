# NBU LFP publication pipeline

Rebuild the seven selected TRBD001 figures, the CSV data behind them, and the visit-level supplementary statistics:

```bash
.venv/bin/python run_pipeline.py --jobs 2
```

All publication outputs go to **`clean/analysis_results/figures/`**. Every figure has both a PDF and a PNG. The original scripts, data, outputs, workbook, and other participant folders are preserved in **`pre/`**. `pre/archive_manifest.json` records their original and archived locations. Git metadata, the Python environment, and project configuration remain at the repository root.

## Pipeline stages

| Script in `clean/pipeline/` | Purpose |
| --- | --- |
| `compute_lfp_spectra.py` | Compute 10-second Welch spectra from cleaned LFP Parquet data |
| `group_visit_spectra.py` | Select channels by the original preference order and group recordings by visit and hemisphere |
| `fit_daytime_spectral_features.py` | Exclude sleep, fit individual 10-second spectra with Specparam, and extract features |
| `extract_stimulation_settings.py` | Recover stimulation transitions and duration-weighted summaries from raw LFP metadata; apply the two audited week-1 corrections from device JSON |
| `plot_daytime_psd_and_features.py` | Plot left/right PSDs and visit feature distributions; compute permutation tests and BH correction |
| `plot_visit_time_frequency.py` | Plot all visits side by side for each hemisphere |
| `plot_stimulation_settings.py` | Plot stimulation amplitude, pulse width, fixed-impedance TEED, and contacts |
| `analyze_within_visit_stimulation.py` | Group right-hemisphere five-minute feature medians by within-visit TEED and compare dose groups |
| `export_visit_feature_statistics.py` | Recompute Supplementary Table 4 from the same five-minute medians and tests used in the figure |
| `export_psd_band_statistics.py` | Export PSD band and aperiodic-parameter statistics |
| `validate_publication_outputs.py` | Check source spectra, grouped spectra, feature tables, image pixels, dose statistics, archive entries, and workbook Table 4 |

`config.py` centralizes paths. `workbook_reference.py` reads workbook cell values and exports the seven sheets; it does not execute workbook instructions or formulas.

## Inputs and rerunning

The default source data are the five cleaned TRBD001 LFP Parquet recordings under `/mnt/projectworlds/TRBD-53761/TRBD001/NBU` and audited device reports under `/mnt/datalake/TRBD-53761/TRBD001/LFP/R`. Override these roots with `NBU_DATA_ROOT` and `NBU_JSON_ROOT`. The channel mapping, Oura data, sleep-onset data, MADRS CSV, and workbook are retained under their original relative locations inside `pre/`.

Intermediate spectra, features, stimulation tables, temporary plotting outputs, and logs are written to `pre/pipeline_work/`. The default run reuses locally computed channel spectra; use `--force-spectra` to recompute all channels:

```bash
.venv/bin/python run_pipeline.py --force-spectra --jobs 2
```

Resume after a completed earlier stage with `--from-stage group`, `fit`, `stimulation`, `plots`, `tables`, or `validate`. Stage logs are in `pre/pipeline_work/logs/`. A failed command stops the run. `pipeline_run.json` and `reproduction_validation.json` in the output folder record execution and validation details. The validation stage republishes generated files and checks them against the preserved originals; it does not replace computations with reference copies.

The environment versions used for reproduction are pinned in `pyproject.toml` and `uv.lock`. To create a fresh environment, run `uv sync --locked`, then the command above. The study data and mounted datasets are required; they are not downloaded by the pipeline. Raw-channel validation also reads the historical channel spectra stored beside the source Parquet files.

## Figure and CSV names

| Requested figure | New output stem |
| --- | --- |
| Stimulation parameters, 1000 Ω, 5-point font | `nbu_stimulation_settings` |
| Left daytime mean PSD | `daytime_psd_left` |
| Right daytime mean PSD | `daytime_psd_right` |
| Median-five-minute neural features by visit | `daytime_neural_features_by_visit_5min` |
| Left all-visit time-frequency display | `visit_time_frequency_left` |
| Right all-visit time-frequency display | `visit_time_frequency_right` |
| Right within-visit features by TEED | `right_neural_features_by_stimulation_dose` |

Matching CSV exports include the stimulation settings actually displayed, PSD curves, wide time-frequency spectra (frequency columns in Hz; linear PSD values), ten-second features, five-minute medians, summary statistics, baseline comparisons, dose groups, and permutation tests. The time-frequency CSVs retain the plotted 0.1–44.9 Hz bins at 10-second timestamps; their numeric values are written to 12 significant digits. Time-frequency displays retain the existing behavior when no active-sensing feature is present in the source payload.

## Reproduction and interpretation

The spectral calculation explicitly uses **nonoverlapping 10-second windows** at 250 Hz, Hann taper, constant detrending, Welch density scaling, and 0.1 Hz resolution. The old script defaulted to a 0.2-second step, but the source spectra used by the requested figures used a 10-second step. The pipeline reproduces those source spectra, including sample-position window boundaries, NaNs, and gaps. Channel preference is ONE_THREE, ZERO_TWO, then ZERO_THREE. Visit segmentation, sleep exclusions, five-minute aggregation, random seeds, and correction families are retained from the original analysis.

For the stimulation-settings figure, the first recorded ON settings at June 4, 2025, 22:56 are extended back to the first logged therapy ON event at **12:19:06 CDT**, as requested. This is a display assumption: intermediate ON/OFF events and unrecorded dose changes are not reconstructed. Amplitude and TEED are zero before onset; pulse width and contacts are missing. Dose-group statistics use recorded setting coverage, without this visual extension. TEED assumes a fixed 1000 Ω impedance. To match the supplied dose figure, its brackets show uncorrected permutation p-values; both p-values and BH q-values are exported in the CSV.

The workbook's **Supplementary Table 4** is recomputed as `supplementary_table_4_neural_features_by_visit.csv`. Its 54 rows include all nine features, with left/right means, standard deviations, counts, p-values, BH q-values, and Hedges' g. The historical code labels the baseline `day 0` and the next condition `day 1`; workbook comparison normalizes these to Day −1 and Day 0, and Month 12 to Year 1. Figure labels are retained to reproduce the supplied figures.

Workbook Tables 2, 3, 5, 6, 7, and 8 concern clinical correlations, responder analyses, speech, sleep staging, and spindle analyses. They are **reference exports**, named `workbook_reference_*`, not newly computed LFP results. Their upstream analyses are outside this pipeline.

The historical band-power feature figures/workbook label values as dB, although the implemented metric is a sum of linear aperiodic-subtracted power. That labeling is retained for reproduction and recorded in the validation report. PSD curves themselves use log10 power. Statistical tests treat five-minute bins as independent and do not model serial dependence; dose comparisons remain exploratory.
