"""Visit statistics for the daytime feature and PSD figures, excluding high gamma.

PSD measures are frequency-bin means of log10 power within each band, followed
by temporal 5-minute medians. Feature measures retain the plotted linear,
aperiodic-subtracted band-power sums. Comparisons are against day 0.
"""
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln
from statsmodels.stats.multitest import multipletests

from plot_daytime_psd_and_features import _median_5min_features, VISIT_STYLES_BY_DATE

from config import FEATURES as ROOT, VISIT_SPECTRA, PUBLICATION
BANDS = {
    'delta': (1., 4.), 'theta': (4., 8.), 'alpha': (8., 12.),
    'low_beta': (13., 20.), 'high_beta': (20., 30.), 'low_gamma': (30., 60.),
}


def psd_features(raw, fits):
    """Recover exactly the successful 10-second windows used by the figures."""
    frames = []
    print('Recovering successful PSD windows', flush=True)
    for fit in fits:
        side, visit, date = fit['hemisphere'], fit['visit'], fit['date']
        features = raw.loc[(raw.hemisphere == side) & (raw.visit == visit) & (raw.date == date)].copy()
        paths = sorted(VISIT_SPECTRA.glob(
            f'spectra_highres_*_{side.upper()}_visit{visit}_{date[:10]}_*.pkl'))
        spectra = []
        for path in paths:
            spectrum = pd.read_pickle(path)['df_spec'].copy()
            spectrum.index = pd.to_datetime(spectrum.index, utc=True).tz_convert('America/Chicago')
            spectra.append(spectrum.sort_index().apply(pd.to_numeric, errors='coerce').resample('10s').mean())
        if not spectra:
            raise FileNotFoundError(f'No spectra for {side} {date}')
        spectrum = pd.concat(spectra).sort_index()
        spectrum = spectrum.loc[~spectrum.index.duplicated(keep='first')]
        selected = spectrum.reindex(pd.to_datetime(features.datetime, utc=True))
        freqs = np.asarray(spectrum.columns, dtype=float)
        fit_mask = (freqs >= 1) & (freqs <= 100)
        freqs = freqs[fit_mask]
        log_power = np.log10(selected.to_numpy(dtype=float)[:, fit_mask])
        if not np.isfinite(log_power).all():
            raise ValueError(f'Missing or invalid successful windows: {side} {date}')
        offset = features.aperiodic_offset.to_numpy()[:, None]
        exponent = features.aperiodic_exponent.to_numpy()[:, None]
        removed = log_power - (offset - exponent * np.log10(freqs))
        # Verify recovered spectra against both curves actually plotted.
        np.testing.assert_allclose(log_power.mean(axis=0), fit['raw_log_power'], atol=1e-10)
        np.testing.assert_allclose(removed.mean(axis=0), fit['aperiodic_removed_log_power'], atol=1e-10)
        for band, (low, high) in BANDS.items():
            mask = (freqs >= low) & (freqs <= high)
            features[f'raw_log_power_{band}'] = log_power[:, mask].mean(axis=1)
            features[f'aperiodic_removed_log_power_{band}'] = removed[:, mask].mean(axis=1)
        frames.append(features)
    return _median_5min_features(pd.concat(frames, ignore_index=True))


def summarize(frame, hemisphere, figure, measures):
    rows = []
    print(f'Computing {hemisphere}: {figure}', flush=True)
    for measure, band, low, high, units in measures:
        reference = None
        for (visit, date), group in frame.groupby(['visit', 'date'], sort=True):
            values = group[measure].dropna().to_numpy(dtype=float)
            if reference is None:
                reference = values
                baseline = True
            else:
                baseline = False
            n, nr = len(values), len(reference)
            p = g = np.nan
            if not baseline and min(n, nr) >= 2:
                p = stats.permutation_test(
                    (reference, values), lambda x, y, axis: x.mean(axis=axis) - y.mean(axis=axis),
                    vectorized=True, n_resamples=10000, batch=128,
                    alternative='two-sided', random_state=42).pvalue
                df = n + nr - 2
                pooled = np.sqrt(((n-1)*values.var(ddof=1) + (nr-1)*reference.var(ddof=1))/df)
                correction = np.exp(gammaln(df/2) - .5*np.log(df/2) - gammaln((df-1)/2))
                if pooled > 0:
                    g = correction * (values.mean() - reference.mean()) / pooled
            rows.append(dict(
                figure=figure, hemisphere=hemisphere, measure=measure, frequency_band=band,
                band_low_hz=low, band_high_hz=high, units=units, visit=visit, date=date,
                visit_label=VISIT_STYLES_BY_DATE[date[:10]][0], n=n,
                mean=values.mean(), std=values.std(ddof=1), reference_group='day 0',
                reference_n=nr, p_value=p, hedges_g=g,
                aggregation='median within 5-minute windows', std_ddof=1,
                comparison='visit versus day 0',
                test='two-sided independent permutation of mean difference; 10000 resamples; seed 42',
                hedges_g_direction='visit minus day 0',
                note='reference (first visit)' if baseline else '',
            ))
    return rows


def data_durations(table, raw):
    """Actual included 10-second windows; pooled channels use unique timestamps."""
    durations = []
    for row in table.itertuples():
        selected = raw.loc[(raw.visit == row.visit) & (raw.date == row.date)]
        if row.hemisphere != 'all':
            selected = selected.loc[selected.hemisphere == row.hemisphere]
        if row.measure in selected.columns:
            selected = selected.loc[selected[row.measure].notna()]
        seconds = selected.datetime.nunique() * 10
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        durations.append(f'{hours:02d}:{minutes:02d}:{seconds:02d}')
    return durations



def separate_hemisphere_columns(table):
    """One row per band/visit, with each hemisphere's statistics side by side."""
    keys = ['frequency_band', 'visit']
    measures = ['mean_pm_std', 'n', 'p_value', 'q_value_bh', 'hedges_g']
    order = pd.MultiIndex.from_frame(table[keys].drop_duplicates())
    wide = table.set_index(keys + ['hemisphere'])[measures].unstack('hemisphere')
    columns = [(measure, side) for side in ('Left', 'Right') for measure in measures]
    wide = wide.reindex(index=order, columns=pd.MultiIndex.from_tuples(columns))
    wide.columns = [f'{side}_{measure}' for measure, side in columns]
    return wide.reset_index()


def main():
    raw = pd.read_csv(ROOT / 'daytime_specparam_10s_features.csv')
    with (ROOT / 'daytime_specparam_fits.pkl').open('rb') as file:
        fits = pickle.load(file)
    features = _median_5min_features(raw)
    psd = psd_features(raw, fits)
    measures = [('aperiodic_offset', 'not applicable', np.nan, np.nan, 'log10 power'),
                ('aperiodic_exponent', 'not applicable', np.nan, np.nan, 'unitless')]
    rows = []
    for side in ('left', 'right'):
        data = features.loc[features.hemisphere == side]
        rows.extend(summarize(data, side, 'daytime_specparam_features_by_visit_median5min.pdf', measures))
    psd_measures = [(f'aperiodic_removed_log_power_{b}', b, lo, hi, 'mean log10 power across frequency bins')
                    for b, (lo, hi) in BANDS.items()]
    for side in ('left', 'right'):
        rows.extend(summarize(psd.loc[psd.hemisphere == side], side,
                              f'daytime_mean_psd_{side}.pdf', psd_measures))
    table = pd.DataFrame(rows)
    aperiodic_parameters = ['aperiodic_offset', 'aperiodic_exponent']
    table = table.loc[
        table.measure.str.startswith('aperiodic_removed_log_power_')
        | (table.measure.isin(aperiodic_parameters) & table.hemisphere.isin(['left', 'right']))
    ].copy()
    parameter_rows = table.measure.isin(aperiodic_parameters)
    table.loc[parameter_rows, 'frequency_band'] = table.loc[parameter_rows, 'measure']
    table['data_duration_hh_mm_ss'] = data_durations(table, raw)
    table['q_value_bh'] = np.nan
    # Left+right features form one family; pooled features their own; each PSD figure its own.
    table['correction_family'] = np.where(table.hemisphere == 'all', 'pooled_features',
                                         np.where(table.figure.str.contains('specparam'), 'left_right_features', table.figure))
    for _, group in table.groupby('correction_family'):
        idx = group.index[group.p_value.notna()]
        table.loc[idx, 'q_value_bh'] = multipletests(table.loc[idx, 'p_value'], method='fdr_bh')[1]
    output = PUBLICATION / 'supplementary_table_ephys_nbu.csv'
    table['mean_pm_std'] = [f'{m:.3f} ± {s:.3f}' for m, s in zip(table['mean'], table['std'])]
    table = table.rename(columns={'visit_label': 'visit_name'})
    table = table[['hemisphere', 'frequency_band', 'visit_name', 'mean_pm_std', 'n',
                   'p_value', 'q_value_bh', 'hedges_g']]
    table = table.rename(columns={'visit_name': 'visit'})
    table['visit'] = table['visit'].map({'day 0': 'Day -1', 'day 1': 'Day 0', 'week 1': 'Week 1', 'month 6': 'Month 6', 'month 9': 'Month 9', 'month 12': 'Year 1'})
    for column, precision in [('p_value', 5), ('q_value_bh', 5), ('hedges_g', 3)]:
        table[column] = table[column].map(
            lambda value: '' if pd.isna(value) else f'{value:.{precision}f}')
    table['frequency_band'] = table['frequency_band'].str.replace('_', ' ', regex=False).str.capitalize()
    table['hemisphere'] = table['hemisphere'].str.capitalize()
    table = separate_hemisphere_columns(table)
    table.to_csv(output, index=False)
    print(f'Saved {len(table)} rows to {output}')


if __name__ == '__main__':
    main()
