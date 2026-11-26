"""Export figure feature statistics with left/right columns; contrasts are visit minus day 0."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from plot_daytime_psd_and_features import PEAK_BANDS, _median_5min_features

from config import FEATURES as ROOT, PUBLICATION


def main():
    features = _median_5min_features(pd.read_csv(ROOT / 'daytime_specparam_10s_features.csv'))
    summary = pd.read_csv(PUBLICATION / 'boxplot_summary_stats_median5min.csv')
    comparisons = pd.read_csv(PUBLICATION / 'visit_vs_first_visit_stats_median5min.csv')
    keys = ['figure', 'hemisphere', 'feature', 'visit', 'date']
    table = summary.merge(comparisons[keys + ['p_value', 'q_value_bh']], on=keys, validate='one_to_one')
    table = table.loc[table.hemisphere.isin(['left', 'right'])]
    rows = []
    measures = [f'{band}_band_power_sum' for band in PEAK_BANDS] + ['aperiodic_offset', 'aperiodic_exponent']
    for feature in measures:
        selected = table.loc[table.feature == feature].sort_values('visit_order')
        for (_, _), group in selected.groupby(['visit', 'date'], sort=False):
            left, right = (group.loc[group.hemisphere == side].iloc[0] for side in ['left', 'right'])
            if left.n != right.n:
                raise ValueError('Left/right N differ; a shared N column would be ambiguous')
            label = feature.replace('_band_power_sum', '').replace('_', ' ').title()
            row = {'Neural Features': label, 'NBU Visit': left.visit_label, 'N': int(left.n)}
            for side, record in [('Left', left), ('Right', right)]:
                data = features.loc[features.hemisphere == side.lower()]
                baseline = selected.loc[selected.hemisphere == side.lower()].iloc[0]
                ref = data.loc[(data.visit == baseline.visit) & (data.date == baseline.date), feature].dropna().to_numpy()
                current = data.loc[(data.visit == record.visit) & (data.date == record.date), feature].dropna().to_numpy()
                np.testing.assert_allclose([len(current), current.mean(), current.std(ddof=0)], [record.n, record['mean'], record['std']])
                g = np.nan
                if record.visit_order != baseline.visit_order and min(len(ref), len(current)) >= 2:
                    df = len(ref) + len(current) - 2
                    pooled = np.sqrt(((len(ref)-1)*ref.var(ddof=1) + (len(current)-1)*current.var(ddof=1))/df)
                    correction = np.exp(gammaln(df/2) - .5*np.log(df/2) - gammaln((df-1)/2))
                    if pooled > 0:
                        g = correction * (current.mean()-ref.mean())/pooled
                row.update({
                    f'{side} power [dB] Mean ± Std': f'{record["mean"]:.3f} ± {record["std"]:.3f}',
                    f'{side} permutation test p-value': record.p_value,
                    f'{side} permutation test q-value Benjamini-Hochberg FDR corrected': record.q_value_bh,
                    f"{side} Hedges' g": g,
                })
            rows.append(row)
    output = PUBLICATION / 'daytime_specparam_features_by_visit_median5min_table.csv'
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f'Saved {len(rows)} rows: {output}')


if __name__ == '__main__':
    main()
