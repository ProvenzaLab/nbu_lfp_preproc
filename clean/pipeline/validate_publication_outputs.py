"""Compare rebuilt spectra, features, figures and Table 4 with preserved references."""
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from PIL import Image

from config import (PROJECT_ROOT, ARCHIVE, REFERENCE, SOURCE_SPECTRA, VISIT_SPECTRA,
                    FEATURES, FIGURES, WORKBOOK, NBU_ROOT)
from workbook_reference import read_sheets
sys.path.insert(0, str(PROJECT_ROOT))
from run_pipeline import FIGURE_NAMES


def canonical_visit(value):
    text = str(value).strip().lower().replace('−', '-')
    return {'day 0': 'day -1', 'day 1': 'day 0', 'month 12': 'year 1'}.get(text, text)


def compare_frames(actual, expected):
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                  rtol=1e-10, atol=1e-10)


def main():
    checks = []
    def check(name, function):
        try:
            detail = function()
            checks.append({'check': name, 'passed': True, 'detail': detail})
            print(f'PASS {name}: {detail}', flush=True)
        except Exception as error:
            checks.append({'check': name, 'passed': False, 'detail': str(error)[:2000]})
            print(f'FAIL {name}: {error}', flush=True)

    def raw_spectra():
        paths = sorted(SOURCE_SPECTRA.glob('*/LFP/clean/*.pkl'))
        if len(paths) != 17:
            raise AssertionError(f'Expected 17 source channels, got {len(paths)}')
        for path in paths:
            old = pd.read_pickle(NBU_ROOT / path.relative_to(SOURCE_SPECTRA))
            new = pd.read_pickle(path)
            compare_frames(new['df_spec'], old['df_spec'])
            np.testing.assert_array_equal(new['freqs'], old['freqs'])
        return f'{len(paths)} complete channel PSD tables match historical source spectra'
    check('recomputed_channel_spectra', raw_spectra)

    def visit_spectra():
        paths = sorted((REFERENCE / 'nbu_concat_single_channel_TRBD001').glob('*.pkl'))
        for path in paths:
            compare_frames(pd.read_pickle(VISIT_SPECTRA / path.name)['df_spec'], pd.read_pickle(path)['df_spec'])
        return f'{len(paths)} grouped spectra tables match'
    check('grouped_visit_spectra', visit_spectra)

    for filename in ('daytime_specparam_10s_features.csv', 'daytime_specparam_features.csv'):
        def feature_check(filename=filename):
            old = pd.read_csv(REFERENCE / 'analysis_results' / filename)
            new = pd.read_csv(FEATURES / filename)
            compare_frames(new, old)
            return f'{len(new)} rows match'
        check(filename, feature_check)

    def workbook_check():
        rows = dict(read_sheets(WORKBOOK))['SupplementaryTable4']
        expected = []
        feature = ''
        for row in rows[1:]:
            if not row[1] or not row[2]:
                continue
            feature = row[0] or feature
            values = [feature, *row[1:11]]
            expected.append(values)
        actual = pd.read_csv(FIGURES / 'supplementary_table_4_neural_features_by_visit.csv')
        if len(actual) != len(expected):
            raise AssertionError(f'{len(actual)} computed rows vs {len(expected)} workbook rows')
        for i, (record, reference) in enumerate(zip(actual.itertuples(index=False, name=None), expected)):
            if record[0].strip().lower() != reference[0].strip().lower():
                raise AssertionError(f'Feature mismatch row {i+2}')
            if canonical_visit(record[1]) != reference[1].strip().lower().replace('month 12', 'year 1'):
                raise AssertionError(f'Visit mismatch row {i+2}: {record[1]} vs {reference[1]}')
            for col, (value, target) in enumerate(zip(record[2:], reference[2:]), 2):
                if col in (3, 7):
                    if value != target:
                        raise AssertionError(f'Row {i+2} mean ± std: {value} vs {target}')
                elif str(target).strip() in ('', '-'):
                    if pd.notna(value):
                        raise AssertionError(f'Expected blank row {i+2}, col {col+1}')
                else:
                    np.testing.assert_allclose(float(value), float(target), rtol=1e-10, atol=1e-10,
                                               err_msg=f'workbook row {i+2}, col {col+1}')
        return 'All 54 rows / 594 cells match SupplementaryTable4 (visit labels normalized)'
    check('workbook_supplementary_table_4', workbook_check)

    sources = {
        'nbu_stimulation_settings': REFERENCE / 'stim-parameters/stim_parameters_by_visit_fixed_1000ohm_stacked_parameters_font5.png',
        'daytime_mean_psd_left': REFERENCE / 'analysis_results/figures/daytime_mean_psd_left.png',
        'daytime_mean_psd_right': REFERENCE / 'analysis_results/figures/daytime_mean_psd_right.png',
        'daytime_specparam_features_by_visit_median5min': REFERENCE / 'analysis_results/figures/daytime_specparam_features_by_visit_median5min.png',
        'all_visits_side_by_side_LEFT_daytime_only_fullspec': REFERENCE / 'plots2/all_visits_side_by_side_LEFT_daytime_only_fullspec.png',
        'all_visits_side_by_side_RIGHT_daytime_only_fullspec': REFERENCE / 'plots2/all_visits_side_by_side_RIGHT_daytime_only_fullspec.png',
        'within_visit_stim_groups_fixed_1000ohm/right_features_by_teed': REFERENCE / 'analysis_results/figures/within_visit_stim_groups_fixed_1000ohm/right_features_by_teed.png',
    }
    for source, stem in FIGURE_NAMES.items():
        def figure_check(source=source, stem=stem):
            a = np.asarray(Image.open(FIGURES / f'{stem}.png').convert('RGB'))
            b = np.asarray(Image.open(sources[source]).convert('RGB'))
            np.testing.assert_array_equal(a, b)
            pdf = FIGURES / f'{stem}.pdf'
            if not pdf.read_bytes().startswith(b'%PDF-'):
                raise AssertionError('Invalid PDF')
            return f'PNG is pixel-identical; PDF exists; image {a.shape[1]} × {a.shape[0]}'
        check(stem, figure_check)

    def dose_stats():
        for name in ('five_minute_data.csv', 'permutation_stats.csv', 'group_summary.csv', 'coverage_exclusions.csv'):
            compare_frames(pd.read_csv(FIGURES / f'stimulation_dose_{name}'),
                           pd.read_csv(REFERENCE / 'analysis_results/figures/within_visit_stim_groups_fixed_1000ohm' / name))
        return 'All four dose-group data/statistics tables match'
    check('within_visit_stimulation_statistics', dose_stats)
    def supplementary_psd():
        compare_frames(pd.read_csv(FIGURES / 'supplementary_psd_bands_and_aperiodic_parameters.csv'),
                       pd.read_csv(REFERENCE / 'analysis_results/figures/supplementary_table_ephys_nbu.csv'))
        return 'PSD bands and aperiodic-parameter supplementary CSV matches'
    check('supplementary_psd_statistics', supplementary_psd)
    def stimulation_tables():
        from config import STIMULATION
        paths = sorted(STIMULATION.glob('*_stim_setting_durations.csv'))
        if len(paths) != 5:
            raise AssertionError(f'Expected five visit duration tables, got {len(paths)}')
        for path in paths:
            compare_frames(pd.read_csv(path), pd.read_csv(REFERENCE / 'stim-parameters' / path.name))
        return 'All five stimulation-setting duration tables match'
    check('stimulation_duration_tables', stimulation_tables)
    def archive_check():
        entries = json.loads((ARCHIVE / 'archive_manifest.json').read_text())
        missing = [row['archived'] for row in entries if not (PROJECT_ROOT / row['archived']).exists()]
        if missing:
            raise AssertionError(missing)
        return f'{len(entries)} archived entries preserved'
    check('archive', archive_check)
    def data_exports():
        names = ['daytime_psd_left.csv', 'daytime_psd_right.csv',
                 'daytime_neural_features_5min.csv', 'daytime_neural_features_10s.csv',
                 'visit_time_frequency_left.csv', 'visit_time_frequency_right.csv',
                 'nbu_stimulation_settings.csv', 'figure_manifest.csv']
        for name in names:
            if not (FIGURES / name).is_file() or (FIGURES / name).stat().st_size == 0:
                raise AssertionError(f'Missing export: {name}')
        references = list(FIGURES.glob('workbook_reference_*.csv'))
        if len(references) != 7:
            raise AssertionError(f'Expected seven workbook exports, got {len(references)}')
        return 'All plotted-data CSVs, figure manifest, and seven workbook reference exports exist'
    check('publication_csv_exports', data_exports)
    report = {
        'passed': all(row['passed'] for row in checks), 'checks': checks,
        'workbook_scope': 'Table 4 recomputed. Tables 2, 3, 5, 6, 7, 8 exported verbatim as references; their upstream clinical/speech/spindle analyses are outside this LFP pipeline.',
        'stimulation_display_assumption': 'For the stimulation-settings figure only, first recorded ON settings at June 4 22:56 are extended backward to first logged therapy ON at 12:19:06 CDT, per user instruction. Intermediate ON/OFF toggles are not displayed. Dose statistics retain measured setting coverage.',
        'units': 'Legacy band-power feature labels [dB] are retained for figure/workbook reproduction; computation is a sum of linear aperiodic-subtracted power. PSD curves use log10 power.',
        'dose_annotations': 'Uncorrected permutation p-values, matching the supplied dose figure. Both p-values and BH q-values are retained in the dose statistics CSV.',
        'baseline': 'Day -1 (labeled day 0 by the legacy plotting code); comparisons and original labels retained for numerical/visual reproduction.',
    }
    (FIGURES / 'reproduction_validation.json').write_text(json.dumps(report, indent=2)+'\n')
    pd.DataFrame(checks).to_csv(FIGURES / 'reproduction_validation.csv', index=False)
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
