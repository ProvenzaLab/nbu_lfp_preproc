"""Rebuild the seven NBU publication figures and supplementary CSVs."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
sys.dont_write_bytecode = True
import time

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / 'clean/pipeline'
sys.path.insert(0, str(SCRIPTS))
from config import FIGURES, FEATURES, PUBLICATION, STIMULATION, WORK, WORKBOOK, NBU_ROOT
from workbook_reference import export_references

FIGURE_NAMES = {
    'nbu_stimulation_settings': 'nbu_stimulation_settings',
    'daytime_mean_psd_left': 'daytime_psd_left',
    'daytime_mean_psd_right': 'daytime_psd_right',
    'daytime_specparam_features_by_visit_median5min': 'daytime_neural_features_by_visit_5min',
    'all_visits_side_by_side_LEFT_daytime_only_fullspec': 'visit_time_frequency_left',
    'all_visits_side_by_side_RIGHT_daytime_only_fullspec': 'visit_time_frequency_right',
    'within_visit_stim_groups_fixed_1000ohm/right_features_by_teed': 'right_neural_features_by_stimulation_dose',
}


def publish():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for source, name in FIGURE_NAMES.items():
        for extension in ('pdf', 'png'):
            shutil.copy2(PUBLICATION / f'{source}.{extension}', FIGURES / f'{name}.{extension}')
    csvs = {
        'nbu_stimulation_settings.csv': 'nbu_stimulation_settings.csv',
        'boxplot_summary_stats_median5min.csv': 'daytime_neural_features_summary_5min.csv',
        'boxplot_permutation_tests_median5min.csv': 'daytime_neural_features_permutation_tests_5min.csv',
        'visit_vs_first_visit_stats_median5min.csv': 'daytime_neural_features_vs_baseline_5min.csv',
        'daytime_specparam_features_by_visit_median5min_table.csv': 'supplementary_table_4_neural_features_by_visit.csv',
        'supplementary_table_ephys_nbu.csv': 'supplementary_psd_bands_and_aperiodic_parameters.csv',
    }
    for filename in ('daytime_psd_left.csv', 'daytime_psd_right.csv',
                     'daytime_neural_features_5min.csv',
                     'visit_time_frequency_left.csv', 'visit_time_frequency_right.csv'):
        csvs[filename] = filename
    dose = 'within_visit_stim_groups_fixed_1000ohm/' 
    csvs.update({dose + filename: 'stimulation_dose_' + filename for filename in
                ('five_minute_data.csv', 'permutation_stats.csv', 'group_summary.csv', 'coverage_exclusions.csv')})
    for source, name in csvs.items():
        shutil.copy2(PUBLICATION / source, FIGURES / name)
    shutil.copy2(STIMULATION / 'stim_setting_durations_all_visits.csv', FIGURES / 'stimulation_setting_durations.csv')
    shutil.copy2(STIMULATION / 'average_stim_parameters_by_oura_day_night.csv', FIGURES / 'stimulation_day_night_summary.csv')
    shutil.copy2(FEATURES / 'daytime_specparam_10s_features.csv', FIGURES / 'daytime_neural_features_10s.csv')
    shutil.copy2(PUBLICATION / dose / 'methods.txt', FIGURES / 'stimulation_dose_methods.txt')
    export_references(WORKBOOK, FIGURES)
    import csv
    with (FIGURES / 'figure_manifest.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['original_output_stem', 'publication_output_stem', 'formats'])
        for source, name in FIGURE_NAMES.items():
            writer.writerow([source, name, 'pdf;png'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--force-spectra', action='store_true')
    parser.add_argument('--from-stage', choices=['spectra', 'group', 'fit', 'stimulation', 'plots', 'tables', 'validate'], default='spectra',
                        help='Resume at a stage; requires outputs from earlier stages in pre/pipeline_work.')
    args = parser.parse_args()
    env = os.environ.copy()
    env.update(MPLBACKEND='Agg', MPLCONFIGDIR=str(WORK / 'matplotlib'),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    stages = [
        ('spectra', [('compute_lfp_spectra.py', ['--force'] if args.force_spectra else [])]),
        ('group', [('group_visit_spectra.py', [])]),
        ('fit', [('fit_daytime_spectral_features.py', ['--n-jobs', str(args.jobs)])]),
        ('stimulation', [('extract_stimulation_settings.py', [])]),
        ('plots', [('plot_daytime_psd_and_features.py', ['--run-psd', '--median-5min']),
                   ('plot_visit_time_frequency.py', []),
                   ('plot_stimulation_settings.py', ['--fixed-impedance-ohm', '1000', '--stacked-parameters']),
                   ('analyze_within_visit_stimulation.py', ['--fixed-impedance-ohm', '1000', '--uncorrected-p-values'])]),
        ('tables', [('export_visit_feature_statistics.py', []), ('export_psd_band_statistics.py', [])]),
    ]
    WORK.mkdir(parents=True, exist_ok=True)
    PUBLICATION.mkdir(parents=True, exist_ok=True)
    log_dir = WORK / 'logs'
    log_dir.mkdir(exist_ok=True)
    previous_path = FIGURES / 'pipeline_run.json'
    if previous_path.exists() and args.from_stage != 'spectra':
        manifest = json.loads(previous_path.read_text())
        manifest.setdefault('resumed_stages', []).append(args.from_stage)
    else:
        manifest = {'start_stage': args.from_stage, 'commands': [], 'jobs': args.jobs}
    from importlib.metadata import version
    manifest['package_versions'] = {name: version(name) for name in
        ('numpy', 'pandas', 'scipy', 'specparam', 'statsmodels', 'matplotlib')}
    manifest['source_root'] = str(ROOT)
    manifest['source_data_root'] = str(NBU_ROOT)
    active = False
    for stage, commands in stages:
        active = active or stage == args.from_stage
        if not active:
            continue
        for script, options in commands:
            command = [sys.executable, '-u', str(SCRIPTS / script), *options]
            print(f'Running {stage}: {script}', flush=True)
            start = time.monotonic()
            with (log_dir / f'{script}.log').open('w') as log:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            manifest['commands'].append({'script': script, 'seconds': round(time.monotonic()-start, 2), 'returncode': result.returncode})
            if result.returncode:
                print((log_dir / f'{script}.log').read_text()[-6000:])
                raise SystemExit(result.returncode)
    publish()
    (FIGURES / 'pipeline_run.json').write_text(json.dumps(manifest, indent=2)+'\n')
    result = subprocess.run([sys.executable, str(SCRIPTS / 'validate_publication_outputs.py')], cwd=ROOT, env=env)
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
