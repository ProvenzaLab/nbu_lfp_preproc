"""Right daytime neural features by within-visit TEED; five-minute medians."""
from pathlib import Path
from itertools import combinations
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import permutation_test
from statsmodels.stats.multitest import multipletests
from plot_daytime_psd_and_features import _median_5min_features

from config import FEATURES as FEATURE_DIR, STIMULATION, PUBLICATION
OUT = PUBLICATION / 'within_visit_stim_groups'
FEATURES = ['low_beta_band_power_sum', 'aperiodic_offset']
VISITS = {1: 'day -1/day 0', 2: 'week 1', 3: 'month 6', 4: 'month 9', 5: 'year 1'}
SEED = 20261124


def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument('--fixed-impedance-ohm', type=float)
    parser.add_argument('--impedance-csv', type=Path, help='Required only when fixed impedance is omitted.')
    parser.add_argument('--uncorrected-p-values', action='store_true',
                        help='Annotate raw permutation p-values instead of BH q-values')
    args = parser.parse_args()
    if args.fixed_impedance_ohm is not None:
        if args.fixed_impedance_ohm <= 0:
            parser.error('Impedance must be positive')
        OUT = OUT.with_name(f'{OUT.name}_fixed_{args.fixed_impedance_ohm:g}ohm')
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(FEATURE_DIR / 'daytime_specparam_10s_features.csv')
    f = f[f.hemisphere.eq('right')].copy()
    f['timestamp'] = pd.to_datetime(f.datetime, utc=True)
    f['window'] = f.timestamp.dt.floor('5min')
    s = pd.read_csv(STIMULATION / 'stim_setting_durations_all_visits.csv')
    s = s[s.hemisphere.eq('right')].drop_duplicates(['visit', 'setting_start']).copy()
    s['start'] = pd.to_datetime(s.setting_start, utc=True, format='mixed')
    s['end'] = pd.to_datetime(s.setting_end, utc=True, format='mixed')
    if args.fixed_impedance_ohm is not None:
        imp = pd.DataFrame({'Hemisphere': ['Right'], 'SessionDate': ['1900-01-01T00:00:00Z'],
                            'ResultValue': [args.fixed_impedance_ohm]})
    else:
        if args.impedance_csv is None:
            parser.error('Provide --fixed-impedance-ohm 1000 or --impedance-csv.')
        imp = pd.read_csv(args.impedance_csv).drop_duplicates()
    imp = imp[imp.Hemisphere.str.lower().eq('right')].copy()
    imp['imp_time'] = pd.to_datetime(imp.SessionDate, utc=True)
    imp = imp.groupby('imp_time', as_index=False).ResultValue.mean().sort_values('imp_time')
    parts, exclusions = [], []
    for visit, g in f.groupby('visit'):
        settings = s[s.visit.eq(VISITS[visit])].sort_values('start').drop(columns=['visit','hemisphere'])
        g = pd.merge_asof(g.sort_values('timestamp'), settings, left_on='timestamp', right_on='start', direction='backward')
        valid = g.start.notna() & (g.timestamp + pd.Timedelta(seconds=10) <= g.end)
        # Retain exactly the earlier plot's five-minute medians, excluding whole
        # bins with missing coverage or a programming transition (not partial-bin medians).
        safe = valid & (g.window >= g.start) & (g.window + pd.Timedelta(minutes=5) <= g.end)
        keep = safe.groupby([g.date,g.window]).transform('all')
        exclusions.append(dict(visit=VISITS[visit], input_10s=len(g), excluded_10s=int((~keep).sum())))
        g = g[keep].copy()
        g = pd.merge_asof(g.sort_values('timestamp'), imp, left_on='timestamp', right_on='imp_time', direction='backward')
        if g.ResultValue.isna().any():
            raise ValueError('Missing impedance')
        g['teed_uW'] = (g.stim_amplitude_mA**2 * g.ResultValue * g.pulse_width_us * g.frequency_Hz / 1e6).round(6)
        parts.append(g)
    raw = pd.concat(parts, ignore_index=True)
    # Reuse the exact aggregation function used for the original feature plot.
    med = _median_5min_features(raw[['datetime','date','hemisphere','visit','responder'] + FEATURES])
    med['window'] = med.datetime
    keys = ['visit','date','window']
    metadata = raw.groupby(keys).agg(teed_uW=('teed_uW','first'), n_doses=('teed_uW','nunique'), n_10s=('timestamp','size'))
    med = med.merge(metadata.reset_index(), on=keys, validate='one_to_one')
    med = med[med.n_doses.eq(1)].copy()
    med.to_csv(OUT/'five_minute_data.csv', index=False)
    pd.DataFrame(exclusions).to_csv(OUT/'coverage_exclusions.csv',index=False)
    rng = np.random.default_rng(SEED)
    tests = []
    def statistic(a,b,axis=0):
        return np.mean(b,axis=axis)-np.mean(a,axis=axis)
    for visit, g in med.groupby('visit'):
        for feature in FEATURES:
            for a,b in combinations(sorted(g.teed_uW.unique()),2):
                x=g.loc[g.teed_uW.eq(a),feature].dropna().to_numpy()
                y=g.loc[g.teed_uW.eq(b),feature].dropna().to_numpy()
                p=np.nan
                if min(len(x),len(y))>=2:
                    p=permutation_test((x,y),statistic,permutation_type='independent',
                                       alternative='two-sided',n_resamples=9999,batch=128,rng=rng).pvalue
                tests.append(dict(visit=VISITS[visit], feature=feature,teed_a_uW=a,teed_b_uW=b,
                                  n_a=len(x),n_b=len(y),mean_difference_b_minus_a=np.mean(y)-np.mean(x),
                                  median_a=np.median(x),median_b=np.median(y),p_value=p))
    stats=pd.DataFrame(tests)
    stats['q_bh']=np.nan
    valid=stats.p_value.notna()
    stats.loc[valid,'q_bh']=multipletests(stats.loc[valid,'p_value'],method='fdr_bh')[1]
    stats.to_csv(OUT/'permutation_stats.csv',index=False)
    summary=med.groupby(['visit','teed_uW'])[FEATURES].agg(['count','median','mean'])
    summary.to_csv(OUT/'group_summary.csv')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':5,'axes.titlesize':5,'axes.labelsize':5,'xtick.labelsize':5,'ytick.labelsize':5,'axes.linewidth':.5,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,5,figsize=(8.5,5.2))
    teed_norm = matplotlib.colors.Normalize(vmin=med.teed_uW.min(), vmax=med.teed_uW.max())
    teed_cmap = plt.get_cmap('viridis')
    max_groups = int(med.groupby('visit').teed_uW.nunique().max())
    for col,(visit,label) in enumerate(VISITS.items()):
        g=med[med.visit.eq(visit)]
        doses=sorted(g.teed_uW.unique())
        colors=teed_cmap(teed_norm(np.asarray(doses)))
        for row,feature in enumerate(FEATURES):
            ax=axes[row,col]
            arrays=[g.loc[g.teed_uW.eq(d),feature].dropna().to_numpy() for d in doses]
            boxes=ax.boxplot(arrays,positions=np.arange(len(doses)),widths=.5,patch_artist=True,
                             showfliers=False,boxprops={'linewidth':.45},whiskerprops={'linewidth':.45},
                             capprops={'linewidth':.45},medianprops={'color':'gray','linewidth':.5},
                             showmeans=True,meanprops={'marker':'^','markerfacecolor':'green',
                                                       'markeredgecolor':'none','markeredgewidth':0,
                                                       'markersize':3})
            for box,color in zip(boxes['boxes'],colors): box.set_facecolor(color);box.set_alpha(1)
            # Equal x spans and equal panel widths give equal physical box widths,
            # including visits with only one dose. Center each set of groups.
            padding = (max_groups - len(doses)) / 2
            ax.set_xlim(-.5-padding, len(doses)-.5+padding)
            tick_labels = []
            for dose, values in zip(doses, arrays):
                settings = raw.loc[raw.visit.eq(visit) & raw.teed_uW.eq(dose),
                                   ['stim_amplitude_mA', 'pulse_width_us', 'cathode', 'anode', 'frequency_Hz']].drop_duplicates()
                lines = [f'{dose:,.1f} µW', f'n={len(values)}']
                for setting in settings.itertuples(index=False):
                    def contacts(value):
                        import re
                        value = re.sub(r'(?i)sensight_', '', str(value))
                        value = re.sub(r'(\d)a;\1b;\1c', r'\1a–c', value)
                        return value.replace(';', '+')
                    lines.extend([
                        f'{setting.stim_amplitude_mA:g} mA',
                        f'{setting.pulse_width_us:g} µs',
                        f'{contacts(setting.cathode)}− / {contacts(setting.anode)}+',
                    ])
                tick_labels.append('\n'.join(lines))
            ax.set_xticks(range(len(doses)), tick_labels, fontsize=5, rotation=0, ha='center')
            ax.set_xlabel('Right TEED [µW]')
            ax.set_ylabel(('Right low beta band power sum [dB]' if row==0 else 'Right aperiodic offset') if col==0 else '')
            madrs_scores = sorted(f.loc[f.visit.eq(visit), 'madrs'].dropna().unique())
            madrs_label = ', '.join(f'{score:g}' for score in madrs_scores) or 'unavailable'
            ax.set_title(f'{label.title()}\nMADRS {madrs_label}' if row==0 else '',
                         loc='left',weight='bold',fontsize=5,pad=3)
            ax.grid(False)
            ax.tick_params(axis='both',labelsize=5,length=1.75,width=.4)
            results=stats[(stats.visit==label)&(stats.feature==feature)]
            if len(results):
                lo,hi=ax.get_ylim();span=hi-lo
                for lane,r in enumerate(results.itertuples()):
                    i=doses.index(r.teed_a_uW);j=doses.index(r.teed_b_uW)
                    y=hi+span*(.07+.16*lane)
                    ax.plot([i,i,j,j],[y,y+.025*span,y+.025*span,y],color='.25',lw=.4)
                    value = r.p_value if args.uncorrected_p_values else r.q_bh
                    prefix = 'p' if args.uncorrected_p_values else 'q'
                    text=f'{prefix}={value:.3g}' if np.isfinite(value) else 'insufficient n'
                    ax.text((i+j)/2,y+.035*span,text,ha='center',va='bottom',fontsize=5)
                ax.set_ylim(lo,hi+span*(.2+.16*len(results)))
            else:
                ax.text(.5,.95,'One TEED group',transform=ax.transAxes,ha='center',va='top',fontsize=5,color='.4')
    # Share limits within each feature row, including significance annotations.
    for row_axes in axes:
        lower = min(ax.get_ylim()[0] for ax in row_axes)
        upper = max(ax.get_ylim()[1] for ax in row_axes)
        for ax in row_axes:
            ax.set_ylim(lower, upper)
    fig.suptitle('Right neural features by stimulation dose within each NBU visit',fontsize=5,y=.995)
    impedance_note = (f'TEED assumes constant {args.fixed_impedance_ohm:g} Ω.' if args.fixed_impedance_ohm is not None
                      else 'TEED uses latest prior mean bipolar impedance.')
    significance_note = ('uncorrected p-values' if args.uncorrected_p_values else 'BH q across all comparisons')
    fig.text(.5,.008,'Daytime · 5-minute medians · two-sided label permutation, 9,999 resamples · ' + significance_note + '\n'
             + impedance_note + ' Transition bins excluded. Tests are exploratory; serial dependence is not modeled.',ha='center',fontsize=5)
    fig.tight_layout(rect=[0,.09,1,.91],h_pad=1.4,w_pad=.7)
    color_axis = fig.add_axes([.36, .95, .28, .008])
    colorbar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=teed_norm, cmap=teed_cmap),
                            cax=color_axis, orientation='horizontal')
    colorbar.set_label('Right TEED [µW] — shared color scale', fontsize=5)
    colorbar.ax.tick_params(labelsize=5,length=1.75,width=.4)
    colorbar.outline.set_linewidth(.5)
    for ext in ['png','pdf']: fig.savefig(OUT/f'right_features_by_teed.{ext}',dpi=300)
    plt.close(fig)
    (OUT/'methods.txt').write_text('Daytime right-hemisphere features. Identical five-minute median aggregation to plot_daytime_psd_and_features._median_5min_features. Entire bins crossing setting boundaries or lacking setting coverage are excluded. No minimum count of successful 10-second fits per bin, matching earlier plots. TEED = I[mA]^2 * latest prior mean right bipolar impedance[ohm] * PW[us] * Hz / 1e6, a power proxy in microwatts. Equal TEED values pooled within each of five NBU stays (day -1/day 0 share the first row). Pairwise two-sided permutation of five-minute bin labels, statistic mean difference of bin medians, 9999 resamples (exact enumeration when fewer possible), seed 20261124, BH correction across all valid pairs and both features. At least two bins per group required. Serial dependence and time/programming confounding are not modeled: exploratory associations, not causal effects.\n')
    print(summary.to_string())
    if args.fixed_impedance_ohm is not None:
        method_path = OUT/'methods.txt'
        method_path.write_text(method_path.read_text().replace('latest prior mean right bipolar impedance[ohm]',
                              f'assumed constant {args.fixed_impedance_ohm:g} ohm impedance'))
    print(stats.to_string(index=False))
    print(OUT/'right_features_by_teed.png')

if __name__=='__main__': main()
