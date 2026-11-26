"""Recompute 10-second Welch PSDs from cleaned 250 Hz LFP, in local storage.

The publication spectra use nonoverlapping 2,500-sample windows, a Hann
window, constant detrending, density scaling and all 0–125 Hz bins (0.1 Hz).
Window boundaries follow sample positions, exactly as the historical data.
NaN windows and recording gaps are retained for downstream matching.
"""
import argparse
import pickle

import numpy as np
import pandas as pd
from scipy.signal import welch

from config import MAPPING, NBU_ROOT, SOURCE_SPECTRA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--force', action='store_true', help='Recompute even if the local cache exists.')
    args = parser.parse_args()
    mapping = pd.read_csv(MAPPING)
    mapping = mapping.loc[mapping.subject.eq('TRBD001')]
    if mapping.empty:
        raise ValueError('No TRBD001 channels in mapping')
    for row in mapping.itertuples():
        source = NBU_ROOT / row.date / 'LFP/clean/timedomain_LFP.parq'
        output = SOURCE_SPECTRA / row.date / 'LFP/clean' / f'spectra_highres_spectra_{row.channel}.pkl'
        if output.exists() and not args.force and output.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            print(f'Cached {row.date} {row.channel}', flush=True)
            continue
        signal = pd.read_parquet(source, columns=[row.channel])
        n_windows = len(signal) // 2500
        if not n_windows:
            raise ValueError(f'No complete windows in {source}')
        chunks = []
        for start in range(0, n_windows, 256):
            end = min(start + 256, n_windows)
            windows = signal.iloc[start*2500:end*2500, 0].to_numpy().reshape(-1, 2500)
            freqs, powers = welch(windows, fs=250, nperseg=2500, noverlap=0, axis=1)
            chunks.append(powers)
        spectrum = pd.DataFrame(np.concatenate(chunks),
                                index=np.asarray(signal.index[:n_windows*2500:2500]), columns=freqs)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('wb') as file:
            pickle.dump({'df_spec': spectrum, 'freqs': freqs}, file)
        print(f'Computed {row.date} {row.channel}: {spectrum.shape}', flush=True)


if __name__ == '__main__':
    main()
