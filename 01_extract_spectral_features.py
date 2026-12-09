# -*- coding: utf-8 -*-
"""Stage 1: extract 256 spectral features from the raw WAV recordings.

Usage (from the repository root):
    python scripts/01_extract_spectral_features.py
Edit CAMPAIGN_FOLDERS (and OUTPUT_DIR if needed) below beforehand. Relative
paths are resolved from the repository root.

Only the complete 75 site-day workflow is implemented (5 campaigns x 5 habitats
x 3 days). Expected input layout, one folder per campaign:
    <campaign folder>/<logger_id>_segments/YYYYMMDD_HHMMSS.wav
with logger ids 6, 9, 10, 11, 12 (see HABITATS below).

Output: one CSV per site-day (75 CSVs) and _metadata/frequency_bin_map_v2.csv.
The frequency map is needed for the weighted 64/128/256-bin optimization.

Protocol: mono, 96 kHz; 100-ms periodic Hann STFT (50% overlap, no padding);
time-averaged magnitude, followed by frequency-group averaging and ln(x+1e-10).
128 features in [150, 18000) Hz and 128 in [18000, 35850) Hz.
WAVs lasting at least 50 seconds are accepted without padding or truncation.
"""
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import csv
import re

import numpy as np
import soundfile as sf
from scipy.fft import rfft
from scipy.signal.windows import hann
from numpy.lib.stride_tricks import sliding_window_view

# =============================== EDIT HERE ===============================
CAMPAIGN_FOLDERS = {
    'C1_May2022': r'data/raw_audio/C1_MSR_May2022',
    'C2_December2022': r'data/raw_audio/C2_MSR_December2022',
    'C3_March2023': r'data/raw_audio/C3_MSR_March2023',
    'C4_July2023': r'data/raw_audio/C4_MSR_July2023',
    'C5_October2023': r'data/raw_audio/C5_MSR_October2023',
}
OUTPUT_DIR = r'data/features_256_v2'
OVERWRITE = False
# ========================================================================

SR = 96000
N_FFT = 9600
HOP = 4800
BATCH_SIZE = 64
EPS = 1e-10
LAT, LON = -26.5480, 32.7761
TIMEZONE = ZoneInfo('Africa/Maputo')
HABITATS = {6: 'Wetgrassland', 9: 'Savannah', 10: 'Forest',
            11: 'Lake', 12: 'Lagoon'}  # Original internal label; shown as Pond in figures.
CAMPAIGNS = {
    'C1_May2022': ('MAY2022', ('2022-05-18', '2022-05-22', '2022-05-24')),
    'C2_December2022': ('DECEMBRE2022', ('2022-12-04', '2022-12-07', '2022-12-10')),
    'C3_March2023': ('MARCH2023', ('2023-03-11', '2023-03-17', '2023-03-22')),
    'C4_July2023': ('JULY2023', ('2023-07-01', '2023-07-05', '2023-07-13')),
    'C5_October2023': ('OCTOBER2023', ('2023-10-06', '2023-10-09', '2023-10-12')),
}
FEATURES = [f'bin_reduced_{i}' for i in range(256)]
META = ['file_name', 'date', 'label_LOCATION', 'label_DAY', 'label_PERIOD',
        'label_MONTH', 'label_DAYNIGHT', 'label_DAY_encoded', 'path',
        'logger_id', 'sample_rate_hz', 'duration_s', 'stft_frames']
NAME_RE = re.compile(r'^(\d{8})_(\d{6})\.wav$', re.IGNORECASE)
REPO_ROOT = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def frequency_groups():
    centers = np.fft.rfftfreq(N_FFT, 1 / SR)
    groups, metadata = [], []
    for band, low, high in [('audible', 150., 18000.),
                            ('ultrasonic', 18000., 35850.)]:
        indexes = np.flatnonzero((centers >= low) & (centers < high))
        for group in np.array_split(indexes, 128):
            idx = len(groups)
            groups.append(group)
            metadata.append(dict(feature=FEATURES[idx], index=idx, band=band,
                                 nominal_lower_hz_inclusive=low,
                                 nominal_upper_hz_exclusive=high,
                                 first_fft_center_hz=float(centers[group[0]]),
                                 last_fft_center_hz=float(centers[group[-1]]),
                                 mean_fft_center_hz=float(centers[group].mean()),
                                 n_fft_bins=len(group)))
    return groups, metadata


def file_timestamp(filename):
    match = NAME_RE.fullmatch(filename)
    if match is None:
        raise ValueError(f'Invalid WAV filename: {filename}')
    return datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M%S')


def is_day(timestamp):
    from astral import Observer
    from astral.sun import sun
    local = timestamp.replace(tzinfo=TIMEZONE)
    solar = sun(Observer(latitude=LAT, longitude=LON),
                date=local.date(), tzinfo=TIMEZONE)
    return 'day' if solar['sunrise'] <= local < solar['sunset'] else 'night'


def spectral_features(path, groups):
    with sf.SoundFile(str(path)) as wav:
        if wav.samplerate != SR or wav.channels != 1:
            raise ValueError(f'{path}: expected mono audio at 96000 Hz')
        duration = len(wav) / SR
        if duration < 50.:
            raise ValueError(f'{path}: recording is shorter than 50 seconds')
        audio = wav.read(dtype='float32', always_2d=False)
    if not np.isfinite(audio).all():
        raise ValueError(f'{path}: NaN or infinity in audio')
    frames = sliding_window_view(audio, N_FFT)[::HOP]
    window = hann(N_FFT, sym=False).astype(np.float32)
    magnitude = np.zeros(N_FFT // 2 + 1, dtype=np.float64)
    for start in range(0, len(frames), BATCH_SIZE):
        part = frames[start:start + BATCH_SIZE] * window[None, :]
        magnitude += np.abs(rfft(part, n=N_FFT, axis=1)).sum(axis=0, dtype=np.float64)
    magnitude /= len(frames)
    values = np.array([np.log(magnitude[g].mean() + EPS) for g in groups])
    if not np.isfinite(values).all():
        raise ValueError(f'{path}: invalid spectral features')
    return values, duration, len(frames)


def find_days():
    for campaign, (month, dates) in CAMPAIGNS.items():
        root = resolve(CAMPAIGN_FOLDERS[campaign])
        if not root.is_dir():
            raise FileNotFoundError(f'Campaign folder not found: {root}')
        for logger, habitat in sorted(HABITATS.items()):
            source = root / f'{logger}_segments'
            if not source.is_dir():
                raise FileNotFoundError(f'Logger folder not found: {source}')
            grouped = defaultdict(list)
            for path in source.iterdir():
                if path.is_file() and path.suffix.lower() == '.wav':
                    match = NAME_RE.fullmatch(path.name)
                    if match:
                        date = datetime.strptime(match.group(1), '%Y%m%d').date().isoformat()
                        if date in dates:
                            grouped[date].append(path)
            for rank, date in enumerate(dates):
                files = sorted(grouped[date])
                if not files:
                    raise FileNotFoundError(f'No recordings for {campaign}/{habitat}/{date}')
                if len(files) > 1440:
                    raise ValueError(f'Too many files for {campaign}/{habitat}/{date}')
                yield month, logger, habitat, rank, date, files


def main():
    output = resolve(OUTPUT_DIR)
    groups, frequency_map = frequency_groups()
    # Verify all 75 groups and dependencies before extracting hours of audio.
    days = list(find_days())
    if len(days) != 75:
        raise ValueError(f'Expected 75 site-days, found {len(days)}')
    is_day(datetime(2022, 12, 7, 2))  # Check Astral/timezone early.
    output.mkdir(parents=True, exist_ok=True)
    metadata_dir = output / '_metadata'
    metadata_dir.mkdir(exist_ok=True)
    map_path = metadata_dir / 'frequency_bin_map_v2.csv'
    with map_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(frequency_map[0]))
        writer.writeheader()
        writer.writerows(frequency_map)

    total = 0
    for num, (month, logger, habitat, rank, date, wavs) in enumerate(days, 1):
        filename = f'reduced_df_{month}_{habitat}_{date.replace("-", "")}.csv'
        target = output / filename
        if target.exists() and not OVERWRITE:
            print(f'[{num:02d}/75] Existing file skipped: {filename}', flush=True)
            continue
        temporary = target.with_suffix('.csv.part')
        try:
            with temporary.open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=META + FEATURES)
                writer.writeheader()
                for i, path in enumerate(wavs, 1):
                    stamp = file_timestamp(path.name)
                    values, duration, nframes = spectral_features(path, groups)
                    row = dict(file_name=path.name, date=date, label_LOCATION=habitat,
                               label_DAY=date, label_PERIOD=stamp.strftime('%H:%M:%S'),
                               label_MONTH=month, label_DAYNIGHT=is_day(stamp),
                               label_DAY_encoded=rank, path=f'{logger}_segments/{path.name}',
                               logger_id=logger, sample_rate_hz=SR,
                               duration_s=f'{duration:.6f}', stft_frames=nframes)
                    row.update(zip(FEATURES, map(float, values)))
                    writer.writerow(row)
                    if i % 200 == 0:
                        print(f'[{num:02d}/75] {filename}: {i}/{len(wavs)}', flush=True)
            temporary.replace(target)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        total += len(wavs)
        print(f'[{num:02d}/75] Saved {filename} ({len(wavs)} recordings)', flush=True)
    print(f'Completed. New recordings processed: {total:,}; folder: {output}')


if __name__ == '__main__':
    main()
