# -*- coding: utf-8 -*-
"""Stage 2: model selection - nested SVM vs Random Forest comparison.

Usage (from the repository root):
    python scripts/02_model_selection_svm_rf.py
Input: output of stage 1 (features_256_v2). Independent of stage 3.

Outer CV: hold out one day rank (0/1/2) across all sites and campaigns.
Inner CV: two-fold validation across the remaining day ranks.
Inner tuning uses up to 40 recordings per ecological class and day rank;
final models are refitted on ALL outer-training recordings and evaluated
on ALL held-out recordings.

Compared representations: 64, 128, 256 total coefficients, with equal
numbers of audible and ultrasonic coefficients. Reduced-resolution features
are weighted means on the linear-magnitude scale, followed by natural log.

Outputs:
  optimization_grid_selection.csv: best parameter set per algorithm, band,
                                   resolution and held-out day
  optimization_outer_scores.csv: selected models and held-out metrics

"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, adjusted_mutual_info_score, f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC

# =============================== EDIT HERE ===============================
FEATURES_DIR = r'data/features_256_v2'
OUTPUT_DIR = r'data/optimization_SVM_RF_V2_results'
N_JOBS = 1  # Safe default; increase according to available memory.
# ========================================================================

SEED = 24
MAX_TUNING_PER_CLASS_DAY = 40
TOTAL_BINS = (64, 128, 256)
BANDS = ('audible', 'ultrasonic', 'large')
WAVS_PER_DAY = 1440
COLUMNS = [f'bin_reduced_{i}' for i in range(256)]
HABITATS = ('Forest', 'Lake', 'Lagoon', 'Savannah', 'Wetgrassland')
DATES = {
    'MAY2022': ('2022-05-18', '2022-05-22', '2022-05-24'),
    'DECEMBRE2022': ('2022-12-04', '2022-12-07', '2022-12-10'),
    'MARCH2023': ('2023-03-11', '2023-03-17', '2023-03-22'),
    'JULY2023': ('2023-07-01', '2023-07-05', '2023-07-13'),
    'OCTOBER2023': ('2023-10-06', '2023-10-09', '2023-10-12'),
}
SVM_GRID = [
    {'kernel': ['linear'], 'C': [0.1, 1, 10]},
    {'kernel': ['rbf'], 'C': [0.1, 1, 10], 'gamma': ['scale', 'auto']},
    {'kernel': ['poly'], 'C': [0.1, 1, 10], 'gamma': ['scale', 'auto'],
     'degree': [2, 3]},
]
RF_GRID = {'n_estimators': [100, 200, 300],
           'max_depth': [None, 5, 10],
           'max_features': ['sqrt', 'log2'],
           'class_weight': ['balanced']}
REPO_ROOT = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def load_dataset(input_dir):
    fmap_path = input_dir / '_metadata' / 'frequency_bin_map_v2.csv'
    if not fmap_path.is_file():
        raise FileNotFoundError(f'Missing frequency map: {fmap_path}')
    fmap = pd.read_csv(fmap_path)
    if (len(fmap) != 256 or fmap.feature.tolist() != COLUMNS or
            fmap.band.tolist() != ['audible'] * 128 + ['ultrasonic'] * 128):
        raise ValueError('Incompatible 128+128 feature map')
    weights = fmap.n_fft_bins.to_numpy(dtype=float)
    if np.any(weights <= 0) or not np.isfinite(weights).all():
        raise ValueError('Invalid frequency-bin weights')
    files = sorted(input_dir.glob('reduced_df_*.csv'))
    if len(files) != 75:
        raise ValueError(f'Expected 75 site-day CSVs, found {len(files)}')
    frames = [pd.read_csv(f, dtype={k: 'float32' for k in COLUMNS}) for f in files]
    required = {'file_name', 'date', 'label_LOCATION', 'label_MONTH',
                'label_DAYNIGHT', 'label_DAY_encoded', *COLUMNS}
    for path, frame in zip(files, frames):
        if not required.issubset(frame.columns):
            raise ValueError(f'Missing columns in {path.name}: {required - set(frame.columns)}')
        if not np.isfinite(frame[COLUMNS].to_numpy()).all():
            raise ValueError(f'Invalid feature values in {path.name}')
    data = pd.concat(frames, ignore_index=True)
    data['label_DAY_encoded'] = pd.to_numeric(data.label_DAY_encoded).astype(int)
    for key in ('file_name', 'date', 'label_LOCATION', 'label_MONTH', 'label_DAYNIGHT'):
        data[key] = data[key].astype(str).str.strip()
    if not data.label_DAY_encoded.isin([0, 1, 2]).all():
        raise ValueError('Day ranks must be 0, 1, or 2')
    if not data.label_DAYNIGHT.isin(['day', 'night']).all():
        raise ValueError('Invalid day/night labels')
    if data.duplicated(['label_LOCATION', 'date', 'file_name']).any():
        raise ValueError('Duplicated recordings')

    counts = data.groupby(['label_MONTH', 'label_LOCATION', 'date']).size()
    expected = {(month, habitat, date) for month, dates in DATES.items()
                for habitat in HABITATS for date in dates}
    if set(counts.index) != expected:
        raise ValueError('Missing or unexpected site-day groups')
    for month, dates in DATES.items():
        for habitat in HABITATS:
            for rank, day in enumerate(dates):
                mask = (data.label_MONTH.eq(month) & data.label_LOCATION.eq(habitat) &
                        data.date.eq(day))
                if not data.loc[mask, 'label_DAY_encoded'].eq(rank).all():
                    raise ValueError(f'Incorrect day rank: {month}/{habitat}/{day}')
    if (counts > WAVS_PER_DAY).any():
        raise ValueError('Some site-days contain more than 1,440 recordings')
    incomplete = int((counts < WAVS_PER_DAY).sum())
    print(f'Loaded {len(data):,} recordings in 75 site-days; '
          f'{incomplete} incomplete days retained.')
    data['habitat_pub'] = data.label_LOCATION.replace({'Lagoon': 'Pond'})
    data['ecological_class'] = (data.label_MONTH + '_' + data.habitat_pub + '_' +
                                data.label_DAYNIGHT)
    encoder = LabelEncoder()
    data['class_id'] = encoder.fit_transform(data.ecological_class)
    if len(encoder.classes_) != 50:
        raise ValueError(f'Expected 50 classes; found {len(encoder.classes_)}')
    presence = pd.crosstab(data.ecological_class, data.label_DAY_encoded)
    if set(presence.columns) != {0, 1, 2} or (presence == 0).any().any():
        raise ValueError('All 50 classes must occur in each day rank')
    return data, weights, encoder


def feature_matrix(frame, weights, band, total_bins):
    per_band = total_bins // 2
    first, last = {'audible': (0, 128), 'ultrasonic': (128, 256),
                   'large': (0, 256)}[band]
    fine = frame[COLUMNS[first:last]].to_numpy(dtype=np.float64)
    if per_band == 128:
        return fine
    size = 128 // per_band
    channels = (last - first) // 128
    # Preserve the original physical definition: average linear magnitudes,
    # weighted by the number of FFT centers, before applying ln().
    linear = np.exp(fine).reshape(len(frame), channels, per_band, size)
    weight = weights[first:last].reshape(1, channels, per_band, size)
    return np.log((linear * weight).sum(axis=3) / weight.sum(axis=3)).reshape(
        len(frame), channels * per_band)


def sample_training_days(frame):
    pieces = []
    for _, group in frame.groupby(['class_id', 'label_DAY_encoded'], sort=True):
        pieces.extend(group.sample(n=min(MAX_TUNING_PER_CLASS_DAY, len(group)),
                                    random_state=SEED).index.tolist())
    return frame.loc[sorted(pieces)]


def inner_splits(frame):
    ranks = frame.label_DAY_encoded.to_numpy()
    days = sorted(np.unique(ranks).tolist())
    if len(days) != 2:
        raise ValueError('Nested CV requires exactly two inner day ranks')
    return [(np.flatnonzero(ranks != day), np.flatnonzero(ranks == day))
            for day in days]


def tune(subsample, weights, band, total_bins, algorithm):
    X = feature_matrix(subsample, weights, band, total_bins)
    y = subsample.class_id.to_numpy()
    folds = inner_splits(subsample)
    for train_idx, test_idx in folds:
        if set(y[test_idx]) - set(y[train_idx]):
            raise ValueError('Some classes are absent from an inner training day')
    if algorithm == 'SVM':
        model = SVC(probability=False, class_weight='balanced',
                    random_state=SEED, cache_size=500)
        grid = SVM_GRID
    else:
        model = RandomForestClassifier(random_state=SEED, n_jobs=1)
        grid = RF_GRID
    search = GridSearchCV(model, grid, scoring='accuracy', cv=folds,
                          n_jobs=N_JOBS, error_score='raise', refit=False)
    search.fit(X, y)
    best = int(np.argmax(search.cv_results_['mean_test_score']))
    return dict(algorithm=algorithm, band=band, total_bins=total_bins,
                inner_accuracy_mean=float(search.cv_results_['mean_test_score'][best]),
                inner_accuracy_std=float(search.cv_results_['std_test_score'][best]),
                n_tuning=len(subsample),
                n_candidates=len(search.cv_results_['params']),
                best_params=search.cv_results_['params'][best])


def final_model(chosen, X, y):
    params = chosen['best_params']
    if chosen['algorithm'] == 'SVM':
        model = SVC(**params, probability=True, class_weight='balanced',
                    random_state=SEED, cache_size=500)
    else:
        model = RandomForestClassifier(**params, random_state=SEED,
                                       n_jobs=N_JOBS)
    model.fit(X, y)
    return model


def run():
    input_dir, output_dir = resolve(FEATURES_DIR), resolve(OUTPUT_DIR)
    data, weights, encoder = load_dataset(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_rows, outer_rows = [], []

    for test_day in (0, 1, 2):
        train = data[data.label_DAY_encoded != test_day]
        test = data[data.label_DAY_encoded == test_day]
        tuning = sample_training_days(train)
        print(f'\nOuter test rank {test_day}: {len(train):,} train; '
              f'{len(tuning):,} tuning; {len(test):,} held out', flush=True)
        for band in BANDS:
            results = []
            for total_bins in TOTAL_BINS:
                for algorithm in ('SVM', 'RF'):
                    candidate = tune(tuning, weights, band, total_bins, algorithm)
                    results.append(candidate)
                    candidate_rows.append({'test_day': test_day,
                                           **{k: (json.dumps(v, sort_keys=True)
                                                  if k == 'best_params' else v)
                                              for k, v in candidate.items()}})
                    print(f'  {band:10s} {total_bins:3d} bins {algorithm}: '
                          f'inner accuracy={candidate["inner_accuracy_mean"]:.4f}',
                          flush=True)
            chosen = sorted(results, key=lambda r: (
                -r['inner_accuracy_mean'], r['inner_accuracy_std'],
                r['total_bins'], 0 if r['algorithm'] == 'SVM' else 1))[0]
            model = final_model(chosen,
                                feature_matrix(train, weights, band, chosen['total_bins']),
                                train.class_id.to_numpy())
            X_test = feature_matrix(test, weights, band, chosen['total_bins'])
            # Keep the original optimization protocol: argmax(predict_proba).
            proba = model.predict_proba(X_test)
            predicted = model.classes_[np.argmax(proba, axis=1)]
            observed = test.class_id.to_numpy()
            result = dict(test_day=test_day, band=band,
                          algorithm=chosen['algorithm'], total_bins=chosen['total_bins'],
                          best_params=json.dumps(chosen['best_params'], sort_keys=True),
                          inner_accuracy=chosen['inner_accuracy_mean'],
                          n_train_final=len(train), n_test=len(test),
                          Accuracy=accuracy_score(observed, predicted),
                          F1_macro=f1_score(observed, predicted, average='macro',
                                            labels=np.arange(len(encoder.classes_)),
                                            zero_division=0),
                          AMI=adjusted_mutual_info_score(observed, predicted))
            outer_rows.append(result)
            print(f'  SELECTED {band}: {chosen["algorithm"]}, '
                  f'{chosen["total_bins"]} bins, outer accuracy={result["Accuracy"]:.4f}',
                  flush=True)
        # Checkpoint after every completed outer fold: only the two final CSVs.
        pd.DataFrame(candidate_rows).to_csv(output_dir / 'optimization_grid_selection.csv',
                                             index=False)
        pd.DataFrame(outer_rows).to_csv(output_dir / 'optimization_outer_scores.csv',
                                         index=False)
    print('\nCompleted nested model selection. Stage 3 uses the fixed RF model, '
          'not the fold-specific winners from this comparison.')


if __name__ == '__main__':
    run()
