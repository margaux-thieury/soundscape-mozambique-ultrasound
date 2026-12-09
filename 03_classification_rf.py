# -*- coding: utf-8 -*-
"""Stage 3: final Random Forest classification across all ecological tasks.

Usage (from the repository root):
    python scripts/03_classification_rf.py
Input: output of stage 1 (features_256_v2). The complete seven-task workflow is
the only mode.
Use the same classifier and three held-out-day splits for all frequency bands.
Incomplete recording days are retained; no fake recordings are generated.

Outputs:
  - The four summary CSV files required by the final Figures 3–5 script.
  - One prediction table per ecological task, frequency band and test fold.
    Each table contains recording identifiers, actual and predicted class names,
    and probabilities for ALL classes (named prob__<class_name>).

Prediction tables are saved as compressed CSV (.csv.gz) by default to avoid
excessive disk usage. Set COMPRESS_PREDICTIONS = False for ordinary .csv files.
Read compressed files with pd.read_csv(path), without manual decompression.

This is the fixed 300-tree Random Forest analysis, NOT a new grid search.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, adjusted_mutual_info_score,
                             f1_score, precision_recall_fscore_support)
from sklearn.preprocessing import LabelEncoder

# =============================== EDIT HERE ===============================
FEATURES_DIR = r'data/features_256_v2'
OUTPUT_DIR = r'data/results_prediction_RF_V2'
RF_N_JOBS = 4  # Set to 1 if memory is limited.
COMPRESS_PREDICTIONS = True  # False => ordinary .csv (much larger files).
# ========================================================================

RF_TREES = 300
SEED = 24
FEATURES = [f'bin_reduced_{i}' for i in range(256)]
BANDS = {'audible': np.arange(128),
         'ultrasonic': np.arange(128, 256),
         'large': np.arange(256)}
SPLITS = (([0, 1], 2), ([1, 2], 0), ([0, 2], 1))
HABITATS = ('Forest', 'Lake', 'Lagoon', 'Savannah', 'Wetgrassland')
DATES = {
    'MAY2022': ('2022-05-18', '2022-05-22', '2022-05-24'),
    'DECEMBRE2022': ('2022-12-04', '2022-12-07', '2022-12-10'),
    'MARCH2023': ('2023-03-11', '2023-03-17', '2023-03-22'),
    'JULY2023': ('2023-07-01', '2023-07-05', '2023-07-13'),
    'OCTOBER2023': ('2023-10-06', '2023-10-09', '2023-10-12'),
}
REPO_ROOT = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()


def resolve(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def load_features(input_dir):
    fmap_path = input_dir / '_metadata' / 'frequency_bin_map_v2.csv'
    if not fmap_path.is_file():
        raise FileNotFoundError(f'Missing V2 frequency map: {fmap_path}')
    fmap = pd.read_csv(fmap_path)
    if (len(fmap) != 256 or fmap.feature.tolist() != FEATURES or
            fmap.band.tolist() != ['audible'] * 128 + ['ultrasonic'] * 128):
        raise ValueError('Frequency map is incompatible with 128+128 features')
    files = sorted(input_dir.glob('reduced_df_*.csv'))
    if len(files) != 75:
        raise ValueError(f'Expected 75 site-day CSVs; found {len(files)}')
    all_frames = []
    required = {'file_name', 'date', 'label_LOCATION', 'label_MONTH',
                'label_DAYNIGHT', 'label_DAY_encoded', *FEATURES}
    for path in files:
        df = pd.read_csv(path, dtype={f: 'float32' for f in FEATURES})
        if not required.issubset(df.columns):
            raise ValueError(f'Missing columns in {path.name}: {required - set(df.columns)}')
        if not np.isfinite(df[FEATURES].to_numpy()).all():
            raise ValueError(f'Invalid spectral values in {path.name}')
        all_frames.append(df)
    data = pd.concat(all_frames, ignore_index=True)
    for col in ('file_name', 'date', 'label_LOCATION', 'label_MONTH', 'label_DAYNIGHT'):
        data[col] = data[col].astype(str).str.strip()
    data['label_DAY_encoded'] = pd.to_numeric(data.label_DAY_encoded).astype(int)
    if not data.label_DAY_encoded.isin([0, 1, 2]).all():
        raise ValueError('Day ranks must be 0, 1 or 2')
    if not data.label_DAYNIGHT.isin(['day', 'night']).all():
        raise ValueError('Invalid day/night labels')
    if data.duplicated(['label_LOCATION', 'date', 'file_name']).any():
        raise ValueError('Duplicated recording identifiers')
    expected = {(month, hab, day) for month, days in DATES.items()
                for hab in HABITATS for day in days}
    counts = data.groupby(['label_MONTH', 'label_LOCATION', 'date']).size()
    if set(counts.index.tolist()) != expected:
        raise ValueError('Missing or unexpected site-days')
    if (counts > 1440).any():
        raise ValueError('More than 1,440 recordings in at least one site-day')
    for month, days in DATES.items():
        for habitat in HABITATS:
            for rank, date in enumerate(days):
                mask = data.label_MONTH.eq(month) & data.label_LOCATION.eq(habitat) & data.date.eq(date)
                if not data.loc[mask, 'label_DAY_encoded'].eq(rank).all():
                    raise ValueError(f'Incorrect day rank: {month}/{habitat}/{date}')
    incomplete = int((counts < 1440).sum())
    print(f'Loaded {len(data):,} recordings, 75 site-days; '
          f'{incomplete} incomplete days retained.')
    data['habitat_pub'] = data.label_LOCATION.replace({'Lagoon': 'Pond'})
    global_class = data.label_MONTH + '_' + data.habitat_pub + '_' + data.label_DAYNIGHT
    if global_class.nunique() != 50:
        raise ValueError('Expected 50 global ecological classes')
    occurrence = pd.crosstab(global_class, data.label_DAY_encoded)
    if set(occurrence.columns) != {0, 1, 2} or (occurrence == 0).any().any():
        raise ValueError('All 50 ecological classes must occur in every day rank')
    return data


def ecological_tasks(data):
    # 1 + 5 + 2 + 5 + 10 + 10 + 25 = 58 independent prediction settings.
    y = data.label_MONTH + '_' + data.habitat_pub + '_' + data.label_DAYNIGHT
    yield 'MonthHabitatDiel', 'All', data, y
    for month, sub in data.groupby('label_MONTH', sort=True):
        yield 'HabitatDiel_Month', str(month), sub, sub.habitat_pub + '_' + sub.label_DAYNIGHT
    for diel, sub in data.groupby('label_DAYNIGHT', sort=True):
        yield 'HabitatMonth_Diel', str(diel), sub, sub.habitat_pub + '_' + sub.label_MONTH
    for habitat, sub in data.groupby('habitat_pub', sort=True):
        yield 'MonthDiel_Habitat', str(habitat), sub, sub.label_MONTH + '_' + sub.label_DAYNIGHT
    for (month, diel), sub in data.groupby(['label_MONTH', 'label_DAYNIGHT'], sort=True):
        yield 'Habitat_MonthDiel', f'{month}_{diel}', sub, sub.habitat_pub
    for (habitat, diel), sub in data.groupby(['habitat_pub', 'label_DAYNIGHT'], sort=True):
        yield 'Month_HabitatDiel', f'{habitat}_{diel}', sub, sub.label_MONTH
    for (habitat, month), sub in data.groupby(['habitat_pub', 'label_MONTH'], sort=True):
        yield 'Diel_HabitatMonth', f'{habitat}_{month}', sub, sub.label_DAYNIGHT


def save_predictions(subset, test_positions, global_test, y_true, y_pred,
                     probabilities, class_names, experiment, condition,
                     band, train_days, test_day, output_dir):
    """Save held-out predictions and complete class-probability vectors."""
    fields = ['file_name', 'date', 'label_MONTH', 'habitat_pub',
              'label_DAYNIGHT', 'label_DAY_encoded']
    if 'path' in subset.columns:
        fields.insert(0, 'path')
    out = subset.iloc[test_positions][fields].copy().reset_index(drop=True)
    out = out.rename(columns={'label_MONTH': 'campaign',
                              'habitat_pub': 'habitat',
                              'label_DAYNIGHT': 'diel',
                              'label_DAY_encoded': 'day_rank'})
    out.insert(0, 'row_id', global_test)
    out['true_label'] = y_true
    out['true_label_name'] = class_names[y_true]
    out['predicted_label'] = y_pred
    out['predicted_label_name'] = class_names[y_pred]

    # Probability columns identify their classes without needing another file.
    probability_columns = [f'prob__{name}' for name in class_names]
    if probabilities.shape != (len(out), len(class_names)):
        raise ValueError(f'Invalid probability shape: {experiment}/{condition}')
    if not np.all(np.isfinite(probabilities)) or not np.allclose(
            probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError(f'Invalid class probabilities: {experiment}/{condition}')
    out = pd.concat([out, pd.DataFrame(probabilities,
                                      columns=probability_columns)], axis=1)

    folder = output_dir / 'predictions' / experiment / condition
    folder.mkdir(parents=True, exist_ok=True)
    train_code = ''.join(map(str, train_days))
    suffix = '.csv.gz' if COMPRESS_PREDICTIONS else '.csv'
    destination = folder / f'results_{band}_train_{train_code}_test_{test_day}{suffix}'
    temporary = destination.with_name(destination.name + '.part')
    compression = 'gzip' if COMPRESS_PREDICTIONS else None
    out.to_csv(temporary, index=False, compression=compression,
               float_format='%.12g')
    temporary.replace(destination)


def run_task(X, experiment, condition, subset, target, output_dir):
    encoder = LabelEncoder()
    labels = encoder.fit_transform(target)
    rank = subset.label_DAY_encoded.to_numpy(dtype=np.int8)
    rows = subset.index.to_numpy(dtype=np.int64)
    n_classes = len(encoder.classes_)
    metrics, perclass = [], []

    for train_days, test_day in SPLITS:
        train = np.flatnonzero(np.isin(rank, train_days))
        test = np.flatnonzero(rank == test_day)
        if not len(train) or not len(test):
            raise ValueError(f'Empty fold for {experiment}/{condition}')
        if set(np.arange(n_classes)) - set(labels[train]):
            raise ValueError(f'Training classes missing for {experiment}/{condition}')
        global_train, global_test = rows[train], rows[test]
        y_train, y_test = labels[train], labels[test]
        for band, columns in BANDS.items():
            model = RandomForestClassifier(n_estimators=RF_TREES,
                                           max_depth=None,
                                           max_features='sqrt',
                                           class_weight='balanced',
                                           random_state=SEED,
                                           n_jobs=RF_N_JOBS)
            model.fit(X[np.ix_(global_train, columns)], y_train)
            # sklearn's RandomForestClassifier.predict selects argmax over
            # predict_proba; compute the latter only once to save time.
            probabilities = model.predict_proba(X[np.ix_(global_test, columns)])
            prediction = model.classes_[np.argmax(probabilities, axis=1)]
            all_classes = np.arange(n_classes)
            save_predictions(subset, test, global_test, y_test, prediction,
                             probabilities, encoder.classes_, experiment,
                             condition, band, train_days, test_day, output_dir)
            scores = dict(algorithm='RF', Experiment=experiment, Folder=condition,
                          Band=band, train_days='-'.join(map(str, train_days)),
                          test_day=int(test_day), n_train=len(train), n_test=len(test),
                          n_classes=n_classes,
                          Accuracy=float(accuracy_score(y_test, prediction)),
                          F1_macro=float(f1_score(y_test, prediction,
                                                  labels=all_classes, average='macro',
                                                  zero_division=0)),
                          AMI=float(adjusted_mutual_info_score(y_test, prediction)))
            metrics.append(scores)
            _, _, f1, support = precision_recall_fscore_support(
                y_test, prediction, labels=all_classes, zero_division=0)
            perclass.extend(dict(Experiment=experiment, Folder=condition,
                                 Band=band, class_code=int(i),
                                 class_name=str(encoder.classes_[i]),
                                 test_day=int(test_day), F1=float(f1[i]),
                                 support=int(support[i]))
                            for i in all_classes)
    return metrics, perclass


def save_results(score_rows, class_rows, output_dir):
    # Exactly four final files, with the original column names expected by plots.
    scores = pd.DataFrame(score_rows).sort_values(['Experiment', 'Folder', 'test_day', 'Band'])
    scores.to_csv(output_dir / 'classification_metrics_v2.csv', index=False)

    paired = scores.pivot(index=['Experiment', 'Folder', 'test_day'],
                          columns='Band', values=['Accuracy', 'F1_macro', 'AMI'])
    paired.columns = [f'{metric}_{band}' for metric, band in paired.columns]
    paired = paired.reset_index()
    for metric in ('AMI', 'Accuracy', 'F1_macro'):
        paired[f'Delta_{metric}_large_minus_audible'] = (
            paired[f'{metric}_large'] - paired[f'{metric}_audible'])
    # Preserve the exact column order used in the original Figure 5 tables.
    ordered = ['Experiment', 'Folder', 'test_day']
    ordered += [f'{metric}_{band}' for metric in ('AMI', 'Accuracy', 'F1_macro')
                for band in ('audible', 'large', 'ultrasonic')]
    ordered += ['Delta_AMI_large_minus_audible',
                'Delta_Accuracy_large_minus_audible',
                'Delta_F1_macro_large_minus_audible']
    paired[ordered].to_csv(output_dir / 'delta_AMI_by_fold_v2.csv', index=False)

    classes = pd.DataFrame(class_rows)
    group = ['Experiment', 'Folder', 'Band', 'class_code', 'class_name']
    means = classes.groupby(group, as_index=False).agg(
        F1_mean=('F1', 'mean'), F1_std=('F1', 'std'),
        support_total=('support', 'sum'))
    means.to_csv(output_dir / 'class_f1_mean_v2.csv', index=False)
    means.loc[(means.Experiment == 'MonthHabitatDiel') & (means.Folder == 'All')].to_csv(
        output_dir / 'figure4_class_f1_global_v2.csv', index=False)


def main():
    output_dir = resolve(OUTPUT_DIR)
    data = load_features(resolve(FEATURES_DIR))
    X = data[FEATURES].to_numpy(dtype=np.float32, copy=True)
    tasks = list(ecological_tasks(data))
    if len(tasks) != 58:
        raise ValueError(f'Expected 58 ecological settings; found {len(tasks)}')
    print(f'{len(tasks)} prediction settings × 3 bands × 3 held-out folds = '
          f'{len(tasks) * 9} Random Forest fits.')
    output_dir.mkdir(parents=True, exist_ok=True)
    all_scores, all_classes = [], []
    for i, (experiment, condition, subset, target) in enumerate(tasks, 1):
        print(f'[{i:02d}/{len(tasks)}] {experiment}/{condition}', flush=True)
        score_rows, class_rows = run_task(X, experiment, condition, subset, target,
                                          output_dir)
        all_scores.extend(score_rows)
        all_classes.extend(class_rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_results(all_scores, all_classes, output_dir)
    print(f'Completed. Four summary CSVs and prediction/probability tables '
          f'saved in {output_dir}')


if __name__ == '__main__':
    main()
