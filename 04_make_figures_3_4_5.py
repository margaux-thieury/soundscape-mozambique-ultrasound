# -*- coding: utf-8 -*-
"""Stage 4: publication figures 3, 4 and 5 (Random Forest).

Usage (from the repository root):
    python scripts/04_make_figures_3_4_5.py
No model fitting.
Required inputs (in DATA_DIR):
    classification_metrics_v2.csv
    figure4_class_f1_global_v2.csv
    class_f1_mean_v2.csv
    delta_AMI_by_fold_v2.csv

Output: 7 independent PNG figures + 1 Holm-corrected Wilcoxon CSV.
The 58 central-matrix values for Figure 5 are printed in the console only.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy.stats import wilcoxon

# ======================== EDIT ONLY THESE PATHS ========================
# Relative paths are resolved from the repository root.
DATA_DIR = r"data/results_prediction_RF_V2"   # output of stage 3
OUTPUT_DIR = r"data/figures_RF_V2"            # destination of the figures
DPI = 300
# =======================================================================

REPO_ROOT = Path(__file__).resolve().parent.parent if '__file__' in globals() else Path.cwd()
DATA_DIR = Path(DATA_DIR)
OUTPUT_DIR = Path(OUTPUT_DIR)
DATA_DIR = DATA_DIR if DATA_DIR.is_absolute() else REPO_ROOT / DATA_DIR
OUTPUT_DIR = OUTPUT_DIR if OUTPUT_DIR.is_absolute() else REPO_ROOT / OUTPUT_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MONTH_CODES = ('MARCH2023', 'MAY2022', 'JULY2023', 'OCTOBER2023', 'DECEMBRE2022')
MONTHS = ('Mar', 'May', 'Jul', 'Oct', 'Dec')
HAB4 = ('Forest', 'Lake', 'Pond', 'Savannah', 'Wetgrassland')
HAB4_LABELS = ('Forest', 'Lake', 'Pond', 'Savannah', 'Wet grassland')
HAB5 = ('Forest', 'Pond', 'Lake', 'Savannah', 'Wetgrassland')
HAB5_LABELS = ('Forest', 'Pond', 'Lake', 'Sav.', 'Wet gr.')

PURPLE, GOLD, RED = '#AD97C3', '#DDB44A', '#FF3B30'
AUD_SD, COMB_SD = '#71559C', '#B18208'
GRID, INK = '#EAEDEF', '#30383F'

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 12,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.linewidth': .8, 'hatch.linewidth': .85,
})


def csv(name, columns):
    path = DATA_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f'Missing input: {path}')
    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f'{name}: missing columns {sorted(missing)}')
    for col in ('Folder', 'class_name'):
        if col in df:
            df[col] = df[col].astype(str).str.replace('Lagoon', 'Pond', regex=False)
    return df


def save(fig, name):
    path = OUTPUT_DIR / f'{name}.png'
    fig.savefig(path, dpi=DPI, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print('Saved:', path.name)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    result = np.empty_like(adjusted)
    result[order] = np.clip(adjusted, 0, 1)
    return result


def stars(p):
    return '***' if p < .001 else '**' if p < .01 else '*' if p < .05 else 'ns'


# ------------------------------ FIGURE 3 ------------------------------
F3_TASKS = (
    ('Diel_HabitatMonth', 'Diel', 2, 25),
    ('Habitat_MonthDiel', 'Habitat', 5, 10),
    ('Month_HabitatDiel', 'Campaign', 5, 10),
)
F3_BANDS = ('audible', 'ultrasonic', 'large')
F3_COLORS = {'audible': PURPLE, 'ultrasonic': '#5E9A98', 'large': GOLD}
F3_OFFSETS = {'audible': -.25, 'ultrasonic': 0, 'large': .25}


def figure3():
    df = csv('classification_metrics_v2.csv',
             ('algorithm', 'Experiment', 'Folder', 'Band', 'test_day', 'Accuracy', 'F1_macro'))
    df = df[df.Experiment.isin(t[0] for t in F3_TASKS)]
    if set(df.algorithm) != {'RF'} or set(df.Band) != set(F3_BANDS):
        raise ValueError('Figure 3 requires RF results for all three bands.')
    if df.duplicated(['Experiment', 'Folder', 'Band', 'test_day']).any():
        raise ValueError('Duplicate fold records in Figure 3.')
    if not (df.groupby(['Experiment', 'Folder', 'Band']).test_day.nunique() == 3).all():
        raise ValueError('Figure 3 requires three held-out-day folds per condition.')
    scores = df.groupby(['Experiment', 'Folder', 'Band'], as_index=False)[['Accuracy', 'F1_macro']].mean()

    tests = []
    for measure in ('Accuracy', 'F1_macro'):
        for experiment, name, n_classes, n_groups in F3_TASKS:
            sub = scores[scores.Experiment == experiment]
            if sub.Folder.nunique() != n_groups:
                raise ValueError(f'Expected {n_groups} conditions for {name}.')
            wide = sub.pivot(index='Folder', columns='Band', values=measure)
            for ref, comparison in (('audible', 'Audible vs Combined'),
                                    ('ultrasonic', 'Ultrasonic vs Combined')):
                delta = wide.large - wide[ref]
                W, p = wilcoxon(delta.to_numpy(), alternative='two-sided',
                                zero_method='wilcox', correction=False, method='auto')
                tests.append(dict(metric=measure, task=name, comparison=comparison,
                                  n_conditions=n_groups, mean_difference=delta.mean(),
                                  W=W, p_raw=p, Experiment=experiment))
    tests = pd.DataFrame(tests)
    tests['p_holm_12'] = holm(tests.p_raw)
    tests['significance_holm_12'] = tests.p_holm_12.map(stars)
    tests.to_csv(OUTPUT_DIR / 'Figure3_Wilcoxon_Holm_12_tests.csv',
                 index=False, encoding='utf-8-sig')

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    fig.subplots_adjust(left=.075, right=.985, top=.86, bottom=.25, wspace=.20)
    rng = np.random.default_rng(24)
    for ax, metric, title in zip(axes, ('Accuracy', 'F1_macro'),
                                 ('A   Accuracy', 'B   Macro-F1')):
        for i, (experiment, name, k, count) in enumerate(F3_TASKS):
            ax.hlines(1/k, i-.40, i+.40, ls=(0, (4, 3)), lw=1,
                      color='#606A71', zorder=1)
            for band in F3_BANDS:
                values = scores[(scores.Experiment == experiment) &
                                (scores.Band == band)][metric].to_numpy()
                x = i + F3_OFFSETS[band]
                bp = ax.boxplot(values, positions=[x], widths=.18, patch_artist=True,
                                whis=(0, 100), showfliers=False, manage_ticks=False,
                                medianprops={'color': '#24282C', 'lw': 1.2},
                                boxprops={'edgecolor': F3_COLORS[band]},
                                whiskerprops={'color': F3_COLORS[band]},
                                capprops={'color': F3_COLORS[band]})
                bp['boxes'][0].set_facecolor(F3_COLORS[band])
                bp['boxes'][0].set_alpha(.4)
                ax.scatter(x + rng.uniform(-.052, .052, len(values)), values, s=17,
                           c=F3_COLORS[band], edgecolor='white', linewidth=.35, zorder=3)
            ax.text(i, .035, f'n={count}', ha='center', fontsize=9, color='#57626B')
            for x1, x2, y, comp in ((i, i+.25, 1.025, 'Ultrasonic vs Combined'),
                                    (i-.25, i+.25, 1.100, 'Audible vs Combined')):
                label = tests[(tests.metric == metric) & (tests.Experiment == experiment) &
                              (tests.comparison == comp)].significance_holm_12.iloc[0]
                ax.plot([x1, x1, x2, x2], [y, y+.01, y+.01, y],
                        color=INK, lw=1, clip_on=False)
                ax.text((x1+x2)/2, y+.014, label, ha='center', va='bottom',
                        fontsize=10.5, weight='semibold', clip_on=False)
        ax.set_xticks(range(3), [t[1] for t in F3_TASKS], fontsize=11)
        ax.set(xlim=(-.55, 2.55), ylim=(0, 1.20))
        ax.set_yticks(np.arange(0, 1.01, .2))
        ax.set_ylabel('Accuracy' if metric == 'Accuracy' else 'Macro-F1', fontsize=12)
        ax.set_title(title, loc='left', fontsize=13, weight='bold', pad=11)
        ax.grid(axis='y', color=GRID, lw=.7)
        ax.tick_params(length=0)
    handles = [Line2D([0], [0], marker='s', linestyle='', color=F3_COLORS[b], markersize=9,
                      label={'audible': 'Audible', 'ultrasonic': 'Ultrasonic',
                             'large': 'Combined'}[b]) for b in F3_BANDS]
    handles.append(Line2D([0], [0], color='#606A71', lw=1, ls='--',
                          label='Nominal chance (1/K)'))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .06),
               ncol=4, frameon=False, fontsize=10)
    save(fig, 'Figure3_Accuracy_MacroF1')
    print('Holm tests:', 'Figure3_Wilcoxon_Holm_12_tests.csv')


def figure4():
    df = csv('figure4_class_f1_global_v2.csv',
             ('Experiment', 'Band', 'class_name', 'F1_mean', 'F1_std'))
    df = df[df.Experiment == 'MonthHabitatDiel'].copy()
    if len(df) != 150:
        raise ValueError('Figure 4 needs 50 classes × 3 bands.')
    df[['month', 'habitat', 'diel']] = df.class_name.str.split('_', n=2, expand=True)
    if df.duplicated(['month', 'habitat', 'diel', 'Band']).any():
        raise ValueError('Duplicate class scores in Figure 4.')
    wide = df.pivot(index=['month', 'habitat', 'diel'], columns='Band',
                    values=['F1_mean', 'F1_std'])
    wide.columns = [f'{metric}_{band}' for metric, band in wide.columns]
    coords = [(h, m, j*(5*.82+1.40)+i*.82)
              for j, h in enumerate(HAB4) for i, m in enumerate(MONTH_CODES)]
    centers = [np.mean([x for h, m, x in coords if h == hab]) for hab in HAB4]
    fig, axes = plt.subplots(2, 1, figsize=(18.5, 10.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.066, right=.988, top=.85, bottom=.15, hspace=.60)
    for ax, diel, title in zip(axes, ('day', 'night'), ('A  Day', 'B  Night')):
        ax.grid(axis='y', color=GRID, lw=.75)
        ax.tick_params(length=0)
        for hab, month, x in coords:
            v = wide.loc[(month, hab, diel)]
            fused(ax, x, float(v.F1_mean_audible), float(v.F1_mean_large),
                  float(v.F1_std_audible), float(v.F1_std_large), .26)
        for j in range(1, 5):
            ax.axvline(j*(5*.82+1.40)-1.06, color='#F0F3F5', lw=.8)
        ax.set_ylim(-.17, 1.10)
        ax.set_yticks(np.linspace(0, 1, 5))
        ax.set_ylabel('F1 score', fontsize=14)
        ax.set_xticks([x for _, _, x in coords], MONTHS*5, fontsize=12)
        for center, label in zip(centers, HAB4_LABELS):
            ax.text(center, -.22, label, ha='center', va='top',
                    transform=ax.get_xaxis_transform(), fontsize=14,
                    weight='semibold', clip_on=False)
        ax.set_title(title, loc='left', fontsize=16, weight='bold', pad=6)
        ax.set_xlim(-.48, coords[-1][-1]+.48)
    axes[0].tick_params(axis='x', labelbottom=True)
    fig.legend(handles=[
        Patch(facecolor=PURPLE, edgecolor='black', lw=.5, alpha=.78, label='Shared F1 range'),
        Patch(facecolor=GOLD, edgecolor='black', lw=.5, alpha=.80, label='F1 gained with Combined'),
        Patch(facecolor=RED, edgecolor='black', lw=.5, alpha=.18,
              hatch='////', label='F1 lost with Combined'),
        Line2D([0], [0], color=AUD_SD, lw=1.3, label='Audible mean ± SD'),
        Line2D([0], [0], color=COMB_SD, lw=1.3, label='Combined mean ± SD'),
    ], loc='upper center', bbox_to_anchor=(.5, .94), ncol=3, frameon=False, fontsize=11.2)
    fig.suptitle('Class-specific F1 changes after adding ultrasonic frequencies',
                 y=.985, fontsize=18, weight='semibold')
    # save(fig, 'Figure4_Day_Night_F1')
# ------------------------------ FIGURE 5 ------------------------------
F5_EXAMPLES = (
    ('C', 'HabitatMonth_Diel', 'day',
     [f'{h}_{m}' for h in HAB5 for m in MONTH_CODES], list(MONTHS)*5,
     5, list(HAB5_LABELS), 'Figure5_C_Day_25_classes'),
    ('G', 'Habitat_MonthDiel', 'MAY2022_day',
     list(HAB5), list(HAB5_LABELS), None, None, 'Figure5_G_May_Day_5_habitats'),
    ('E', 'Month_HabitatDiel', 'Savannah_day',
     list(MONTH_CODES), list(MONTHS), None, None, 'Figure5_E_Savannah_Day_5_campaigns'),
    ('D', 'HabitatDiel_Month', 'MARCH2023',
     [f'{h}_{d}' for h in HAB5 for d in ('day', 'night')], ['Day', 'Night']*5,
     2, list(HAB5_LABELS), 'Figure5_D_March_10_classes'),
)
F5_TASKS = (
    ('MonthHabitatDiel', '50 combined classes', 'Habitat × campaign × diel', 1),
    ('HabitatDiel_Month', 'Habitat × diel', 'Campaign fixed', 5),
    ('HabitatMonth_Diel', 'Habitat × campaign', 'Diel fixed', 2),
    ('MonthDiel_Habitat', 'Campaign × diel', 'Habitat fixed', 5),
    ('Habitat_MonthDiel', 'Habitat', 'Campaign + diel fixed', 10),
    ('Month_HabitatDiel', 'Campaign', 'Habitat + diel fixed', 10),
    ('Diel_HabitatMonth', 'Diel', 'Habitat + campaign fixed', 25),
)


def figure5_summary(ami):
    if ami.duplicated(['Experiment', 'Folder', 'test_day']).any():
        raise ValueError('Duplicate fold scores in Figure 5.')
    if not np.allclose(ami.Delta_AMI_large_minus_audible,
                       ami.AMI_large-ami.AMI_audible, atol=1e-9, rtol=0):
        raise ValueError('Inconsistent Delta AMI values.')
    points = ami.groupby(['Experiment', 'Folder'], as_index=False).agg(
        value=('Delta_AMI_large_minus_audible', 'mean'),
        folds=('test_day', 'nunique'))
    if len(points) != 58 or not (points.folds == 3).all():
        raise ValueError('Expected 58 conditions evaluated on three test days.')
    fig, ax = plt.subplots(figsize=(15.6, 8))
    rng = np.random.default_rng(24)
    ax.axvline(0, ls='--', color='#7C8387', lw=1.25, zorder=0)
    ylabels = []
    for j, (exp, title, context, n) in enumerate(F5_TASKS):
        vals = points[points.Experiment == exp].sort_values('Folder').value.to_numpy()
        if len(vals) != n:
            raise ValueError(f'Expected {n} conditions in {exp}.')
        ax.scatter(vals, j+rng.uniform(-.15, .15, n), s=59,
                   c=np.where(vals >= 0, '#29B7AC', '#FF8991'),
                   alpha=.91, edgecolors='white', linewidths=.35, zorder=3)
        ax.scatter([vals.mean()], [j], marker='D', s=130, color=GOLD,
                   edgecolors='#494135', linewidths=.9, zorder=6)
        if n > 1:
            ax.vlines(np.median(vals), j-.23, j+.23, color='#202020', lw=1.5, zorder=4)
        ax.text(1.025, j, f'n={n}', transform=ax.get_yaxis_transform(),
                fontsize=12, color='#646464', ha='left', va='center', clip_on=False)
        ylabels.append(f'{title}\n({context})')
    ax.set_yticks(range(7), ylabels, fontsize=12.5)
    ax.set_ylim(6.54, -.58)
    ax.set_xlim(min(-.17, points.value.min()-.02), max(.24, points.value.max()+.015))
    ax.set_xticks([-.1, 0, .1, .2])
    ax.tick_params(axis='x', labelsize=17)
    ax.tick_params(axis='y', length=0, pad=10)
    ax.grid(axis='x', color=GRID, lw=.95)
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('ΔAMI = AMI(combined) − AMI(audible)', fontsize=15, labelpad=12)
    ax.set_title('Incremental predictive contribution of ultrasound across ecological tasks',
                 fontsize=17, weight='semibold', loc='left', pad=19)
    ax.legend(handles=[
        Line2D([0], [0], marker='o', ls='', color='#29B7AC',
               markersize=7.5, label='Condition mean (3 test days)'),
        Line2D([0], [0], marker='D', ls='', color=GOLD,
               markeredgecolor='#494135', markersize=8, label='Mean across conditions'),
        Line2D([0], [0], color='#202020', lw=1.5, label='Median across conditions'),
    ], loc='upper center', bbox_to_anchor=(.48, -.16), ncol=3,
        frameon=False, fontsize=11.5)
    fig.subplots_adjust(left=.30, right=.895, top=.87, bottom=.23)
    save(fig, 'Figure5_Delta_AMI_7_tasks')
    return {(r.Experiment, r.Folder): r.value*100 for r in points.itertuples(index=False)}


def figure5_example(f1, ami, spec):
    key, experiment, folder, classes, labels, group_n, group_labels, filename = spec
    sel = f1[(f1.Experiment == experiment) & (f1.Folder == folder) &
             f1.Band.isin(('audible', 'large'))]
    if sel.duplicated(['Band', 'class_name']).any():
        raise ValueError(f'Duplicate class data in Figure 5 block {key}.')
    for band in ('audible', 'large'):
        if set(sel[sel.Band == band].class_name) != set(classes):
            raise ValueError(f'Missing/extra classes in block {key} / {band}.')
    wide = sel.pivot(index='class_name', columns='Band', values=['F1_mean', 'F1_std'])
    wide.columns = [f'{m}_{b}' for m, b in wide.columns]
    wide = wide.loc[classes]
    matching = ami[(ami.Experiment == experiment) & (ami.Folder == folder)]
    if len(matching) != 3 or matching.test_day.nunique() != 3:
        raise ValueError(f'Expected three folds in Figure 5 block {key}.')
    if not np.isclose(wide.F1_mean_audible.mean(), matching.F1_macro_audible.mean(), atol=5e-5):
        raise ValueError(f'Audible macro-F1 mismatch in Figure 5 block {key}.')
    if not np.isclose(wide.F1_mean_large.mean(), matching.F1_macro_large.mean(), atol=5e-5):
        raise ValueError(f'Combined macro-F1 mismatch in Figure 5 block {key}.')
    delta = 100 * matching.Delta_AMI_large_minus_audible.mean()

    if group_n is None:
        xs, pad = np.arange(len(classes), dtype=float)*1.25, .65
    else:
        step, gap, pad = (1.00, 1.12, .70) if group_n == 5 else (1.13, 1.12, .65)
        xs = np.array([i*step+(i//group_n)*gap for i in range(len(classes))], float)
    xlim = (xs[0]-pad, xs[-1]+pad)
    axis_width = (xlim[1]-xlim[0])*.87  # same physical bar width in every panel
    left, right, bottom, height, top = 1.15, .25, 1.65, 3.65, .85
    fig = plt.figure(figsize=(left+axis_width+right, bottom+height+top))
    ax = fig.add_axes([left/fig.get_figwidth(), bottom/fig.get_figheight(),
                       axis_width/fig.get_figwidth(), height/fig.get_figheight()])
    ax.grid(axis='y', color=GRID, lw=.8)
    ax.tick_params(length=0, pad=6)
    for x, (_, row) in zip(xs, wide.iterrows()):
        fused(ax, x, row.F1_mean_audible, row.F1_mean_large,
              row.F1_std_audible, row.F1_std_large, .29)
    ax.set_xlim(*xlim)
    ax.set_ylim(-.06, 1.16)
    ax.set_yticks((0, .25, .5, .75, 1))
    ax.tick_params(axis='y', labelsize=19)
    ax.set_ylabel('Class-specific F1', fontsize=24)
    ax.set_xticks(xs, labels, fontsize=19)
    if group_n is not None:
        for j, label in enumerate(group_labels):
            xx = xs[j*group_n:(j+1)*group_n]
            ax.text(np.mean(xx), -.23, label, transform=ax.get_xaxis_transform(),
                    fontsize=21, weight='semibold', ha='center', va='top', clip_on=False,
                    color=INK)
            ax.plot([xx[0]-.23, xx[-1]+.23], [-.12, -.12],
                    transform=ax.get_xaxis_transform(), color='#BFC6CD', lw=.9,
                    clip_on=False)
            if j:
                ax.axvline((xs[j*group_n-1]+xs[j*group_n])/2,
                           color='#EDF0F3', lw=.75)
    ax.text(1, 1.015, f'Block {key}: 100 × ΔAMI = {delta:+.1f}',
            transform=ax.transAxes, ha='right', va='bottom',
            fontsize=21, weight='semibold', color=INK)
    save(fig, filename)


def print_central_matrix(gains):
    """Print all seven blocks (58 values) to the console. No file is written."""
    def get(exp, folder):
        key = exp, folder
        if key not in gains:
            raise ValueError(f'Missing Figure 5 central-matrix condition: {key}')
        return gains[key]

    hab_names = dict(zip(HAB5, ('Forest', 'Pond', 'Lake', 'Savannah', 'Wet grassland')))
    month_names = dict(zip(MONTH_CODES, MONTHS))
    print('\nFIGURE 5 — CENTRAL MATRIX (100 × ΔAMI; mean across 3 held-out-day folds)')
    print('This quantity is not a percentage or conditional mutual information.\n')
    print('A — 50 combined classes:', f'{get("MonthHabitatDiel", "All"):+.1f}\n')
    print('B — Campaign × diel; habitat fixed:')
    for h in HAB5:
        print(f'  {hab_names[h]:17s} {get("MonthDiel_Habitat", h):+6.1f}')
    print('\nC — Habitat × campaign; diel fixed:')
    for d in ('day', 'night'):
        print(f'  {d.capitalize():17s} {get("HabitatMonth_Diel", d):+6.1f}')
    print('\nD — Habitat × diel; campaign fixed:')
    for m in MONTH_CODES:
        print(f'  {month_names[m]:17s} {get("HabitatDiel_Month", m):+6.1f}')
    print('\nE — Campaign; habitat + diel fixed:')
    print(f'  {"Habitat":17s} {"Day":>7s} {"Night":>7s}')
    for h in HAB5:
        print(f'  {hab_names[h]:17s} ' + ' '.join(
            f'{get("Month_HabitatDiel", f"{h}_{d}"):+7.1f}' for d in ('day', 'night')))
    print('\nF — Diel; habitat + campaign fixed:')
    print('  '+f'{"Habitat":17s}'+' '.join(f'{m:>7s}' for m in MONTHS))
    for h in HAB5:
        print(f'  {hab_names[h]:17s}' + ' '.join(
            f'{get("Diel_HabitatMonth", f"{h}_{m}"):+7.1f}' for m in MONTH_CODES))
    print('\nG — Habitat; campaign + diel fixed:')
    print('  '+f'{"Period":17s}'+' '.join(f'{m:>7s}' for m in MONTHS))
    for d in ('day', 'night'):
        print(f'  {d.capitalize():17s}' + ' '.join(
            f'{get("Habitat_MonthDiel", f"{m}_{d}"):+7.1f}' for m in MONTH_CODES))
    print()


def figure5():
    f1 = csv('class_f1_mean_v2.csv',
             ('Experiment', 'Folder', 'Band', 'class_name', 'F1_mean', 'F1_std'))
    ami = csv('delta_AMI_by_fold_v2.csv',
              ('Experiment', 'Folder', 'test_day', 'AMI_audible', 'AMI_large',
               'Delta_AMI_large_minus_audible', 'F1_macro_audible', 'F1_macro_large'))
    gains = figure5_summary(ami)
    for spec in F5_EXAMPLES:
        figure5_example(f1, ami, spec)
    print_central_matrix(gains)


if __name__ == '__main__':
    print('Data:', DATA_DIR)
    print('Output:', OUTPUT_DIR)
    figure3()
    figure4()
    figure5()
    print('Done — seven PNG files and one Holm-test CSV.')
