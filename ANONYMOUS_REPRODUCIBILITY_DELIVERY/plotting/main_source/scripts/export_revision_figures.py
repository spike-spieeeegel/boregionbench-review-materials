"""Draw protocol-matched main figures and regional/cell calibration grids."""
import hashlib
import json
import math
import pathlib
import string

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment

R = pathlib.Path(__file__).resolve().parents[2]
DATA = R / 'figure_content'
FIG = R / 'main_source/figures'
SUP = R / 'supplement_source/figures'
QA = R / 'records/figure_qa'
T95 = 2.093024054408263
REGIONS = ['Africa', 'Alaska', 'Malaysia', 'Middle East (a)', 'Middle East (b)',
           'North Sea', 'Pakistan', 'United Arab Emirates']
POINT = ['Direct HGB', 'Standing residual HGB', 'Glaso residual HGB', 'Formula-mean residual HGB']
PSTYLE = {
    'Direct HGB': ('#4d4d4d', 'o', 'white'),
    'Standing residual HGB': ('#3b6ea8', 'o', '#3b6ea8'),
    'Glaso residual HGB': ('#d98c2b', '^', '#d98c2b'),
    'Formula-mean residual HGB': ('#3a8f5a', 'D', '#3a8f5a'),
}
INTERVAL = ['Global split conformal', 'Local-support adaptive', 'Normalized conformal', 'Region-balanced conformal', 'CQR']
ISTYLE = {
    'Global split conformal': ('#4d4d4d', 'o', '-', 'Global'),
    'Local-support adaptive': ('#8b6bb1', 's', '-.', 'Local-support-adaptive'),
    'Normalized conformal': ('#1b9e9a', '^', '--', 'Normalized'),
    'Region-balanced conformal': ('#b94e48', 'D', '-', 'Region-balanced'),
    'CQR': ('#3a8f5a', 'P', '-', 'CQR'),
}
PHYSICAL = ['Global spread/OOD', 'API shrinkage', 'Temperature shrinkage']
PHSTYLE = {'Global spread/OOD': ('#4c78a8', 'o', 'Global / Joint'),
           'API shrinkage': ('#f58518', 's', 'API shrinkage'),
           'Temperature shrinkage': ('#54a24b', '^', 'Temperature shrinkage')}


def ci(values):
    x = np.asarray(values, dtype=float)
    assert len(x) == 20 and np.isfinite(x).all()
    return T95 * x.std(ddof=1) / math.sqrt(20)


def label(ax, value):
    ax.annotate('(' + value + ')', (0, 1), xycoords='axes fraction', xytext=(-22, 8),
                textcoords='offset points', fontsize=10, weight='bold', annotation_clip=False)


def save(fig, stem, axes, ids, row_groups=None, exemptions=None):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig, axes=axes, panel_ids=ids,
        row_groups=row_groups, exemptions=exemptions or [],
        json_out=QA / (stem.name + '_alignment.json'), strict=True)
    fig.savefig(stem.with_suffix('.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(stem.with_suffix('.svg'))
    fig.savefig(stem.with_suffix('.png'), dpi=600)
    plt.close(fig)


def fig3():
    split = pd.read_csv(DATA / 'Figure3_SPLIT_MAIN_DATA.csv')
    split = split[(split.aggregation == 'pooled') & split.method.isin(POINT)]
    assert not split.duplicated(['split_seed', 'method']).any()
    wide = split.pivot(index='split_seed', columns='method', values='mae')
    assert wide.shape == (20, 4) and wide.notna().all().all()
    reg = pd.read_csv(DATA / 'Figure3_REGION_MAIN_DATA.csv')
    reg = reg[reg.method.isin(POINT)]
    assert not reg.duplicated(['split_seed', 'region', 'method']).any()
    assert reg.groupby(['region', 'method']).size().eq(20).all()
    figure = plt.figure(figsize=(7.2, 4.85))
    grid = figure.add_gridspec(1, 2, left=.155, right=.985, bottom=.16, top=.865,
                             width_ratios=[1., 1.35], wspace=.69)
    a, b = [figure.add_subplot(grid[0, j]) for j in range(2)]
    a.set_facecolor('none')
    paired = []
    for y, method in zip([2, 1, 0], POINT[1:]):
        color, marker, face = PSTYLE[method]
        delta = wide['Direct HGB'] - wide[method]
        relative = 100 * delta / wide['Direct HGB']
        assert delta.max() < .029, 'Keep annotations separate from every seed point'
        a.scatter(delta, y + np.linspace(-.18, .18, 20), s=17, color=color,
                  marker=marker, alpha=.45, edgecolors=color, linewidths=.45, zorder=2)
        a.errorbar(delta.mean(), y, xerr=ci(delta), fmt=marker, color=color,
                   mfc=face, mec='black', mew=.9, ms=8, capsize=3.2, lw=1.7, elinewidth=1.7, zorder=4)
        a.text(.0301, y, f'{int((delta > 1e-12).sum())}/20 splits\n{relative.mean():.1f}% lower MAE',
               ha='left', va='center', fontsize=8)
        paired.extend([{'split_seed': int(seed), 'method': method, 'delta_mae': float(value),
                        'relative_mae_reduction_percent': float(relative.loc[seed])} for seed, value in delta.items()])
    a.axvline(0, color='black', lw=.8, ls='--')
    a.set_yticks([2, 1, 0], ['Standing\nresidual', 'Glaso\nresidual', 'Formula-mean\nresidual'])
    a.set_xlim(-.001, .043)
    a.set_ylim(-.5, 2.5)
    a.set_xticks([0, .01, .02, .03, .04])
    a.set_xlabel(r'$\Delta$MAE = MAE$_{\rm Direct}$ - MAE$_{\rm Residual}$' + '\n' + r'$B_o$ (rb/STB)', fontsize=8.5)
    offsets = [-.24, -.08, .08, .24]
    ymax = np.arange(8)[::-1]
    plot = []
    for offset, method in zip(offsets, POINT):
        color, marker, face = PSTYLE[method]
        means, cis = [], []
        for region in REGIONS:
            x = reg[(reg.region == region) & (reg.method == method)]
            means.append(x.mae.mean())
            cis.append(ci(x.mae))
            plot.append({'region': region, 'method': method, 'n_records': int(x.rows.iloc[0]),
                         'mean_mae': means[-1], 't95_halfwidth': cis[-1], 'splits': len(x)})
        b.errorbar(means, ymax + offset, xerr=cis, fmt=marker, color=color, mfc=face,
                   mec=color, ms=5.6, capsize=2.5, lw=1, elinewidth=.9)
    names = [f'{region}\n(n={int(reg[reg.region == region].rows.iloc[0])})' for region in REGIONS]
    b.set_yticks(ymax, names)
    b.set_ylim(-.65, 7.65)
    assert max(x['mean_mae'] + x['t95_halfwidth'] for x in plot) < .105
    b.set_xlim(0, .105)
    b.set_xlabel('Mean MAE across 20 repeated LORO splits\n' + r'$B_o$ (rb/STB)', fontsize=8.5)
    handles = [Line2D([], [], color=PSTYLE[m][0], marker=PSTYLE[m][1], mfc=PSTYLE[m][2],
                      mec=PSTYLE[m][0], ls='none', label=m, ms=6) for m in POINT]
    figure.legend(handles=handles, ncol=2, loc='upper center', bbox_to_anchor=(.60, .995), fontsize=8)
    for x in [.01, .02]:
        a.axvline(x, color='#d0d0d0', lw=.5, zorder=0)
    for ax, letter in [(a, 'a'), (b, 'b')]:
        if ax is b:
            ax.grid(axis='x', color='#d0d0d0', lw=.5)
        label(ax, letter)
    pd.DataFrame(paired).to_csv(DATA / 'Figure3a_EXPORTED_PAIRED.csv', index=False)
    pd.DataFrame(plot).to_csv(DATA / 'Figure3b_EXPORTED_REGIONAL.csv', index=False)
    save(figure, FIG / 'Figure3_ExactSeparated_FIXED', [a, b], ['a', 'b'],
         row_groups=[{'id': 'row', 'panels': ['a', 'b']}],
         exemptions=[{'panels': ['a', 'b'], 'checks': ['panel-width'],
                      'reason': 'Paired differences and the eight-region comparison retain their distinct widths.'}])


def fig4():
    data = pd.read_csv(DATA / 'Figure4_SPLIT_MAIN_DATA.csv')
    assert set(data.protocol) == {'purged_exact_v1'}
    assert not data.duplicated(['nominal', 'method', 'split_seed']).any()
    rows = []
    for (nominal, method), x in data.groupby(['nominal', 'method']):
        assert len(x) == 20
        row = {'nominal': nominal, 'method': method, 'splits': len(x)}
        for col in ['region_equal_coverage', 'worst_region_coverage', 'region_equal_width', 'region_equal_interval_score']:
            row[col] = x[col].mean()
            row[col + '_ci95'] = ci(x[col])
        rows.append(row)
    plot = pd.DataFrame(rows)
    assert len(plot) == 20
    figure = plt.figure(figsize=(7.2, 5.8))
    grid = figure.add_gridspec(2, 2, left=.115, right=.975, bottom=.11, top=.86,
                             hspace=.62, wspace=.39, height_ratios=[1, 1.05])
    a, b, c = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[1, :])
    handles = []
    for method in INTERVAL:
        color, marker, style, name = ISTYLE[method]
        sub = plot[plot.method == method].sort_values('nominal')
        handles.append(Line2D([], [], color=color, marker=marker, ls=style, label=name, ms=5.5, lw=1.2))
        for ax, col in [(a, 'region_equal_coverage'), (b, 'worst_region_coverage')]:
            ax.errorbar(sub.nominal, sub[col], yerr=sub[col + '_ci95'], color=color,
                        marker=marker, ls=style, mfc=color, mec=color, ms=5, lw=1.15,
                        elinewidth=.8, capsize=2.2)
    for ax, ylabel, low in [(a, 'Region-equal empirical coverage', .61),
                            (b, 'Worst-region empirical coverage', .34)]:
        ax.plot([.79, .96], [.79, .96], color='black', ls='--', lw=.75)
        ax.set(xlim=(.79, .96), ylim=(low, .98), xticks=[.8, .85, .9, .95],
               xlabel='Nominal coverage', ylabel=ylabel)
    callouts = {'Global split conformal': (.128, .580, 'left'),
                'Local-support adaptive': (.183, .622, 'center'),
                'Normalized conformal': (.211, .516, 'left'),
                'Region-balanced conformal': (.281, .665, 'center'),
                'CQR': (.412, .742, 'right')}
    for row in plot[np.isclose(plot.nominal, .9)].itertuples():
        color, marker, style, name = ISTYLE[row.method]
        c.scatter(row.region_equal_width, row.worst_region_coverage, s=58, marker=marker,
                  facecolor=color, edgecolor=color, lw=1, zorder=3)
        x, y, align = callouts[row.method]
        display = 'Local-support-\nadaptive' if row.method == 'Local-support adaptive' else name
        c.annotate(display + f'\nIS = {row.region_equal_interval_score:.3f}',
                   (row.region_equal_width, row.worst_region_coverage), xytext=(x, y),
                   ha=align, va='center', fontsize=8,
                   bbox={'facecolor': 'white', 'edgecolor': 'none', 'alpha': .93, 'pad': 1.2},
                   arrowprops={'arrowstyle': '-', 'lw': .55, 'color': '#666666', 'shrinkA': 2, 'shrinkB': 4})
    c.set(xlim=(.12, .42), ylim=(.49, .765),
          xlabel=r'Mean interval width at nominal 0.90, $B_o$ (rb/STB)',
          ylabel='Worst-region empirical coverage\nat nominal 0.90')
    figure.legend(handles=handles, ncol=3, loc='upper center', bbox_to_anchor=(.55, .995), fontsize=8)
    for ax, letter in [(a, 'a'), (b, 'b'), (c, 'c')]:
        if ax is not c:
            ax.grid(color='#d0d0d0', lw=.5)
        label(ax, letter)
    plot.to_csv(DATA / 'Figure4_EXPORTED_MAIN_SUMMARY.csv', index=False)
    save(figure, FIG / 'Figure4_ExactSeparated_RegionalReliability', [a, b, c], ['a', 'b', 'c'],
         row_groups=[{'id': 'top', 'panels': ['a', 'b']}])


def calibration_grids():
    regional = pd.read_csv(DATA / 'Figure4_REGIONAL_MAIN_DATA.csv')
    physical = pd.read_csv(R / 'physical_multilevel/PHYSICAL_DEFAULT_MULTI_NOMINAL_BY_CELL.csv')
    assert len(regional) == 160 and len(physical) == 128
    cells = ['Heavy/Cool', 'Heavy/Warm', 'Medium/Cool', 'Medium/Warm', 'Medium/Hot', 'Light/Cool', 'Light/Warm', 'Light/Hot']
    for kind, categories, source, stem in [('region', REGIONS, regional, 'FigureS4_RegionalCalibration'),
                                           ('cell', cells, physical, 'FigureS5_PhysicalCalibration')]:
        figure, axs = plt.subplots(2, 4, figsize=(7.5, 4.95), sharex=True, sharey=True)
        figure.subplots_adjust(left=.085, right=.98, bottom=.13, top=.82, hspace=.40, wspace=.27)
        handles = []
        methods = INTERVAL if kind == 'region' else PHYSICAL
        for ax, letter, category in zip(axs.flat, string.ascii_lowercase, categories):
            part = source[source[kind] == category]
            for method in methods:
                x = part[part.method == method].sort_values('nominal')
                assert len(x) == 4 and x.nominal.is_unique
                if kind == 'region':
                    color, marker, style, display = ISTYLE[method]
                    y = x.coverage_mean
                else:
                    color, marker, display = PHSTYLE[method]
                    style, y = '-', x.coverage
                ax.plot(x.nominal, y, color=color, marker=marker, ls=style, lw=1.15, ms=4.3, mec=color)
                if letter == 'a':
                    handles.append(Line2D([], [], color=color, marker=marker, ls=style, lw=1.15, ms=4.3, label=display))
            ax.plot([.8, .95], [.8, .95], ls='--', color='#333333', lw=.7)
            n = int(part.target_records_per_split.iloc[0]) if kind == 'region' else int(part.rows.iloc[0])
            display_category = 'United Arab\nEmirates' if category == 'United Arab Emirates' else category
            ax.set_title(f'{display_category} (n={n})', fontsize=8, pad=10)
            ax.set(xlim=(.79, .96), ylim=(0, 1.035), xticks=[.8, .85, .9, .95], yticks=[0, .25, .5, .75, 1.])
            ax.tick_params(labelsize=7)
            ax.grid(color='#dddddd', lw=.45)
            ax.annotate('(' + letter + ')', (0, 1), xycoords='axes fraction', xytext=(-13, 9),
                        textcoords='offset points', weight='bold', fontsize=8)
        for ax in axs[1]:
            ax.set_xlabel('Nominal coverage', fontsize=8)
        for ax in axs[:, 0]:
            ax.set_ylabel('Empirical coverage', fontsize=8)
        figure.legend(handles=handles, loc='upper center', bbox_to_anchor=(.53, .99),
                      ncol=3 if kind == 'region' else 3, fontsize=8)
        ids = list(string.ascii_lowercase[:8])
        save(figure, SUP / stem, list(axs.flat), ids,
             row_groups=[{'id': 'first', 'panels': ids[:4]}, {'id': 'second', 'panels': ids[4:]}])


def main():
    FIG.mkdir(exist_ok=True)
    SUP.mkdir(exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['DejaVu Sans'], 'font.size': 8.5, 'axes.labelsize': 9,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .8,
        'legend.frameon': False, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})
    fig3()
    fig4()
    calibration_grids()
    hashes = {p.relative_to(R).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest().upper()
              for folder in [FIG, SUP] for p in folder.glob('*ExactSeparated*.pdf')}
    (QA / 'EXPORTS.json').write_text(json.dumps(hashes, indent=2), encoding='utf-8')
    print('MAIN_3_4_AND_CALIBRATION_GRIDS_EXPORTED')


if __name__ == '__main__':
    main()
