"""Figures and summary tables of the allocation paper, from the
analysis CSVs (analyze_alloc.py) and the per-epoch dev logs of the runs.

  fig_protocol.pdf signer and template roles in one partition, with training eligibility, four test cells, the pool
                   test set (make_pool_eval.py) and development data in a matrix. A separate strip shows the training
                   templates of 800x2 / 400x4 / 229x7, with pool prefixes drawn to scale (no data read)
  fig_cells.pdf    test WER per familiarity cell against signers per template (M2, M4, M7; random template order),
                   both outputs; small markers = runs (partition x seed), line = mean
  fig_mixtures.pdf expected WER of the unseen signers for test sets that mix template groups: (a) seen-evaluation
                   and unseen templates, from the cell means of runs.csv, BiLSTM for M2, M4 and M7 (thick lines) and
                   Conv1D for M2 and M4 (thin lines); (b) templates that M2 and M4 both trained on and templates that
                   only M2 trained on (pool test set, means of the six run WERs in pool_mixtures.csv of score_pool.py),
                   both outputs for M2 and M4; vertical dotted lines = BiLSTM break-even shares
  fig_curves.pdf   dev WER per epoch of the 30 main-grid N=1600 runs (not the '-local' diagnostics and '-long'
                   sensitivity runs), per allocation and output; runs with high Conv1D WER
                   are drawn in colour (descriptive post-hoc criterion: Conv1D WER > 45 on the
                   seen-signer x seen-template test cell)
  cells_mean.csv   mean / min / max WER and iv_acc per output, allocation and cell

usage: python scripts/paper_figures.py [--analysis work_dir/alloc/analysis] [--out work_dir/alloc/figures]
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import pandas as pd  # noqa: E402

CELLS = ['seenS_seenT', 'seenS_unseenT', 'unseenS_seenT', 'unseenS_unseenT']
CELL_TITLES = {'seenS_seenT': 'seen signer,\nseen template', 'seenS_unseenT': 'seen signer,\nunseen template',
               'unseenS_seenT': 'unseen signer,\nseen template', 'unseenS_unseenT': 'unseen signer,\nunseen template'}
# figures are drawn at their printed width, the 31pc (13.1 cm) single-column text block of sn-jnl, so the font
# sizes below are the printed sizes
# Springer Nature asks for Arial/Helvetica-like lettering of 8-12 pt and embedded fonts: Liberation Sans is metrically
# compatible with Arial, and TrueType embedding (fonttype 42) avoids Type 3 fonts
plt.rcParams.update({'font.size': 8, 'axes.labelsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'legend.fontsize': 8, 'font.family': 'sans-serif',
                     'font.sans-serif': ['Liberation Sans', 'Arial', 'Helvetica', 'DejaVu Sans'],
                     'mathtext.fontset': 'custom', 'mathtext.rm': 'Liberation Sans',
                     'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
                     'pdf.fonttype': 42, 'ps.fonttype': 42})
PLAIN = {'N1600_M2': 2, 'N1600_M4': 4, 'N1600_M7': 7}
HEAD_STYLE = {'BiLSTM': dict(color='#1f4e79', marker='o'), 'Conv1D': dict(color='#c55a11', marker='s')}
POOR_CONV_THRESHOLD = 45.0
DEV_LINE = re.compile(r'Epoch (\d+), dev Conv1D WER:\s*([\d.]+)%, BiLSTM WER:\s*([\d.]+)%')


def load_runs(analysis):
    r = pd.read_csv(os.path.join(analysis, 'runs.csv'))
    return r[r.variant.isna()]


def cells_mean(r, out):
    t = (r.groupby(['head', 'alloc', 'cell'])[['WER', 'iv_acc']].agg(['mean', 'min', 'max', 'count']).round(2))
    t.columns = ['_'.join(c) for c in t.columns]
    t.to_csv(os.path.join(out, 'cells_mean.csv'))


def fig_protocol(out):
    # columns: template roles, rows: signer roles (top to bottom); widths and heights are not to scale
    cols = [('$T_E$: 100\nseen-evaluation\ntemplates', 1.15), ('pool: 750 templates\nin a fixed random order $\\pi$', 2.3),
            ('$T_U$: 100\nunseen test\ntemplates', 1.15), ('50 unseen\ndevelopment\ntemplates', 1.0)]
    rows = [('7 training signers\n(other than $S_E$)', 1.0), ('2 seen-evaluation\nsigners ($S_E$)', 1.0),
            ('3 unseen signers\n($S_U$)', 1.0), ('1 development\nsigner', 0.7)]
    x0 = [sum(w for _, w in cols[:i]) for i in range(len(cols))]
    y0 = [-sum(h for _, h in rows[:j + 1]) for j in range(len(rows))]
    TRAIN, TEST, EXTRA, DEV, NONE = '#cfe2f3', '#f8cbad', '#fbe5d6', '#d9ead3', '#f2f2f2'
    blocks = {(0, 0): (TRAIN, 'eligible\nfor training'), (2, 1): (EXTRA, 'pool test, $S_U$ × pool (2,250)'),
              (1, 0): (TEST, '$S_ET_E$ test\n(200)'), (1, 2): (TEST, '$S_ET_U$ test\n(200)'),
              (2, 0): (TEST, '$S_UT_E$ test\n(300)'), (2, 2): (TEST, '$S_UT_U$ test\n(300)'),
              (3, 0): (DEV, 'dev. (50),\nhalf of $T_E$'), (3, 3): (DEV, 'dev. (50)')}
    fig, ax = plt.subplots(figsize=(5.1, 3.45))
    for j, (_, h) in enumerate(rows):
        for i, (_, w) in enumerate(cols):
            if i == 1 and j < 2:
                continue  # the pool's training block spans both training-signer rows, drawn below
            colour, text = blocks.get((j, i), (NONE, ''))
            ax.add_patch(Rectangle((x0[i], y0[j]), w, h, facecolor=colour, edgecolor='white', lw=1.5))
            if text:
                ax.text(x0[i] + w / 2, y0[j] + h / 2, text, ha='center', va='center', fontsize=8)
    w = cols[1][1]
    ax.add_patch(Rectangle((x0[1], y0[1]), w, -y0[1], facecolor=TRAIN, edgecolor='white', lw=1.5))
    ax.text(x0[1] + w / 2, y0[1] / 2, 'eligible for training\n(all 9 training signers)', ha='center', va='center',
            fontsize=8)

    # Separate strip aligned with the template columns. Each row shows T_E and a scaled pool prefix.
    strip_top = y0[-1] - 0.28
    ax.text(-1.32, strip_top, 'Training templates of each allocation', va='top', fontsize=8, fontweight='bold')
    allocations = [('800×2', 700, ''), ('400×4', 300, ''), ('229×7', 129, ' (3 with 6 signers)')]
    for k, (name, n, note) in enumerate(allocations):
        y = strip_top - 0.52 - 0.45 * k
        ax.text(-0.08, y, name, ha='right', va='center', fontsize=8)
        ax.add_patch(Rectangle((x0[0], y - 0.18), cols[0][1], 0.36, facecolor='#5794ca', lw=0))
        ax.text(x0[0] + cols[0][1] / 2, y, '$T_E$', ha='center', va='center', fontsize=8)
        prefix_width = (w - 0.05) * n / 750
        ax.add_patch(Rectangle((x0[1], y - 0.18), prefix_width, 0.36, facecolor='#6fa8dc', lw=0))
        ax.text(x0[1] + prefix_width + 0.08, y, f'+ first {n} of $\\pi$ = {100 + n} templates{note}',
                va='center', fontsize=8)
    for i, (label, w) in enumerate(cols):
        ax.text(x0[i] + w / 2, 0.06, label, ha='center', va='bottom', fontsize=8)
    for j, (label, h) in enumerate(rows):
        ax.text(-0.08, y0[j] + h / 2, label, ha='right', va='center', fontsize=8)
    ax.set_xlim(-1.4, sum(w for _, w in cols) + 0.02)
    ax.set_ylim(strip_top - 1.74, 0.82)
    ax.axis('off')
    fig.tight_layout(pad=0.1)
    fig.savefig(os.path.join(out, 'fig_protocol.pdf'))
    plt.close(fig)


def fig_cells(r, out):
    fig, axes = plt.subplots(2, 2, figsize=(5.1, 4.2), sharex=True, sharey=True)
    for ax, cell in zip(axes.flat, CELLS):
        for head, style in HEAD_STYLE.items():
            d = r[(r['head'] == head) & (r.cell == cell) & r.alloc.isin(PLAIN)].copy()
            d['M'] = d.alloc.map(PLAIN)
            ax.scatter(d.M + (-0.12 if head == 'BiLSTM' else 0.12), d.WER, s=10, alpha=0.45,
                       color=style['color'], marker=style['marker'], linewidths=0)
            m = d.groupby('M').WER.mean()
            ax.plot(m.index, m.values, color=style['color'], marker=style['marker'], ms=5, lw=1.6, label=head)
        ax.set_title(CELL_TITLES[cell].replace('\n', ' '), fontsize=8)
        ax.set_xticks([2, 4, 7])
        ax.set_xticklabels(['800×2', '400×4', '229×7'], fontsize=8)
        ax.grid(alpha=0.3, lw=0.5)
    for ax in axes[:, 0]:
        ax.set_ylabel('test WER (%)')
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.supxlabel('templates × signers per template (N = 1600 videos)', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_cells.pdf'))
    plt.close(fig)


ALLOC_STYLE = {'N1600_M2': dict(color='#1f4e79', ls='-', label='800×2'),
               'N1600_M4': dict(color='#2e7d32', ls='--', label='400×4'),
               'N1600_M7': dict(color='#7f7f7f', ls=':', label='229×7')}


def fig_mixtures(r, analysis, out):
    import numpy as np
    x = np.linspace(0, 1, 101)
    w = r[r['head'] == 'BiLSTM'].groupby(['alloc', 'cell']).WER.mean()
    wc = r[r['head'] == 'Conv1D'].groupby(['alloc', 'cell']).WER.mean()
    mix = pd.read_csv(os.path.join(analysis, 'pool_mixtures.csv'))
    sel = (mix.pair == 'N1600_M2->N1600_M4') & (mix.subset == 'all') & (mix.part == 'all')
    m = mix[sel & (mix['head'] == 'BiLSTM')].iloc[0]
    mc = mix[sel & (mix['head'] == 'Conv1D')].iloc[0]
    thin = dict(lw=0.8, alpha=0.75)  # Conv1D output: same colour and dash pattern per allocation, thinner line
    fig, axes = plt.subplots(1, 2, figsize=(5.1, 2.3), sharey=True)
    for a, st in ALLOC_STYLE.items():
        axes[0].plot(x, x * w[a, 'unseenS_seenT'] + (1 - x) * w[a, 'unseenS_unseenT'], lw=1.4, **st)
    for a in ['N1600_M2', 'N1600_M4']:
        st = {k: v for k, v in ALLOC_STYLE[a].items() if k != 'label'}
        axes[0].plot(x, x * wc[a, 'unseenS_seenT'] + (1 - x) * wc[a, 'unseenS_unseenT'], **thin, **st)
    g, l = w['N1600_M2', 'unseenS_seenT'] - w['N1600_M4', 'unseenS_seenT'], \
        w['N1600_M4', 'unseenS_unseenT'] - w['N1600_M2', 'unseenS_unseenT']
    p_star = l / (l + g)
    for a, (both, only) in {'N1600_M2': (m.both_A, m.onlyA_A), 'N1600_M4': (m.both_B, m.onlyA_B)}.items():
        axes[1].plot(x, (1 - x) * both + x * only, lw=1.4, **ALLOC_STYLE[a])
    for a, (both, only) in {'N1600_M2': (mc.both_A, mc.onlyA_A), 'N1600_M4': (mc.both_B, mc.onlyA_B)}.items():
        st = {k: v for k, v in ALLOC_STYLE[a].items() if k != 'label'}
        axes[1].plot(x, (1 - x) * both + x * only, **thin, **st)
    q_star = float(m.q_O_star)
    for ax, s, name in [(axes[0], p_star, '$p^*$'), (axes[1], q_star, '$q_O^*$')]:
        ax.axvline(s, color='black', lw=0.7, ls=(0, (1, 2)))
        ax.text(s + 0.02, 97, f'{name} = {s:.2f}', fontsize=8, va='top')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3, lw=0.5)
    axes[0].set_xlabel('share of tokens from seen-evaluation\ntemplates (rest: unseen templates)', fontsize=8)
    axes[1].set_xlabel('share of tokens from templates that only\n800×2 trained on (rest: both trained on)', fontsize=8)
    axes[0].set_ylabel('expected WER (%)')
    axes[0].set_title('(a) shared and unseen templates', fontsize=8)
    axes[1].set_title('(b) shared and omitted templates', fontsize=8)
    leg = axes[0].legend(fontsize=8, frameon=False, loc='lower left',
                         handlelength=1.3, handletextpad=0.4, borderaxespad=0.25)
    axes[0].add_artist(leg)
    from matplotlib.lines import Line2D
    axes[0].legend([Line2D([], [], color='black', lw=1.4), Line2D([], [], color='black', **thin)],
                   ['BiLSTM', 'Conv1D'], fontsize=8, frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_mixtures.pdf'))
    plt.close(fig)
    return p_star, q_star


def read_dev(run_dir):
    rows = []
    with open(os.path.join(run_dir, 'dev.txt')) as f:
        for line in f:
            m = DEV_LINE.search(line)
            if m:
                rows.append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    # keep='first': after the last epoch, main.py evaluates the weight average and logs it again as the last epoch
    return pd.DataFrame(rows, columns=['epoch', 'Conv1D', 'BiLSTM']).drop_duplicates('epoch', keep='first')


def fig_curves(r, runs_root, out):
    poor = set(r[(r['head'] == 'Conv1D') & (r.cell == 'seenS_seenT') & (r.WER > POOR_CONV_THRESHOLD)]
               .apply(lambda x: f"{x.part}_{x.alloc}_s{x.seed}", axis=1))
    allocs = ['N1600_M2', 'N1600_M4', 'N1600_M7', 'N1600_M2_vm', 'N1600_M4_vm']
    TITLES = {'N1600_M2': '800×2', 'N1600_M4': '400×4', 'N1600_M7': '229×7', 'N1600_M2_vm': '800×2 vm',
              'N1600_M4_vm': '400×4 vm'}
    fig, axes = plt.subplots(len(allocs), 2, figsize=(5.1, 6.5), sharex=True, sharey=True)  # fits 0.86 textheight unscaled
    for j, alloc in enumerate(allocs):  # rows: allocations, columns: outputs
        for path in sorted(glob.glob(os.path.join(runs_root, f'p[0-9]_{alloc}_s*'))):
            name = os.path.basename(path)
            if not os.path.exists(os.path.join(path, 'dev.txt')):
                continue
            d = read_dev(path)
            hl = name in poor
            for i, head in enumerate(['BiLSTM', 'Conv1D']):
                axes[j, i].plot(d.epoch, d[head], lw=1.2 if hl else 0.6, alpha=0.95 if hl else 0.5,
                                ls='-' if hl else (0, (3, 1.5)), color='#c00000' if hl else '#7f7f7f',
                                label=name if hl else None)  # line style as well as colour (colour-blind readers)
        axes[j, 0].set_ylabel(f'{TITLES[alloc]}\ndev WER (%)', fontsize=8)
        for i in range(2):
            axes[j, i].grid(alpha=0.3, lw=0.5)
            axes[j, i].set_ylim(0, 100)
    for i, head in enumerate(['BiLSTM', 'Conv1D']):
        axes[0, i].set_title(f'{head} output', fontsize=8)
        axes[-1, i].set_xlabel('epoch', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'fig_curves.pdf'))
    plt.close(fig)
    return sorted(poor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--analysis', default='work_dir/alloc/analysis')
    ap.add_argument('--runs-root', default='work_dir/alloc')
    ap.add_argument('--out', default='work_dir/alloc/figures')
    args = ap.parse_args()
    if not os.path.exists(os.path.join(args.analysis, 'pool_mixtures.csv')):
        raise SystemExit(f'{args.analysis}/pool_mixtures.csv not found: run score_pool.py first (needed for fig_mixtures)')
    os.makedirs(args.out, exist_ok=True)
    r = load_runs(args.analysis)
    cells_mean(r, args.out)
    fig_protocol(args.out)
    fig_cells(r, args.out)
    print('break-even shares (BiLSTM, unseen signers): p* = {:.3f}, q_O* = {:.3f}'.format(
        *fig_mixtures(r, args.analysis, args.out)))
    poor = fig_curves(r, args.runs_root, args.out)
    print(f'{len(poor)} runs with high Conv1D S_E x T_E error:', ', '.join(poor))


if __name__ == '__main__':
    main()
