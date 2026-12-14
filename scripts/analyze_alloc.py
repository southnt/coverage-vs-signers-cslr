"""Token-level analyses of the allocation study, from the test
hypotheses of finished runs (averaged checkpoint by default). Writes CSVs to --out and prints the main tables.

  tokens.csv.gz  one row per (run, head, test recording, reference token): cell, signer, template, gloss, alignment
                 op against the original reference (C/S/D), and the gloss's exposure in that run's training labels:
                 count (freq), distinct left / right neighbours (n_left / n_right, with <s> / </s>) and whether the
                 (previous, current) bigram occurs in training (bigram_seen)
  runs.csv       per run / head / cell: WER, iv_acc, iv_sub, iv_del, ins (score_alloc.py); per partition and seed
  bins.csv       in-vocabulary accuracy of unseen-template tokens in fixed training-frequency bins, pooled, per
                 partition and per partition and seed; 'predictions' counts rows (a test token is predicted once
                 per run and head), 'unique_tokens' the distinct recording tokens (a recording can be a test item
                 in several partitions)
  pairs.csv      allocation pairs on identical unseen-template tokens, per partition and seed and pooled: tokens
                 in-vocabulary under both allocations ('common'), and the symmetric frequency-matched subset
                 ('freq_matched': max/min training count <= 1.25), with retained tokens and glosses, accuracy per
                 head and allocation and the difference in differences DiD = (A - B)_BiLSTM - (A - B)_Conv1D; the
                 pooled rows carry a bootstrap interval over sentences (global template ids; signer dependence
                 across templates and training randomness are not resampled)
  pairs_long.csv as pairs.csv for the longer-schedule runs of the vocabulary-matched pair (variant 'long')
  logit.csv      token-level logistic regressions per allocation pair on the 'common' tokens, fitted separately:
                 unadjusted, frequency-adjusted (log2 count) and context-adjusted (novel bigram, log2 distinct left
                 and right neighbours; context diversity is a candidate mediator of allocation, so it is not combined
                 with frequency). Every model has fixed effects for run, gloss and signer, a cell indicator and the
                 token controls sentence length, first and last position; columns aliased with higher-priority ones
                 (e.g. the cell indicator within one partition) are dropped; standard errors are clustered by
                 sentence (template), and by gloss as a check; pooled z-scores are supplementary
  novel_bigram_by_alloc.csv  per allocation: head x novel-bigram interaction (frequency and token controls)
  vif.csv        correlations and variance inflation factors of the exposure covariates (all four together, and the
                 three that enter the context model)
Local-only runs (variant 'local') have no BiLSTM rows: that head is untrained.

Only plain allocations enter bins/pairs/logit; variants such as '-local' and '-long' are in runs.csv and tokens.csv.gz
(and the '-long' pair in pairs_long.csv).

usage: python scripts/analyze_alloc.py work_dir/alloc/p* [--ckpt avg|best|avg_nomerge] [--out work_dir/alloc/analysis]
       [--expect-grid]   (stop unless all 39 runs of the 35-run grid and the longer-schedule batch are scored)
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import sys

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):  # small dense fits; leave CPUs to training
    os.environ.setdefault(_v, '8')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_alloc import HEADS, TEST_PREFIX, align, find_test_dir, read_ctm, run_heads, score_run  # noqa: E402

UNSEEN_T = ['seenS_unseenT', 'unseenS_unseenT']
FREQ_EDGES = [1, 2, 5, 10, 20, 50, 100, np.inf]
FREQ_LABELS = ['1', '2-4', '5-9', '10-19', '20-49', '50-99', '100+']
PAIRS = [('N1600_M2', 'N1600_M4'), ('N1600_M2_vm', 'N1600_M4_vm'), ('N1600_M4', 'N1600_M7'),
         ('N1600_M2', 'N1600_M7')]
MATCH_RATIO = 1.25
N_BOOT = 2000


def train_exposure(part, alloc):
    cnt, left, right, bigr = collections.Counter(), collections.defaultdict(set), collections.defaultdict(set), set()
    for x in json.load(open(f'data/alloc/{part}/{alloc}/train_info.json', encoding='utf-8')):
        g = x['gloss_sequence'].split()
        cnt.update(g)
        for a, b in zip(['<s>'] + g, g + ['</s>']):
            bigr.add((a, b))
            if b != '</s>':
                left[b].add(a)
            if a != '<s>':
                right[a].add(b)
    return cnt, left, right, bigr


def parse_run(run):
    m = re.match(r'(p\d+)_(.+)_s(\d+)$', os.path.basename(run.rstrip('/')))
    if not os.path.isdir(run) or m is None:
        return None
    part, alloc, seed = m.groups()
    data_alloc, _, variant = alloc.partition('-')
    return part, data_alloc, variant, int(seed)


def token_table(runs, ckpt):
    rows = []
    for run in runs:
        meta = parse_run(run)
        tdir = find_test_dir(run, ckpt) if meta else None
        if tdir is None:
            continue
        part, alloc, variant, seed = meta
        cnt, left, right, bigr = train_exposure(part, alloc)
        ref = {x['video_id']: x['gloss_sequence'].split()
               for x in json.load(open(f'data/alloc/{part}/{alloc}/test_info.json', encoding='utf-8'))}
        cells = dict(csv.reader(open(f'data/alloc/{part}/test_cells.csv')))
        for head, ctm in run_heads(variant).items():
            hyp = read_ctm(tdir + ctm)
            for v, r in ref.items():
                _, op, _ = align(r, hyp.get(v, []))
                signer, template = v.split('_')
                for i, w in enumerate(r):
                    prev = '<s>' if i == 0 else r[i - 1]
                    rows.append((part, alloc, variant, seed, head, v, cells[v], signer, template, i, len(r), w, op[i],
                                 cnt[w], len(left.get(w, ())), len(right.get(w, ())), (prev, w) in bigr))
    cols = ['part', 'alloc', 'variant', 'seed', 'head', 'video', 'cell', 'signer', 'template', 'pos', 'length',
            'gloss', 'op', 'freq', 'n_left', 'n_right', 'bigram_seen']
    tok = pd.DataFrame(rows, columns=cols)
    tok['correct'] = (tok.op == 'C').astype(int)
    tok['run'] = tok.part + '_' + tok.alloc + tok.variant.map(lambda x: '-' + x if x else '') + '_s' + tok.seed.astype(str)
    return tok


def freq_bins(tok):
    iv = tok[(tok.variant == '') & tok.cell.isin(UNSEEN_T) & (tok.freq > 0)].copy()
    iv['bin'] = pd.cut(iv.freq, FREQ_EDGES, right=False, labels=FREQ_LABELS)
    iv['seed'] = iv.seed.astype(str)
    out = []
    for level in (['alloc', 'head', 'bin'], ['part', 'alloc', 'head', 'bin'], ['part', 'seed', 'alloc', 'head', 'bin']):
        for keys, g in iv.groupby(level, observed=True):
            out.append(dict({'part': 'all', 'seed': 'all'}, **dict(zip(level, keys)), predictions=len(g),
                            unique_tokens=len(g[['video', 'pos']].drop_duplicates()),
                            glosses=g.gloss.nunique(), acc=round(100 * g.correct.mean(), 1)))
    return pd.DataFrame(out)


def paired(tok, a, b, variant=''):
    """Identical unseen-template tokens under allocations a and b (same partition, seed label, head and variant)."""
    base = tok[(tok.variant == variant) & tok.cell.isin(UNSEEN_T)]
    key = ['part', 'seed', 'head', 'video', 'pos']
    A = base[base.alloc == a].set_index(key)[['gloss', 'template', 'signer', 'cell', 'length', 'freq', 'n_left',
                                               'n_right', 'bigram_seen', 'correct']]
    B = base[base.alloc == b].set_index(key)[['freq', 'n_left', 'n_right', 'bigram_seen', 'correct']]
    j = A.join(B, rsuffix='_b', how='inner').reset_index()
    j = j[(j.freq > 0) & (j.freq_b > 0)]
    j['freq_matched'] = np.maximum(j.freq, j.freq_b) <= MATCH_RATIO * np.minimum(j.freq, j.freq_b)
    return j


def did_stats(g):
    """Accuracy per head and allocation (in %) and the head x allocation difference in differences."""
    r = {}
    for head in HEADS:
        h = g[g['head'] == head]
        r[f'{head}_a'], r[f'{head}_b'] = 100 * h.correct.mean(), 100 * h.correct_b.mean()
    r['DiD'] = (r['BiLSTM_a'] - r['BiLSTM_b']) - (r['Conv1D_a'] - r['Conv1D_b'])
    return r


def boot_did(g, rng):
    """Template-cluster bootstrap of the pooled DiD: a sentence is resampled as one cluster across all partitions
    where it is a test template (conditional on the trained runs)."""
    s = g.groupby(['template', 'head']).agg(ca=('correct', 'sum'), cb=('correct_b', 'sum'), n=('correct', 'size'))
    s = s.unstack('head', fill_value=0)
    v = s.to_numpy(dtype=float)
    draws = v[rng.integers(0, len(v), (N_BOOT, len(v)))].sum(1)
    cols = list(s.columns)
    get = lambda stat, head: draws[:, cols.index((stat, head))]
    acc = {(h, x): get(x, h) / get('n', h) for h in HEADS for x in ('ca', 'cb')}
    did = 100 * ((acc['BiLSTM', 'ca'] - acc['BiLSTM', 'cb']) - (acc['Conv1D', 'ca'] - acc['Conv1D', 'cb']))
    return np.percentile(did, [2.5, 97.5])


def pair_tables(tok, rng, pairs=PAIRS, variant=''):
    out = []
    for a, b in pairs:
        j = paired(tok, a, b, variant)
        if j.empty:
            continue
        for subset in ('common', 'freq_matched'):
            js = j if subset == 'common' else j[j.freq_matched]
            groups = [((p, str(s)), g) for (p, s), g in js.groupby(['part', 'seed'])] + [(('all', 'all'), js)]
            for (p, s), g in groups:
                n_common = len(j) if p == 'all' else len(j[(j.part == p) & (j.seed == int(s))])
                row = dict(a=a, b=b, subset=subset, part=p, seed=s, predictions=len(g) // len(HEADS),
                           unique_tokens=len(g[['video', 'pos']].drop_duplicates()),
                           glosses=g.gloss.nunique(), retained_pct=100 * len(g) / max(n_common, 1), **did_stats(g))
                if p == 'all':
                    row['DiD_lo'], row['DiD_hi'] = boot_did(g, rng)
                out.append({k: round(v, 2) if isinstance(v, float) else v for k, v in row.items()})
    return pd.DataFrame(out)


def fit_logit(X, y, max_iter=100, tol=1e-9):
    """Logistic regression by Newton's method with step halving; returns coefficients, Hessian, fitted
    probabilities and whether the iteration converged."""
    beta = np.zeros(X.shape[1])

    def loglik(b):
        eta = X @ b
        return np.sum(y * eta - np.logaddexp(0, eta))
    ll, converged = loglik(beta), False
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-(X @ beta)))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        t = 1.0
        while loglik(beta + t * step) < ll - 1e-12 and t > 1e-6:
            t /= 2
        beta = beta + t * step
        ll_new = loglik(beta)
        if np.max(np.abs(t * step)) < 1e-6 and abs(ll_new - ll) < tol * max(1.0, abs(ll)):
            converged = True
            break
        ll = ll_new
    p = 1 / (1 + np.exp(-(X @ beta)))
    return beta, X.T @ (X * (p * (1 - p))[:, None]), p, converged


def cluster_se(X, y, p, H, groups):
    """Cluster-robust (sandwich) standard errors with the usual small-sample factor; X must have full rank."""
    Hinv = np.linalg.inv(H)
    S = pd.DataFrame(X * (y - p)[:, None]).groupby(np.asarray(groups)).sum().to_numpy()
    G, n, k = len(S), len(y), X.shape[1]
    V = Hinv @ (S.T @ S) @ Hinv * G / (G - 1) * (n - 1) / (n - k)
    return np.sqrt(np.diag(V))


def independent_columns(X, tol=1e-8):
    """Columns of X, in order, that increase the rank of the columns kept before them: each column is
    orthogonalized twice against the orthonormal basis of the kept columns and kept if its residual norm exceeds
    tol times its own norm."""
    basis, keep = np.zeros((X.shape[0], 0)), np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        x = X[:, j]
        r = x - basis @ (basis.T @ x)
        r = r - basis @ (basis.T @ r)
        nr = np.linalg.norm(r)
        if nr > tol * max(np.linalg.norm(x), 1e-300):
            keep[j] = True
            basis = np.column_stack([basis, r / nr])
    return keep


def design(d, terms):
    """Dense design in priority order: intercept, the listed terms, then fixed effects (first level dropped).
    Columns that are linear combinations of earlier columns are dropped, so the listed terms are kept whenever they
    are identified; returns the design and the names of the dropped columns."""
    cols = {'const': np.ones(len(d))}
    cols.update({t: d[t].to_numpy(dtype=float) for t in terms})
    X = pd.DataFrame(cols, index=d.index)
    fe = pd.get_dummies(d[['run', 'gloss', 'signer', 'cell']].astype(str), drop_first=True, dtype=float)
    X = pd.concat([X, fe], axis=1)
    keep = independent_columns(X.to_numpy())
    dropped = list(X.columns[~keep])
    assert not set(dropped) & set(['const'] + terms), f'term not identified: {dropped}'
    rank = np.linalg.matrix_rank(X.to_numpy())
    assert keep.sum() == rank == np.linalg.matrix_rank(X.loc[:, keep].to_numpy()), (keep.sum(), rank)
    return X.loc[:, keep], dropped


CONTROLS = ['length_c', 'first', 'last']
MODELS = {
    'unadjusted': ['bilstm', 'bilstm_x_b'],
    'frequency': ['bilstm', 'bilstm_x_b', 'log2_freq', 'bilstm_x_log2_freq'],
    'context': ['bilstm', 'bilstm_x_b', 'novel_bigram', 'bilstm_x_novel_bigram', 'log2_n_left',
                'bilstm_x_log2_n_left', 'log2_n_right', 'bilstm_x_log2_n_right'],
}
EXPOSURE = ['log2_freq', 'log2_n_left', 'log2_n_right', 'novel_bigram']


def logit_tables(tok):
    out, vif = [], []
    for a, b in PAIRS:
        j = paired(tok, a, b)
        if j.empty:
            continue
        # long format: one row per (token, head, allocation) with the gloss's exposure under that allocation
        la = j.assign(alloc_b=0.0)
        lb = j.assign(alloc_b=1.0, freq=j.freq_b, n_left=j.n_left_b, n_right=j.n_right_b,
                      bigram_seen=j.bigram_seen_b, correct=j.correct_b)
        d = pd.concat([la, lb], ignore_index=True)
        d['run'] = d.part + '_' + np.where(d.alloc_b == 1, b, a) + '_s' + d.seed.astype(str)
        d['bilstm'] = (d['head'] == 'BiLSTM').astype(float)
        d['bilstm_x_b'] = d.bilstm * d.alloc_b
        d['log2_freq'] = np.log2(d.freq)
        d['log2_n_left'] = np.log2(d.n_left)
        d['log2_n_right'] = np.log2(d.n_right)
        d['novel_bigram'] = 1.0 - d.bigram_seen.astype(float)
        d['length_c'] = d.length - d.length.mean()
        d['first'] = (d.pos == 0).astype(float)
        d['last'] = (d.pos == d.length - 1).astype(float)
        for c in EXPOSURE:
            d[c] -= d[c].mean()
            d[f'bilstm_x_{c}'] = d.bilstm * d[c]
        var = d.groupby('gloss').correct.agg(['min', 'max'])
        keep = var.index[var['min'] < var['max']]
        n_drop = d.gloss.nunique() - len(keep)
        d = d[d.gloss.isin(keep)].reset_index(drop=True)
        corr = d[EXPOSURE].corr()
        ctx = [c for c in EXPOSURE if c != 'log2_freq']  # the covariates that enter the context model together
        inv_all, inv_ctx = np.linalg.inv(corr.to_numpy()), np.linalg.inv(corr.loc[ctx, ctx].to_numpy())
        vif.append(dict(a=a, b=b, rows=len(d),
                        **{f'corr_{x}_{z}': round(corr.loc[x, z], 3) for i, x in enumerate(EXPOSURE)
                           for z in EXPOSURE[i + 1:]},
                        **{f'vif_all4_{c}': round(inv_all[i, i], 2) for i, c in enumerate(EXPOSURE)},
                        **{f'vif_context_{c}': round(inv_ctx[i, i], 2) for i, c in enumerate(ctx)}))
        y = d.correct.to_numpy(dtype=float)
        for name, terms in MODELS.items():
            Xdf, aliased = design(d, terms + CONTROLS)
            X = Xdf.to_numpy()
            beta, H, p, converged = fit_logit(X, y)
            assert converged and np.isfinite(beta).all(), (a, b, name)
            se_t = cluster_se(X, y, p, H, d.template.astype(str))
            se_g = cluster_se(X, y, p, H, d.gloss)
            for i, t in enumerate(Xdf.columns):
                if t not in terms:
                    continue
                out.append(dict(a=a, b=b, model=name, term=t, coef=round(beta[i], 4), se_template=round(se_t[i], 4),
                                z_template=round(beta[i] / se_t[i], 2), se_gloss=round(se_g[i], 4),
                                z_gloss=round(beta[i] / se_g[i], 2), rows=len(d), glosses=d.gloss.nunique(),
                                glosses_dropped=n_drop, templates=d.template.nunique(), params=X.shape[1],
                                aliased=';'.join(aliased)))
    return pd.DataFrame(out), pd.DataFrame(vif)


def novel_bigram_by_alloc(tok):
    """Within one allocation: is the contextual head's accuracy more sensitive to a novel (previous, current)
    bigram than the local head's? IV unseen-template tokens of all runs of the allocation, both heads; fixed
    effects run, gloss, signer, cell; controls log2 count, sentence length, first/last; SE by sentence."""
    out = []
    base = tok[(tok.variant == '') & tok.cell.isin(UNSEEN_T) & (tok.freq > 0)]
    for alloc, d in base.groupby('alloc'):
        d = d.copy()
        d['bilstm'] = (d['head'] == 'BiLSTM').astype(float)
        d['novel_bigram'] = 1.0 - d.bigram_seen.astype(float)
        d['bilstm_x_novel_bigram'] = d.bilstm * d.novel_bigram
        d['log2_freq'] = np.log2(d.freq) - np.log2(d.freq).mean()
        d['bilstm_x_log2_freq'] = d.bilstm * d.log2_freq
        d['length_c'] = d.length - d.length.mean()
        d['first'] = (d.pos == 0).astype(float)
        d['last'] = (d.pos == d.length - 1).astype(float)
        var = d.groupby('gloss').correct.agg(['min', 'max'])
        d = d[d.gloss.isin(var.index[var['min'] < var['max']])].reset_index(drop=True)
        terms = ['bilstm', 'novel_bigram', 'bilstm_x_novel_bigram', 'log2_freq', 'bilstm_x_log2_freq']
        Xdf, aliased = design(d, terms + CONTROLS)
        X, y = Xdf.to_numpy(), d.correct.to_numpy(dtype=float)
        beta, H, p, converged = fit_logit(X, y)
        assert converged and np.isfinite(beta).all(), alloc
        se_t = cluster_se(X, y, p, H, d.template.astype(str))
        nb = d[d['head'] == 'BiLSTM']
        acc = {h: d[d['head'] == h].groupby('novel_bigram').correct.mean() for h in HEADS}
        for i, t in enumerate(Xdf.columns):
            if t in ('bilstm_x_novel_bigram', 'novel_bigram'):
                out.append(dict(alloc=alloc, term=t, coef=round(beta[i], 4), se_template=round(se_t[i], 4),
                                z_template=round(beta[i] / se_t[i], 2), runs=d.run.nunique(), rows=len(d),
                                novel_pct=round(100 * nb.novel_bigram.mean(), 1),
                                **{f'acc_{h}_{k}': round(100 * acc[h].get(v, np.nan), 1)
                                   for h in HEADS for k, v in (('seen', 0.0), ('novel', 1.0))}))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--ckpt', choices=list(TEST_PREFIX), default='avg')
    ap.add_argument('--out', default='work_dir/alloc/analysis')
    ap.add_argument('--no-logit', action='store_true')
    ap.add_argument('--expect-grid', action='store_true',
                    help='score only the runs of the 35-run grid and the four longer-schedule runs (later runs '
                         'given, e.g. the control allocations, are left out) and stop unless all of them are scored')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_rows', 500)
    pd.set_option('display.max_columns', 30)

    if args.expect_grid:  # the original 39 runs only
        from make_alloc_configs import runs as config_runs
        want = {f'{p}_{a}_s{s}' for p, a, s in config_runs('main') + config_runs('long')}
        kept = [r for r in args.runs if os.path.basename(r.rstrip('/')) in want]
        if len(kept) < len(args.runs):
            print(f'--expect-grid: leaving out {len(args.runs) - len(kept)} run(s) outside the grid')
        args.runs = kept
    runs = pd.DataFrame([r for run in args.runs for r in score_run(run, args.ckpt)])
    if args.expect_grid:  # runs without an evaluation are skipped above, so check the inventory explicitly
        from make_alloc_configs import runs as config_runs
        want = {f'{p}_{a}_s{s}' for p, a, s in config_runs('main') + config_runs('long')}
        have = set() if runs.empty else set(runs.part + '_' + runs.alloc + runs.variant.map(
            lambda x: '-' + x if x else '') + '_s' + runs.seed.astype(str))
        if want - have:
            sys.exit(f'{len(want - have)} expected run(s) not scored: {sorted(want - have)}')
        print(f'all {len(want)} expected runs scored')
    if runs.empty:
        print('no finished runs')
        return
    runs.to_csv(f'{args.out}/runs.csv', index=False)
    tok = token_table(args.runs, args.ckpt)
    tok.to_csv(f'{args.out}/tokens.csv.gz', index=False)
    print(f'{tok.run.nunique()} runs, {len(tok)} token rows')

    print('\n== per run: WER / iv_acc / ins, cells seenS_seenT | seenS_unseenT | unseenS_seenT | unseenS_unseenT')
    piv = runs.assign(name=runs.part + ' ' + runs.alloc + runs.variant.map(lambda x: '-' + x if x else '') + ' s' +
                      runs.seed.astype(str))
    piv['v'] = piv.apply(lambda r: f'{r.WER:5.1f} {r.iv_acc:5.1f} {r.ins:4.1f}', axis=1)
    print(piv[piv.cell != 'all'].pivot_table(index=['head', 'name'], columns='cell', values='v', aggfunc='first'))

    bins = freq_bins(tok)
    bins.to_csv(f'{args.out}/bins.csv', index=False)
    print('\n== in-vocabulary accuracy of unseen-template tokens by training frequency (all partitions and seeds)')
    print(bins[bins.part == 'all'].pivot_table(index=['head', 'alloc'], columns='bin', values='acc', observed=True))

    pairs = pair_tables(tok, np.random.default_rng(0))
    pairs.to_csv(f'{args.out}/pairs.csv', index=False)
    if (tok.variant == 'long').any():
        pair_tables(tok, np.random.default_rng(0), [('N1600_M2_vm', 'N1600_M4_vm')], 'long').to_csv(
            f'{args.out}/pairs_long.csv', index=False)
    print('\n== allocation pairs on identical unseen-template tokens (accuracy %, DiD = BiLSTM change - Conv1D change)')
    print(pairs.to_string(index=False))

    if not args.no_logit:
        logit, vif = logit_tables(tok)
        logit.to_csv(f'{args.out}/logit.csv', index=False)
        vif.to_csv(f'{args.out}/vif.csv', index=False)
        print('\n== token-level logistic regressions (common tokens of each pair; FE: run, gloss, signer; cell)')
        print(logit.to_string(index=False))
        print('\n== exposure covariates: correlations and VIFs')
        print(vif.to_string(index=False))
        nba = novel_bigram_by_alloc(tok)
        nba.to_csv(f'{args.out}/novel_bigram_by_alloc.csv', index=False)
        print('\n== within-allocation novel-bigram association (per allocation; accuracy % by bigram status)')
        print(nba.to_string(index=False))


if __name__ == '__main__':
    main()
