"""Paired WER contrasts between 800x2 and 400x4 with bootstrap intervals, CPU only.

Gives the uncertainty of the paired differences and the common-target comparisons that keep the unseen signers fixed
while changing which templates are evaluated. With --redraw it also scores the runs on the new pool orders
(make_alloc_redraw.py).

For every pair of runs that differ only in the allocation (same recognizer, partition, pool order and seed), every
test and pool test recording is aligned (score_alloc.align, Levenshtein on the merged hypotheses of the averaged
checkpoint, as in the paper) for both outputs. Run-level WER = 100 * total edits / total reference tokens of the
recordings in an endpoint; the paired difference is 400x4 minus 800x2; a family of pairs is summarized by the mean of
its paired differences, like the paper's run means.

Endpoints (recordings of one test set):
  SETE, SETU, SUTE, SUTU, pooled         the four familiarity cells and their union (test set)
  shared, omitted, neither               unseen signers on templates trained by both allocations (T_E + pool positions
                                         1-300), by 800x2 only (positions 301-700) and by neither (T_U + positions
                                         701-750); positions refer to the pool order of the pair
  su550 = shared + neither, su800 = shared + omitted, su950 = all three (every template but the unseen development ones)
  <group>_noxm                           the same without recordings whose label is a training label of another
                                         template id in either allocation (sensitivity check of score_pool.py)
The 550-template target of a redraw differs from that of the original order (other pool templates are retained), so
its variation across orders mixes training and evaluation changes; the cells and su950 keep their recordings.

A pair is scored only if both runs pass check_run() (training and evaluations done; complete evaluation logs with the
expected test set sizes; the pool evaluation reproduces the development WERs of the run's own evaluation; for runs
whose training log reports it, the Conformer and redraw runs, epochs 0-99 of 400 updates without a skipped batch in the
last training attempt) and check_ctm() (every output's raw CTM agrees with the scoring copy and covers the manifest). A family is summarized only if all its pairs
are scored. The script stops with an error if any requested pair cannot be scored (--allow-partial: score what can be
scored, summarize incomplete families anyway, marked _PARTIAL).

Intervals (percentile, --boot replicates):
  template   resample global template identities with replacement; every evaluation of a drawn template (all signers,
             partitions, seeds and both allocations) enters with the template's multiplicity, so the contrast stays
             paired and recurring templates stay together. Conditional on the trained runs and the sampled signers.
  crossed    additionally resample the three unseen signers of each partition (same draw for every pair of that
             partition); unseen-signer endpoints only. Sensitivity analysis.
  LOPO       leave-one-partition-out means.

Families: cosign (the paper's CoSign main grid, seeds 123 and 7), conformer123 and conformer7, and with --redraw
redraw (CoSign seed 123 on the original pool order and both new orders) and redraw_new (the two new orders only).

Writes to --out (CSVs at full precision): edits.pkl (per recording and pair), pairs.csv (per pair and endpoint, with
edit and token counts), summary.csv (per family, output and endpoint), by_partition.csv (per family, output, endpoint
and partition: the differences by order, their range and SD, the mean over new orders), exact.csv (exact-sequence
diagnostics), breakeven.csv (p* for unseen and seen signers and q_O*, per family from its mean WERs as in the paper's
headline, and per pair, with a status: interior / never / always / reversed), by_signer.csv (per pair, output, signer
and test cell: tokens, edits and WER under both allocations and their difference).
Output names: head is the CTM key (BiLSTM / Conv1D); readout is contextual / local for the Conformer.

usage: python scripts/paired_analysis.py [--redraw [--allow-partial]] [--boot 10000] [--out work_dir/alloc_redraw/analysis]
"""
import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import re
import sys
import tempfile
import zlib

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_alloc import HEADS, align, read_ctm  # noqa: E402

PARTS = ['p0', 'p1', 'p2']
CKPT = 'avg_epoch86-99_model'
CELLS = {'SETE': 'seenS_seenT', 'SETU': 'seenS_unseenT', 'SUTE': 'unseenS_seenT', 'SUTU': 'unseenS_unseenT'}
ENDPOINTS = list(CELLS) + ['pooled', 'shared', 'omitted', 'neither', 'su550', 'su800', 'su950']
SU_ENDPOINTS = ['SUTE', 'SUTU', 'shared', 'omitted', 'neither', 'su550', 'su800', 'su950']
# CTM file keys of HEADS per recognizer: the Conformer's contextual and local predictions use the CoSign file names
READOUT = {'CoSign': {'BiLSTM': 'BiLSTM', 'Conv1D': 'Conv1D'}, 'Conformer': {'BiLSTM': 'contextual', 'Conv1D': 'local'}}


def run_dir(model, part, m, order, seed):
    if order == 0:
        return {'CoSign': 'work_dir/alloc', 'Conformer': 'work_dir/alloc_conformer'}[model] + f'/{part}_N1600_M{m}_s{seed}'
    need(model == 'CoSign', model)
    return f'work_dir/alloc_redraw/{part}_N1600_M{m}_d{order}_s{seed}'


def manifest(part, m, order):
    return f'data/alloc/{part}/N1600_M{m}' if order == 0 else f'data/alloc_redraw/{part}/N1600_M{m}_d{order}'


def load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


WER_LINE = r'Epoch \d+, {} Conv1D WER:\s+(\d+\.\d+)%, BiLSTM WER:\s+(\d+\.\d+)%'
REPORT = r'Skipped batches \(non-finite loss\): (\d+)/(\d+); optimizer updates: (\d+)'


class Invalid(Exception):
    """A run artifact fails validation (explicit exceptions, not assert, so python -O keeps the checks)."""


def need(cond, *msg):
    if not cond:
        raise Invalid(' '.join(map(str, msg)))


def read(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return f.read()


def check_eval_log(log, run, n_test):
    """'' if an evaluation log is one complete evaluation of the run's averaged checkpoint, else the reason: exactly
    one evaluation (one development and one test set size line, test set of n_test recordings, one development and
    one test WER line with numbers for both outputs, one 'Evaluation Done.' as the last line), the weights are
    <run>/<CKPT>.pt and no recording was skipped."""
    if not os.path.exists(log):
        return f'{log} missing'
    text = read(log)
    if "'video_id'" in text:
        return f'recordings skipped in {log}'
    if re.findall(r'^test (\d+)$', text, re.M) != [str(n_test)] or len(re.findall(r'^dev \d+$', text, re.M)) != 1:
        return f'{log}: not one evaluation of a test set of {n_test} recordings'
    w = re.findall(r'\] Weights: (?:\./)?(\S+)\.$', text, re.M)
    if w != [f'{os.path.normpath(run)}/{CKPT}.pt']:
        return f'{log}: weights {w} are not {run}/{CKPT}.pt'
    if len(re.findall(WER_LINE.format('dev'), text)) != 1 or len(re.findall(WER_LINE.format('test'), text)) != 1:
        return f'{log}: not one complete development and one test WER line'
    lines = [x for x in text.splitlines() if x.strip()]
    if text.count('Evaluation Done.') != 1 or not lines[-1].endswith('] Evaluation Done.'):
        return f'{log} does not end with its one Evaluation Done.'
    return ''


def stray_lines(log):
    """Line numbers of log.txt to ignore, listed in stray_log_lines.txt next to it (lines that a killed duplicate start
    wrote into a run's log). The file binds them to the log: '# sha256 <hex> lines 1-<n>' of the log's first n lines."""
    path = os.path.join(os.path.dirname(log), 'stray_log_lines.txt')
    if not os.path.exists(path):
        return set()
    head, *nums = read(path).split('\n')
    m = re.fullmatch(r'# sha256 ([0-9a-f]{64}) lines 1-(\d+)', head)
    lines = read(log).split('\n')
    if not m or hashlib.sha256('\n'.join(lines[:int(m.group(2))]).encode()).hexdigest() != m.group(1):
        raise Invalid(f'{path} does not match the first lines of {log}')
    drop = {int(x) for x in nums if x.strip()}
    if any(i > int(m.group(2)) or re.search(REPORT, lines[i - 1]) for i in drop):
        raise Invalid(f'{path} lists a line after the checked prefix or an epoch report')
    print(f'{log}: {len(drop)} lines of a killed duplicate start dropped ({path})')
    return drop


def check_training(log, epochs=100, updates=400):
    """'' if the last training attempt in log.txt (after its last 'Parameters:' block; an interrupted attempt without
    checkpoints leaves its lines above) has epochs 0..epochs-1 in order, each with exactly one report of 0 skipped
    batches and `updates` optimizer updates, else the reason."""
    if not os.path.exists(log):
        return f'{log} missing'
    drop = stray_lines(log)
    text = '\n'.join(x for i, x in enumerate(read(log).split('\n'), 1) if i not in drop)
    start = [m.start() for m in re.finditer(r'\] Parameters:', text)]
    if not start:
        return f'{log}: no Parameters block'
    last = text[start[-1]:]
    starts = list(re.finditer(r'Epoch: (\d+), Batch\(0/\d+\) done', last))
    ep = [int(m.group(1)) for m in starts]
    if ep != list(range(epochs)):
        return f'{log} (last attempt): epochs {ep[:1]}..{ep[-1:]} ({len(ep)}), not 0..{epochs - 1}'
    for k, m in enumerate(starts):
        block = last[m.start():starts[k + 1].start() if k + 1 < len(starts) else len(last)]
        if re.findall(REPORT, block) != [('0', str(updates), str(updates))]:
            return f'{log} (last attempt): epoch {k} has not one report of 0 skipped / {updates} updates'
    return ''


def check_run(run, n_test, n_pool, reports):
    """'' if the run can be scored, else the reason: training and evaluations done (RESULT.txt), one complete
    evaluation of the averaged checkpoint on the test set (n_test) and on the pool test set (n_pool) with the same
    development WERs, and, if reports (runs whose training log reports updates: the Conformer and redraw runs), 100
    epochs of 400 updates without a skipped batch in the last training attempt. The CTMs are checked in score_pair()."""
    res = os.path.join(run, 'RESULT.txt')
    lines = read(res).strip().splitlines() if os.path.exists(res) else []
    if not lines or not re.search(r'\] done$', lines[-1]):
        return 'training or evaluation not done'
    own, pool = (os.path.join(run, f'test_{x}{CKPT}.log') for x in ('', 'poolsu_'))
    why = check_eval_log(own, run, n_test) or check_eval_log(pool, run, n_pool)
    if why:
        return why
    dev = [re.findall(WER_LINE.format('dev'), read(x))[0] for x in (own, pool)]
    if dev[0] != dev[1]:
        return f'pool evaluation development WERs {dev[1]} differ from {dev[0]}'
    try:
        return check_training(os.path.join(run, 'log.txt')) if reports else ''
    except Invalid as e:
        return str(e)


def reports_updates(model, order, seed):
    """Training logs with per-epoch update reports: all Conformer runs and the redraw runs (the original CoSign runs
    predate the report)."""
    return model == 'Conformer' or order > 0


def read_sgml(path):
    """SCTK alignment: title and, per recording, the reference and hypothesis words and the number of errors."""
    text = read(path)
    title = re.search(r'<SYSTEM title="([^"]*)"', text).group(1)
    out = {}
    for vid, body in re.findall(r'<PATH [^>]*file="([^"]+)"[^>]*>\n(.*?)\n</PATH>', text, re.S):
        words = re.findall(r'(?:^|:)([CSDI]),(?:"([^"]*)")?,(?:"([^"]*)")?', body)
        out[vid] = ([r for t, r, h in words if t != 'I'], [h for t, r, h in words if t != 'D'],
                    sum(t != 'C' for t, r, h in words))
    return title, out


def check_ctm(eval_dir, ctm, head, refs):
    """Hypotheses of one output of one evaluation, tied to what the evaluation scored. out.<ctm> (sorted, [EMPTY] for
    recordings without a hypothesis) must cover exactly the manifest recordings (refs: id -> words) and equal the raw
    CTM per recording; SCTK's alignment of this output (epoch_*_result/out.<ctm>.sgml, titled with this evaluation's
    out.<ctm>) must hold the same hypotheses and references, and its error rate must be the WER the evaluation log
    reports for this output. A truncated, replaced or swapped CTM fails."""
    raw = read_ctm(f'{eval_dir}/{ctm}')
    out = read_ctm(f'{eval_dir}/out.{ctm}')
    if set(out) != set(refs) or not set(raw) <= set(refs):
        raise Invalid(f'{eval_dir}/{ctm}: recordings differ from the manifest')
    bad = [v for v in refs if out[v] != raw.get(v, ['[EMPTY]'])]
    if bad:
        raise Invalid(f'{eval_dir}/{ctm}: {len(bad)} recordings differ between raw and scored CTM, e.g. {bad[:3]}')
    sg = glob.glob(f'{eval_dir}/epoch_*_result/out.{ctm}.sgml')
    if len(sg) != 1:
        raise Invalid(f'{eval_dir}: {len(sg)} SCTK alignments of {ctm}')
    title, ali = read_sgml(sg[0])
    if os.path.normpath(title) != os.path.normpath(f'{eval_dir}/out.{ctm}'):
        raise Invalid(f'{sg[0]}: alignment of {title}')
    low = lambda words: [w.lower() for w in words]  # SCTK lowercases words ([EMPTY] -> [empty])
    bad = [v for v in refs if v not in ali or ali[v][0] != low(refs[v]) or ali[v][1] != low(out[v])]
    if bad or set(ali) != set(refs):
        raise Invalid(f'{sg[0]}: {len(bad)} recordings differ from the manifest or the CTM, e.g. {bad[:3]}')
    wer = 100 * sum(a[2] for a in ali.values()) / sum(len(r) for r in refs.values())
    logged = float(re.findall(WER_LINE.format('test'), read(f'{eval_dir}.log'))[0][list(HEADS).index(head)])
    if abs(wer - logged) > 0.05 + 1e-9:
        raise Invalid(f'{sg[0]}: WER {wer:.2f} differs from the logged {logged:.2f}')
    return raw


def partition(part):
    sp = load_json(f'data/alloc/{part}/split.json')
    test = load_json(f'data/alloc/{part}/N1600_M2/test_info.json')
    pool = load_json(f'data/alloc/{part}/pool_su/test_info.json')
    with open(f'data/alloc/{part}/test_cells.csv') as f:
        cells = dict(list(csv.reader(f))[1:])
    recs = [dict(video=x['video_id'], signer=x['signer'], template=int(x['sentence_id']),
                 ref=x['gloss_sequence'].split(), cell=cells[x['video_id']]) for x in test]
    recs += [dict(video=x['video_id'], signer=x['signer'], template=int(x['sentence_id']),
                  ref=x['gloss_sequence'].split(), cell='pool') for x in pool]
    need(len(recs) == len({r['video'] for r in recs}) == 1000 + 2250, part)
    need(all(r['signer'] in sp['unseen_signers'] for r in recs if r['cell'] == 'pool'), part)
    return sp, recs


def pool_order(part, order, sp):
    if order == 0:
        return sp['pool_order']
    return load_json(f'data/alloc_redraw/{part}/redraw.json')['draws'][f'd{order}']['pool_order']


def group(rec, sp, order_list):
    """shared / omitted / neither for unseen-signer recordings, None for seen signers."""
    if rec['signer'] not in sp['unseen_signers']:
        return None
    t = rec['template']
    if t in sp['eval_seen_templates'] or t in order_list[:300]:
        return 'shared'
    if t in order_list[300:700]:
        return 'omitted'
    need(t in sp['test_unseen_templates'] or t in order_list[700:], t, rec['video'])
    return 'neither'


def score_pair(model, part, order, seed, sp, recs):
    """One row per recording and output with the edits under 800x2 and 400x4."""
    order_list = pool_order(part, order, sp)
    T_E = set(sp['eval_seen_templates'])
    out = []
    per_m = {}
    for m in (2, 4):
        run = run_dir(model, part, m, order, seed)
        train = load_json(f'{manifest(part, m, order)}/train_info.json')
        temps = {int(x['sentence_id']) for x in train}
        need(temps == T_E | set(order_list[:700 if m == 2 else 300]), run, 'templates do not match the pool order')
        need(load_json(f'{manifest(part, m, order)}/test_info.json') == load_json(
            f'data/alloc/{part}/N1600_M2/test_info.json'), run, 'test manifest differs')
        seqs = collections.defaultdict(set)  # training label sequence -> its template ids
        for x in train:
            seqs[x['gloss_sequence']].add(int(x['sentence_id']))
        hyps = {}
        test_refs = {r['video']: r['ref'] for r in recs if r['cell'] != 'pool'}
        pool_refs = {r['video']: r['ref'] for r in recs if r['cell'] == 'pool'}
        for head, ctm in HEADS.items():
            h1 = check_ctm(f'{run}/test_{CKPT}', ctm, head, test_refs)
            h2 = check_ctm(f'{run}/test_poolsu_{CKPT}', ctm, head, pool_refs)
            hyps[head] = {**h1, **h2}
        per_m[m] = (hyps, seqs)
    for r in recs:
        g = group(r, sp, order_list)
        ref = ' '.join(r['ref'])
        # the reference sequence is a training label of another template id in either allocation (score_pool.py's
        # cross-template sensitivity check)
        xm = any(per_m[m][1].get(ref, set()) - {r['template']} for m in (2, 4))
        for head in HEADS:
            row = dict(model=model, part=part, order=order, seed=seed, head=head, readout=READOUT[model][head],
                       video=r['video'], signer=r['signer'],
                       template=r['template'], cell=r['cell'], group=g, su=r['signer'] in sp['unseen_signers'],
                       n=len(r['ref']), xmatch=xm)
            for m in (2, 4):
                hyp = per_m[m][0][head].get(r['video'], [])
                row[f'err{m}'] = align(r['ref'], hyp)[0]
                row[f'exact{m}'] = hyp == r['ref']
                row[f'tsm{m}'] = ' '.join(hyp) in per_m[m][1]
                row[f'missing{m}'] = r['video'] not in per_m[m][0][head]
            out.append(row)
    return out


def endpoint_mask(df, e):
    if e.endswith('_noxm'):  # sensitivity: without recordings whose label is a training label of another template
        return endpoint_mask(df, e[:-5]) & ~df.xmatch
    if e in CELLS:
        return df.cell == CELLS[e]
    if e == 'pooled':
        return df.cell != 'pool'
    sets = {'shared': ['shared'], 'omitted': ['omitted'], 'neither': ['neither'], 'su550': ['shared', 'neither'],
            'su800': ['shared', 'omitted'], 'su950': ['shared', 'omitted', 'neither']}[e]
    return df.su & df.group.isin(sets)


# family: the exact set of pairs (model, part, order, seed) it must contain; a family with a missing pair is not
# summarized (unless --allow-partial, then marked _PARTIAL)
FAMILIES = {
    'cosign': {('CoSign', p, 0, s) for p in PARTS for s in (123, 7)},
    'conformer123': {('Conformer', p, 0, 123) for p in PARTS},
    'conformer7': {('Conformer', p, 0, 7) for p in PARTS},
    'redraw': {('CoSign', p, o, 123) for p in PARTS for o in (0, 1, 2)},
    'redraw_new': {('CoSign', p, o, 123) for p in PARTS for o in (1, 2)},
}
ENDPOINTS += [f'{e}_noxm' for e in ['shared', 'omitted', 'neither', 'su550', 'su800', 'su950']]
SU_ENDPOINTS += [e for e in ENDPOINTS if e.endswith('_noxm')]


def stream(*key):
    """Random stream of one interval, keyed by (family, output, endpoint, kind): an interval does not change when
    endpoints or families are added or reordered."""
    return np.random.default_rng([20261214, zlib.crc32('|'.join(map(str, key)).encode())])


def bootstrap(sub, keys, signers, n_boot, rng, crossed):
    """Percentile interval of the mean paired difference. sub: rows of one family, output and endpoint."""
    temps = np.array(sorted(sub.template.unique()))
    t_idx = {t: i for i, t in enumerate(temps)}
    k_idx = {k: i for i, k in enumerate(keys)}
    s_idx = {(p, s): i for p in signers for i, s in enumerate(signers[p])}
    A = np.zeros((len(temps), len(keys), 3, 2))
    agg = sub.assign(d=sub.err4 - sub.err2).groupby(['template', 'part', 'order', 'seed', 'signer'])[['d', 'n']].sum()
    for (t, p, o, se, s), (d, n) in agg.iterrows():
        need(not crossed or (p, s) in s_idx, p, s, 'not an unseen signer of the partition')
        A[t_idx[t], k_idx[(p, o, se)], s_idx.get((p, s), 0)] += (d, n)  # seen signers: slot 0, summed anyway
    part_of = [PARTS.index(k[0]) for k in keys]
    est = []
    for start in range(0, n_boot, 500):
        b = min(500, n_boot - start)
        w = rng.multinomial(len(temps), np.full(len(temps), 1 / len(temps)), size=b).astype(float)  # (b, T)
        x = np.einsum('bt,tksv->bksv', w, A)  # (b, K, 3, 2)
        if crossed:
            u = np.stack([rng.multinomial(3, [1 / 3] * 3, size=b) for _ in PARTS], axis=1).astype(float)  # (b, P, 3)
            x = x * u[:, part_of, :, None]
        x = x.sum(2)
        est.append((100 * x[..., 0] / x[..., 1]).mean(1))
    est = np.concatenate(est)
    return np.percentile(est, [2.5, 97.5])


def frame(rows, columns):
    """DataFrame of rows; with no rows, an empty one with the given columns (so its CSV has a header)."""
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)


def threshold(gain, loss):
    """Break-even of the paper (allocation_checks.breakeven, score_pool.mixtures): gain = how much better 400x4 is on
    the templates it trains (T_E / shared), loss = how much worse on the others (T_U / omitted). 400x4 is better when
    the share of the trained templates exceeds loss / (gain + loss), i.e. when the share of the others is below
    gain / (gain + loss). Returns (status, share of the trained templates at the break-even). Status: interior
    (gain, loss > 0), never / always (dominance, ties included as in the paper), reversed (gain, loss < 0: 400x4
    better below the share)."""
    if gain <= 0 and loss >= 0:
        return 'never', np.nan
    if gain >= 0 and loss <= 0:
        return 'always', np.nan
    return ('interior' if gain > 0 else 'reversed'), loss / (loss + gain)


def breakeven_rows(w, key, fam):
    """w: WER per allocation and endpoint (Series with ('wer2'|'wer4', endpoint) index) of one pair or of a family
    mean (the paper's headline uses the mean cell WERs of its runs)."""
    rows = []
    # p*: share of T_E templates (paper Table S-breakeven); q_O*: share of omitted templates (paper Table 8)
    for name, s_end, u_end in [('p_star_unseen', 'SUTE', 'SUTU'), ('p_star_seen', 'SETE', 'SETU'),
                               ('qO_star', 'shared', 'omitted')]:
        gain = w[('wer2', s_end)] - w[('wer4', s_end)]
        loss = w[('wer4', u_end)] - w[('wer2', u_end)]
        status, value = threshold(gain, loss)
        if name == 'qO_star':
            value = 1 - value
        rows.append(dict(zip(['family', 'model', 'part', 'order', 'seed', 'head'], (fam,) + key), quantity=name,
                         gain=gain, loss=loss, status=status, value=value))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--redraw', action='store_true', help='also score the runs on the new pool orders')
    ap.add_argument('--allow-partial', action='store_true',
                    help='continue if a pair cannot be scored; summarize incomplete families, marked _PARTIAL')
    ap.add_argument('--boot', type=int, default=10000)
    ap.add_argument('--out', default='work_dir/alloc_redraw/analysis')
    args = ap.parse_args()
    if args.boot < 1000:
        ap.error('--boot must be at least 1000')
    specs = [('CoSign', p, 0, s) for p in PARTS for s in (123, 7)] + [('Conformer', p, 0, s) for p in PARTS for s in (123, 7)]
    if args.redraw:
        specs += [('CoSign', p, d, 123) for d in (1, 2) for p in PARTS]
    rows, skipped, sps = [], [], {}
    for p in PARTS:
        sps[p] = partition(p)
    for model, p, o, s in specs:
        recs = sps[p][1]
        n_test, n_pool = sum(r['cell'] != 'pool' for r in recs), sum(r['cell'] == 'pool' for r in recs)
        why = []
        for m in (2, 4):
            r = run_dir(model, p, m, o, s)
            w = check_run(r, n_test, n_pool, reports_updates(model, o, s))
            if w:
                why.append(f'{r}: {w}')
        if why:
            skipped.append(why)
            continue
        rows += score_pair(model, p, o, s, *sps[p])
    for why in skipped:
        print('not scored:', '; '.join(why))
    if skipped and not args.allow_partial:
        sys.exit(f'{len(skipped)} pair(s) could not be scored; nothing written (use --allow-partial to continue anyway)')
    if not rows:
        sys.exit('no pair could be scored; nothing written')
    out = os.path.normpath(args.out)  # all outputs are written to a new staging folder first, then moved together
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    stage = tempfile.mkdtemp(prefix=os.path.basename(out) + '.staging-', dir=os.path.dirname(out) or '.')
    df = pd.DataFrame(rows)
    df.to_pickle(f'{stage}/edits.pkl')
    miss = df[['missing2', 'missing4']].sum()
    print(f'recordings without a hypothesis line (scored as empty): 800x2 {miss.missing2}, 400x4 {miss.missing4}')

    # per pair (full precision; round only for the manuscript)
    pairs = []
    for (model, p, o, s, head), g in df.groupby(['model', 'part', 'order', 'seed', 'head']):
        for e in ENDPOINTS:
            x = g[endpoint_mask(g, e)]
            n = x.n.sum()
            pairs.append(dict(model=model, part=p, order=o, seed=s, head=head, readout=READOUT[model][head],
                              endpoint=e, tokens=n, recordings=len(x), templates=x.template.nunique(),
                              edits2=x.err2.sum(), edits4=x.err4.sum(),
                              wer2=100 * x.err2.sum() / n, wer4=100 * x.err4.sum() / n,
                              delta=100 * (x.err4.sum() - x.err2.sum()) / n))
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(f'{stage}/pairs.csv', index=False)

    # per signer and test cell (the signer-level directions of the paper)
    sig = df[df.cell != 'pool'].groupby(['model', 'part', 'order', 'seed', 'head', 'signer', 'cell'])[
        ['n', 'err2', 'err4']].sum().reset_index().rename(columns={'n': 'tokens', 'err2': 'edits2', 'err4': 'edits4'})
    sig['wer2'] = 100 * sig.edits2 / sig.tokens
    sig['wer4'] = 100 * sig.edits4 / sig.tokens
    sig['delta'] = sig.wer4 - sig.wer2
    sig.to_csv(f'{stage}/by_signer.csv', index=False)

    # per family
    summ, by_part, be = [], [], []
    have = set(df.groupby(['model', 'part', 'order', 'seed']).groups)
    fam_sel = {}
    wide = pairs.set_index(['model', 'part', 'order', 'seed', 'head', 'endpoint'])[['wer2', 'wer4']].unstack('endpoint')
    for fam, want in FAMILIES.items():
        if not args.redraw and fam.startswith('redraw'):
            continue
        got = want & have
        if not got:
            continue
        if got != want:
            print(f'family {fam}: {len(got)} of {len(want)} pairs scored' + ('' if args.allow_partial else ', not summarized'))
            if not args.allow_partial:
                continue
            fam = f'{fam}_PARTIAL'
        fam_sel[fam] = got
        sel = got.__contains__
        keys = sorted({k[1:] for k in got}, key=lambda k: (k[1], PARTS.index(k[0]), -k[2]))
        fam_df = df[[sel(k) for k in zip(df.model, df.part, df.order, df.seed)]]
        signers = {p: sorted(sps[p][0]['unseen_signers']) for p in PARTS}
        model = next(iter(got))[0]
        for head in HEADS:
            for e in ENDPOINTS:
                pr = pairs[(pairs['head'] == head) & (pairs.endpoint == e)]
                pr = pr[[sel(k) for k in zip(pr.model, pr.part, pr.order, pr.seed)]].set_index(['part', 'order', 'seed'])
                d = pr.delta.loc[keys]
                sub = fam_df[(fam_df['head'] == head) & endpoint_mask(fam_df, e)]
                ci = bootstrap(sub, keys, signers, args.boot, stream(fam, head, e, 'template'), crossed=False)
                cc = bootstrap(sub, keys, signers, args.boot, stream(fam, head, e, 'crossed'), crossed=True) \
                    if e in SU_ENDPOINTS else [np.nan] * 2
                lopo = [d[[k for k in keys if k[0] != p]].mean() for p in PARTS if any(k[0] == p for k in keys)]
                rec = dict(family=fam, head=head, readout=READOUT[model][head], endpoint=e, pairs=len(keys),
                           wer2=pr.wer2.loc[keys].mean(), wer4=pr.wer4.loc[keys].mean(), delta=d.mean(),
                           ci_lo=ci[0], ci_hi=ci[1], crossed_lo=cc[0], crossed_hi=cc[1], lopo_min=min(lopo),
                           lopo_max=max(lopo), pair_min=d.min(), pair_max=d.max(), n_neg=int((d < 0).sum()),
                           n_pos=int((d > 0).sum()), n_zero=int((d == 0).sum()))
                for o in sorted({k[1] for k in keys}):
                    rec[f'mean_order{o}'] = d[[k for k in keys if k[1] == o]].mean()
                for s in sorted({k[2] for k in keys}):
                    rec[f'mean_seed{s}'] = d[[k for k in keys if k[2] == s]].mean()
                summ.append(rec)
                # partition x order table: per partition, its pairs' differences by order,
                # the range and SD across them and the mean over the new orders (> 0)
                for p in PARTS:
                    kp = [k for k in keys if k[0] == p]
                    if not kp:
                        continue
                    dp = d[kp]
                    row = dict(family=fam, head=head, endpoint=e, part=p, pairs=len(kp), mean=dp.mean(),
                               min=dp.min(), max=dp.max(), sd=dp.std(ddof=1) if len(kp) > 1 else np.nan,
                               mean_new_orders=d[[k for k in kp if k[1] > 0]].mean() if any(k[1] > 0 for k in kp)
                               else np.nan, n_neg=int((dp < 0).sum()), n_pos=int((dp > 0).sum()),
                               n_zero=int((dp == 0).sum()))
                    for k in kp:
                        row[f'delta_order{k[1]}_seed{k[2]}'] = d[k]
                    by_part.append(row)
            # break-even shares: headline from the family's mean WERs, and per pair
            fam_w = wide.loc[[(model,) + k + (head,) for k in keys]]
            be += breakeven_rows(fam_w.mean(), (model, 'all', 'all', 'all', head), fam)
            for idx, w in fam_w.iterrows():
                be += breakeven_rows(w, idx, fam)
    summ = frame(summ, ['family', 'head', 'readout', 'endpoint', 'pairs', 'delta'])
    summ.to_csv(f'{stage}/summary.csv', index=False)
    frame(by_part, ['family', 'head', 'endpoint', 'part', 'pairs', 'mean']).to_csv(f'{stage}/by_partition.csv', index=False)
    frame(be, ['family', 'model', 'part', 'order', 'seed', 'head', 'quantity', 'gain', 'loss', 'status', 'value']
          ).to_csv(f'{stage}/breakeven.csv', index=False)

    # exact-sequence diagnostics (recordings, pooled over the pairs of each family)
    ex = []
    for fam, got in fam_sel.items():
        f = df[[k in got for k in zip(df.model, df.part, df.order, df.seed)]]
        for head in HEADS:
            for e in ['SUTE', 'SUTU', 'omitted']:
                x = f[(f['head'] == head) & endpoint_mask(f, e)]
                if len(x) == 0:
                    continue
                for m in (2, 4):
                    ex.append(dict(family=fam, head=head, endpoint=e, alloc=f'M{m}', recordings=len(x),
                                   exact_pct=100 * x[f'exact{m}'].mean(), tsm_pct=100 * x[f'tsm{m}'].mean(),
                                   wrong_tsm_pct=100 * (x[f'tsm{m}'] & ~x[f'exact{m}']).mean()))
    frame(ex, ['family', 'head', 'endpoint', 'alloc', 'recordings', 'exact_pct', 'tsm_pct', 'wrong_tsm_pct']
          ).to_csv(f'{stage}/exact.csv', index=False)
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(stage):
        os.replace(f'{stage}/{f}', f'{out}/{f}')
    os.rmdir(stage)

    if len(summ):
        show = summ[summ['head'] == 'BiLSTM'][['family', 'endpoint', 'pairs', 'wer2', 'wer4', 'delta', 'ci_lo', 'ci_hi',
                                            'crossed_lo', 'crossed_hi', 'lopo_min', 'lopo_max', 'n_neg', 'n_pos',
                                            'n_zero']]
        with pd.option_context('display.width', 200, 'display.max_rows', 300):
            print(show.round(2).to_string(index=False))
    else:
        print('no complete family; per-pair results only (pairs.csv)')


if __name__ == '__main__':
    main()
