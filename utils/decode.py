import os
import pdb
import time
import torch
import numpy as np
from itertools import groupby
import torch.nn.functional as F

try:
    import ctcdecode
except ImportError:  # fall back to a pure-python prefix beam search (no LM), see PrefixBeamDecoder
    ctcdecode = None


class PrefixBeamDecoder(object):
    """Drop-in for ctcdecode.CTCBeamDecoder without a language model (same beam/cutoff defaults)."""

    def __init__(self, beam_width=10, blank_id=0, cutoff_top_n=40):
        self.beam_width = beam_width
        self.blank_id = blank_id
        self.cutoff_top_n = cutoff_top_n

    def _decode_one(self, log_probs):
        # beams: prefix -> (log p ending in blank, log p ending in non-blank)
        beams = {(): (0.0, -np.inf)}
        for t in range(log_probs.shape[0]):
            lp = log_probs[t]
            top = np.argsort(lp)[::-1][:self.cutoff_top_n]
            nxt = {}

            def add(prefix, pb, pnb):
                ob, onb = nxt.get(prefix, (-np.inf, -np.inf))
                nxt[prefix] = (np.logaddexp(ob, pb), np.logaddexp(onb, pnb))

            for prefix, (pb, pnb) in beams.items():
                total = np.logaddexp(pb, pnb)
                for c in top:
                    p = lp[c]
                    if c == self.blank_id:
                        add(prefix, total + p, -np.inf)
                    elif prefix and prefix[-1] == c:
                        add(prefix, -np.inf, pnb + p)           # repeat collapses
                        add(prefix + (c,), -np.inf, pb + p)     # repeat separated by blank
                    else:
                        add(prefix + (c,), -np.inf, total + p)
            beams = dict(sorted(nxt.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:self.beam_width])
        best = max(beams.items(), key=lambda kv: np.logaddexp(*kv[1]))[0]
        return list(best)

    def decode(self, probs, seq_lens):
        log_probs = torch.log(probs.clamp_min(1e-30)).numpy()
        results = [self._decode_one(log_probs[b, :int(seq_lens[b])]) for b in range(len(log_probs))]
        max_len = max([len(r) for r in results] + [1])
        beam_result = torch.zeros(len(results), 1, max_len, dtype=torch.long)
        out_seq_len = torch.zeros(len(results), 1, dtype=torch.long)
        for b, r in enumerate(results):
            beam_result[b, 0, :len(r)] = torch.tensor(r, dtype=torch.long)
            out_seq_len[b, 0] = len(r)
        return beam_result, None, None, out_seq_len


class Decode(object):
    def __init__(self, gloss_dict, num_classes, search_mode, blank_id=0, merge_repeats=True):
        self.i2g_dict = {int(k): v['gloss'] for k, v in gloss_dict['id2gloss'].items()}
        # As in the original code, adjacent equal glosses are merged again after the beam search, which turns a
        # decoded "A A" (A, blank, A) into "A"; merge_repeats=False keeps the beam output as decoded.
        self.merge_repeats = merge_repeats
        self.g2i_dict = {k: int(v['index']) for k, v in gloss_dict['gloss2id'].items()}
        self.num_classes = num_classes
        self.search_mode = search_mode
        self.blank_id = blank_id
        vocab = [chr(x) for x in range(20000, 20000 + num_classes)]
        if ctcdecode is not None:
            self.ctc_decoder = ctcdecode.CTCBeamDecoder(vocab, beam_width=10, blank_id=blank_id,
                                                        num_processes=10)
        else:
            print("ctcdecode not installed, using the pure-python prefix beam search")
            self.ctc_decoder = PrefixBeamDecoder(beam_width=10, blank_id=blank_id)

    def decode(self, nn_output, vid_lgt, batch_first=True, probs=False):
        if not batch_first:
            nn_output = nn_output.permute(1, 0, 2)
        if self.search_mode == "max":
            return self.MaxDecode(nn_output, vid_lgt)
        else:
            return self.BeamSearch(nn_output, vid_lgt, probs)

    def BeamSearch(self, nn_output, vid_lgt, probs=False):
        '''
        CTCBeamDecoder Shape:
                - Input:  nn_output (B, T, N), which should be passed through a softmax layer
                - Output: beam_resuls (B, N_beams, T), int, need to be decoded by i2g_dict
                          beam_scores (B, N_beams), p=1/np.exp(beam_score)
                          timesteps (B, N_beams)
                          out_lens (B, N_beams)
        '''
        if not probs:
            nn_output = nn_output.softmax(-1).cpu()
        vid_lgt = vid_lgt.cpu()
        beam_result, beam_scores, timesteps, out_seq_len = self.ctc_decoder.decode(nn_output, vid_lgt)
        ret_list = []
        for batch_idx in range(len(nn_output)):
            first_result = beam_result[batch_idx][0][:out_seq_len[batch_idx][0]]
            if len(first_result) != 0 and self.merge_repeats:
                first_result = torch.stack([x[0] for x in groupby(first_result)])
            ret_list.append([(self.i2g_dict[int(gloss_id)], idx) for idx, gloss_id in
                             enumerate(first_result)])
        return ret_list

    def MaxDecode(self, nn_output, vid_lgt):
        index_list = torch.argmax(nn_output, axis=2)
        batchsize, lgt = index_list.shape
        ret_list = []
        for batch_idx in range(batchsize):
            group_result = [x[0] for x in groupby(index_list[batch_idx][:vid_lgt[batch_idx]])]
            filtered = [*filter(lambda x: x != self.blank_id, group_result)]
            if len(filtered) > 0:
                max_result = torch.stack(filtered)
                max_result = [x[0] for x in groupby(max_result)]
            else:
                max_result = filtered
            ret_list.append([(self.i2g_dict[int(gloss_id)], idx) for idx, gloss_id in
                             enumerate(max_result)])
        return ret_list
