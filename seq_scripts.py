import os
import csv
import pdb
import sys
import copy
import traceback
import torch
import numpy as np
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
import matplotlib.pyplot as plt
import cv2
from evaluation.slr_eval.wer_calculation import evaluate

def seq_train(loader, model, optimizer, device, epoch_idx, recoder, fail_on_nonfinite=False):
    model.train()
    loss_value = []
    skipped = 0  # batches skipped because of a non-finite loss
    # optional linear learning-rate warm-up (per iteration) and gradient-norm clipping
    warmup = optimizer.optim_dict.get('warmup_epochs', 0) * len(loader)
    clip = optimizer.optim_dict.get('clip_grad_norm')

    for batch_idx, data in enumerate(tqdm(loader)):
        step = epoch_idx * len(loader) + batch_idx
        if step < warmup:
            for group in optimizer.optimizer.param_groups:
                group['lr'] = group['initial_lr'] * (step + 1) / warmup
        data = device.dict_data_to_device(data)
        ret_dict = model(data)

        loss, loss_details = model.get_loss(ret_dict, data)
        if np.isinf(loss.item()) or np.isnan(loss.item()):
            print(data['origin_info'])
            skipped += 1
            # CTC needs at least (glosses + adjacent repeats) output steps per sample
            feat_len = ret_dict['feat_len'].tolist()
            lab_len = data['label_lgt'].tolist()
            labels = data['label'].tolist()
            repeats, start = [], 0
            for n in lab_len:
                seq = labels[start:start + n]
                repeats.append(sum(a == b for a, b in zip(seq, seq[1:])))
                start += n
            bad = [k for k, v in loss_details.items() if not np.isfinite(v.item())]
            ids = [str(info).split('|')[0] for info in data['origin_info']]
            recoder.print_log(f'\tSKIP epoch {epoch_idx} batch {batch_idx}: ids {ids} out_len {feat_len} '
                              f'glosses {lab_len} repeats {repeats} non-finite {bad}', print_time=False)
            if fail_on_nonfinite:
                raise RuntimeError(f'non-finite loss in epoch {epoch_idx}, batch {batch_idx}')
            continue
        optimizer.zero_grad()
        loss.backward()
        if clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=fail_on_nonfinite)
        optimizer.step()

        loss_value.append(loss.item())
        if batch_idx % recoder.log_interval == 0:
            recoder.print_log(
                f'\tEpoch: {epoch_idx}, Batch({batch_idx}/{len(loader)}) done. Loss: {loss.item():.2f}  lr:{optimizer.optimizer.param_groups[0]["lr"]:.6f}'
            )
            recoder.print_log(
                "\t"
                + ", ".join([f"{k}: {v.item():.2f}" for k, v in loss_details.items()])
            )
    optimizer.scheduler.step()
    recoder.print_log('\tMean training loss: {:.10f}.'.format(np.mean(loss_value)))
    recoder.print_log(f'\tSkipped batches (non-finite loss): {skipped}/{len(loader)}; optimizer updates: {len(loss_value)}')
    return loss_value

def seq_eval(
    cfg, loader, model, device, mode, epoch, work_dir, recoder, task, evaluate_tool="python"
):
    model.eval()
    total_info = []
    total_sent_fusion = []
    total_sent_conv_fusion = []
    for batch_idx, data in enumerate(tqdm(loader)):
        recoder.record_timer("device")
        data = device.dict_data_to_device(data)
        with torch.no_grad():
            ret_dict = model(data)

        total_info += [file_name.split("|")[0] for file_name in data['origin_info']]
        total_sent_fusion += ret_dict['recognized_sents_fusion']
        total_sent_conv_fusion += ret_dict['conv_sents_fusion']
    python_eval = True if evaluate_tool == "python" else False
    write2file(
        work_dir + "output-hypothesis-fusion-{}.ctm".format(mode), total_info, total_sent_fusion
    )
    write2file(
        work_dir + "output-hypothesis-conv-fusion-{}.ctm".format(mode), total_info, total_sent_conv_fusion
    )
    if mode == 'test' and task in ('si', 'us'):
        # the SignEval 2025 test labels are hidden: write the submission file instead of scoring
        csv_file = f'{work_dir}test.csv'
        if task == 'us':
            ctm_file = f'{work_dir}output-hypothesis-conv-fusion-test.ctm'
        elif task == 'si':
            ctm_file = f'{work_dir}output-hypothesis-fusion-test.ctm'
        with open(ctm_file, "r", encoding="utf-8") as file:
            lines = file.readlines()
        data = {}
        for line_idx, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) >= 5:  
                id = parts[0]  
                word = parts[4]  
                if id not in data:
                    data[id] = []
                data[id].append(word)

        data = dict(sorted(data.items(), key=lambda item: int(item[0])))

        with open(csv_file, "w", newline='', encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["id", "gloss"])
            for id, words in data.items():
                gloss = " ".join(words)
                writer.writerow([id, gloss])
        return csv_file
    else:
        conv_ret_fusion, lstm_ret_fusion = 100.0, 100.0
        try:
            lstm_ret_fusion = evaluate(
                prefix=work_dir,
                mode=mode,
                output_file="output-hypothesis-fusion-{}.ctm".format(mode),
                evaluate_dir=cfg.dataset_info['evaluation_dir'],
                evaluate_prefix=cfg.dataset_info['evaluation_prefix'],
                output_dir="epoch_{}_result/".format(epoch),
                python_evaluate=python_eval,
                triplet=True,
            )
            conv_ret_fusion = evaluate(
                prefix=work_dir,
                mode=mode,
                output_file="output-hypothesis-conv-fusion-{}.ctm".format(mode),
                evaluate_dir=cfg.dataset_info['evaluation_dir'],
                evaluate_prefix=cfg.dataset_info['evaluation_prefix'],
                output_dir="epoch_{}_result/".format(epoch),
                python_evaluate=python_eval,
                # triplet=True,
            )
        except Exception:
            # stop on a scoring failure instead of reporting 100% WER
            traceback.print_exc()
            raise
        recoder.print_log(
            f"Epoch {epoch}, {mode} Conv1D WER: {conv_ret_fusion: 2.2f}%, BiLSTM WER: {lstm_ret_fusion: 2.2f}%", f"{work_dir}/{mode}.txt"
        )
        # dev WER for best-checkpoint selection: the better read-out, or Conv1D alone (dev_select: conv)
        if getattr(cfg, 'dev_select', 'min') == 'conv':
            return conv_ret_fusion
        return min([conv_ret_fusion, lstm_ret_fusion])       

def write2file(path, info, output):
    filereader = open(path, "w")
    for sample_idx, sample in enumerate(output):
        for word_idx, word in enumerate(sample):
            filereader.writelines(
                "{} 1 {:.2f} {:.2f} {}\n".format(
                    info[sample_idx],
                    word_idx * 1.0 / 100,
                    (word_idx + 1) * 1.0 / 100,
                    word[0],
                )
            )
