"""Matched normal-only appearance fits and retrieval on the independent enrollment slots."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train
from train import p


@torch.no_grad()
def assess(model, enrollment, held, seed):
    x, label = held
    bank = train.sampled_appearance(model,enrollment[0].flatten(0,1))
    query = torch.cat([train.sampled_appearance(model,frame) for frame in x])
    similarity = query @ bank.T
    ordered = torch.argsort(similarity,dim=1,descending=True,stable=True)[:,:4]
    neighbors = enrollment[1].flatten()[ordered]
    label = label.flatten()
    accuracy = {}
    for c in enrollment[1].unique().tolist():
        sel = label == c
        if c >= 0 and sel.any():
            accuracy[c] = dict(queries=int(sel.sum()), hit=int((neighbors[sel,0]==c).sum()),
                               four=int((neighbors[sel]==c).any(1).sum()))
    gram_loss, raw_dist, embedded_dist = [], [], []
    frame = torch.arange(4,device=query.device).repeat_interleave(64)
    for step in range(32):
        sampled, y = train.appearance_draw(held,seed+1,step)
        native = torch.nn.functional.normalize(sampled[:,:model.native_width],dim=1)
        a = train.sampled_appearance(model,sampled)
        native = native @ native.T
        similarity = a @ a.T
        valid = (y[:,None]>=0) & (y>=0) & (frame[:,None]<frame)
        same = y[:,None]==y
        gram_loss.append(float(((similarity-native*same)[valid]**2).mean()))
        raw_dist.append((1-native[valid & same]).cpu().numpy())
        embedded_dist.append((1-similarity[valid & same]).cpu().numpy())
    return dict(covered_classes=accuracy, mapped_queries=int((label>=0).sum()),
                macro_accuracy=float(np.mean([e["hit"]/e["queries"] for e in accuracy.values()])),
                kernel_mse=float(np.mean(gram_loss)),
                within_class_spearman=float(spearmanr(np.concatenate(raw_dist),np.concatenate(embedded_dist)).statistic))


def main(output):
    if output.exists():
        raise FileExistsError(output)
    p.configure_runtime()
    init = p.ROOT/"assets/runs/metric-normal/initial.pt"
    host = p.FrozenHost()
    fit, probe, _ = p.normal_populations()
    enrollment, _, optimizer = train.normal_fit_groups(fit)
    enrolled = [enrollment[i] for i in np.linspace(0,len(enrollment)-1,8,dtype=int)]
    fit_frames = [(f,r) for f,r in optimizer if f<210 and f%10 in (3,6)]
    held_frames = [(f,r) for f,r in probe if f in (219,249,279,309)]
    started = time.perf_counter()
    data = train.normal_appearance_samples(host,fit_frames)
    bank = train.normal_appearance_samples(host,enrolled,stride=64)
    held = train.normal_appearance_samples(host,held_frames)
    report = dict(initial=p.digest(init), fit_frames=[f for f,_ in fit_frames], seed=206,
                  preparation_seconds=time.perf_counter()-started, endpoints={})
    for mode in ("initial","local","class","kernel"):
        model = train.load_model(init)
        if mode == "initial":
            # The vectorized sampled branch must reproduce the original production enrollment.
            expected = model.appearance_memory.bank
            actual = train.sampled_appearance(model,bank[0].flatten(0,1))
            torch.testing.assert_close(actual.double(),expected,rtol=0,atol=2.e-6)
            assert torch.equal(bank[1].flatten(),model.appearance_memory.classes)
        fit_report = train.fit_appearance_kernel(model,data,206,mode) if mode!="initial" else {}
        report["endpoints"][mode] = dict(held=assess(model,bank,held,206), fit=fit_report)
    report["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
    p.write_json(output,report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    main(parser.parse_args().output)
