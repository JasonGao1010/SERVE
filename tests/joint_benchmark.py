"""Check one trained field against both fixed performance comparators on the same Dev sequences."""
import argparse
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from response_comparison import paired_scores, measure, p


def compare(run):
    root = run.parent
    paths = {"historical":"unified-init-dev","intrinsic":"intrinsic-migrated-dev","field":run.name}
    ap,hits,ids,_,n,_ = paired_scores(root,paths)
    scans = p.Scans()
    labels = [r["targets"][r["targets"]>=0] for r in scans]
    offsets = np.r_[0,np.cumsum([len(x) for x in labels])]
    labels = np.concatenate(labels)
    bounds = np.flatnonzero(np.r_[True,np.diff([r["sequence"] for r in scans.records])!=0,True])
    slices = [slice(offsets[a],offsets[b]) for a,b in zip(bounds,bounds[1:])]
    draws = np.vstack([np.ones(n,int),np.random.default_rng(p.SEED).multinomial(n,np.full(n,1/n),1000)])
    recall = {key:p.resampled_strict_recall(np.load(root/path/"scores.npy",mmap_mode="r"),labels,slices,draws)
              for key,path in paths.items()}
    out = {}
    for ref in ("historical","intrinsic"):
        sets = {}
        for budget,mask in hits["field"].items():
            before = np.unique(ids[hits[ref][budget] & (ids>0)])
            after = np.unique(ids[mask & (ids>0)])
            sets[budget] = dict(gained=np.setdiff1d(after,before).tolist(),lost=np.setdiff1d(before,after).tolist())
        out[ref] = dict(ap=measure(ap["field"]-ap[ref]),strict_recall=measure(recall["field"]-recall[ref]),instances=sets)
    p.write_json(run/"two-references.json",out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    with threadpool_limits(limits=1):
        compare(parser.parse_args().run)
