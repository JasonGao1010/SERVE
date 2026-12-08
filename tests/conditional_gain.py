"""Can source observations predict the score gain of an independently enrolled template forecast?"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, xlogy
from threadpoolctl import threadpool_limits

from predictive_evidence import (blend, count_bin, enrollment_laws, fit_source_law, measure,
                                 p, scalar_gate, source_semantics, tail)


FEATURES = ('host_entropy', 'forecast_TV', 'entropy_difference', 'block_sensitivity',
            'host_mass_registered', 'log_reference_effective_size', 'absolute_physical_agreement')
ARMS = ('template', 'blend')


def read_cohort(path):
    meta = json.loads(path.with_suffix('.json').read_text())
    if meta['checkpoint'] != p.digest(tail.ANCHOR):
        raise ValueError('The sampling anchor changed')
    with np.load(path) as archive:
        names = ('split', 'frame', 'slot', 'ordinary', 'ordinary_weight', 'label', 'peer_valid',
                 'peer_label', 'measured', 'peer_measured', 'host_prob', 'context', 'ids',
                 'attention', 'physical_prior', *tail.STRATA)
        d = {name: archive[name] for name in names}
    d['union_weight'] = 1 / tail.inclusion_probability(d, meta['frames'])
    return d


def entropy(law):
    return -xlogy(law, law).sum(1)


def weighted_quantiles(x, weight):
    order = np.argsort(x)
    cdf = np.cumsum(weight[order]) / weight.sum()
    return np.interp([.25, .5, .75], cdf, x[order])


def ridge_fit(x, y, weight):
    # Weighted least squares targets conditional expected *untrimmed* log gain.
    # Slopes are on a training-SD scale, with the prechosen ridge penalty 0.05.
    w = weight / weight.sum()
    location = w @ x
    scale = np.maximum(np.sqrt(w @ (x - location) ** 2), 1.e-8)
    z = (x - location) / scale
    intercept = w @ y
    beta = np.linalg.solve((z.T * w) @ z + .05 * np.eye(z.shape[1]), (z.T * w) @ (y - intercept))
    return location, scale, intercept, beta


def block_interval(values, weights, blocks, draws):
    if not len(values):
        return None
    numer = np.bincount(blocks, weights=weights * values, minlength=draws.max()+1)
    denom = np.bincount(blocks, weights=weights, minlength=len(numer))
    den = denom[draws].sum(1)
    resampled = numer[draws].sum(1)[den > 0] / den[den > 0]
    return [float(numer.sum() / denom.sum()), *np.quantile(resampled, [.025, .975]).tolist()]


def summarize(selection, pred, gain, weights, blocks, draws, cuts):
    take = np.flatnonzero(selection)
    w, x, y, b = weights[take], pred[take], gain[take], blocks[take]
    if not len(take):
        return {'rows': 0}
    def paired(v, mask):
        return block_interval(v[mask], w[mask], b[mask], draws)
    all_rows = np.ones(len(x), bool)
    use = x > 0
    policy = y * use
    def cell(mask):
        if not mask.any():
            return {'rows': 0}
        return dict(rows=int(mask.sum()), fraction=float(w[mask].sum()/w.sum()),
                    predicted=float(np.average(x[mask], weights=w[mask])), observed=paired(y, mask))
    band = np.searchsorted(cuts, x, side='right')
    mx = np.average(x, weights=w)
    var = np.average((x - mx) ** 2, weights=w)
    return dict(rows=len(take), always=paired(y, all_rows), predicted=float(mx),
                selected=cell(use), policy_vs_source=paired(policy, all_rows),
                policy_vs_always=paired(policy-y, all_rows), quartiles=[cell(band == j) for j in range(4)],
                calibration_slope=float(np.average((x-mx)*y, weights=w)/var) if var>1.e-14 else None,
                forecast_mse=float(np.average((x-y)**2, weights=w)),
                policy_by_time_block=[float(np.average(policy[b==k], weights=w[b==k])) if np.any(b==k) else None
                                      for k in range(draws.max()+1)])


def evaluate(cohort, existing, output, independent=None):
    if output.exists():
        raise FileExistsError(output)
    data = read_cohort(cohort)
    enroll = np.flatnonzero((data['split'] == 0) & data['ordinary'] & (data['label'] >= 0))
    enroll_blocks = data['frame'][enroll] // 70
    classes = data['host_prob'].shape[1]
    pooled, profiles, host_groups = enrollment_laws(data, enroll, classes)
    dropped = [enrollment_laws(data, enroll[enroll_blocks != k], classes)[1] for k in np.unique(enroll_blocks)]
    enrolled_classes = np.bincount(data['label'][enroll], minlength=classes)
    enroll_ids = data['ids'][enroll].ravel()
    eweight = np.repeat(data['ordinary_weight'][enroll], 4)
    mass = np.bincount(enroll_ids, weights=eweight, minlength=len(profiles))
    squares = np.bincount(enroll_ids, weights=eweight**2, minlength=len(profiles))
    effective = np.divide(mass**2, squares, out=np.zeros_like(mass), where=squares>0)
    enrollment_frames = set(data['frame'][enroll].tolist())
    if independent is not None:
        fresh = read_cohort(independent)
        if not np.all(fresh['split'] == 2) or set(fresh['frame']) & set(data['frame']):
            raise ValueError('External archive must contain only new held source frames')
        data = {k: np.concatenate((v[data['split'] != 2], fresh[k])) for k,v in data.items()}
    take = data['peer_valid'] & ((data['split'] == 2) | ((data['split'] == 1) & data['ordinary']))
    d = {k: v[take] for k,v in data.items()}
    train, test = d['split'] == 1, d['split'] == 2
    frame, w = d['frame'], d['ordinary_weight'].astype(float)
    block = frame // 70
    folds = np.unique(block[train])
    held_frames = np.unique(frame[test])
    def raw_frames(frames):
        return {int(f)-j for f in np.unique(frames) for j in range(3)}
    roles = [enrollment_frames, raw_frames(frame[test]), *(raw_frames(frame[train & (block==k)]) for k in folds)]
    if len(folds) != 3 or any(a & b for a,b in itertools.combinations(roles, 2)):
        raise ValueError('A raw source/partner frame crosses nuisance folds, enrollment or held roles')
    host, context = source_semantics(d['host_prob'], d['context'])
    src, peer = count_bin(d['measured']), count_bin(d['peer_measured'])
    labels, ids = d['peer_label'].astype(int), d['ids']
    attention = d['attention'].astype(float)
    attention /= attention.sum(1, keepdims=True)
    def route(laws):
        return np.einsum('nk,nkd->nd', attention, laws[ids])
    template = route(profiles)
    value, _ = measure(template, labels, peer)
    sensitivity = np.maximum.reduce([np.abs(route(law)-template).sum(1)/2 for law in dropped])
    physical = (attention * d['physical_prior']).sum(1)
    fixed = np.column_stack((sensitivity, host[:,enrolled_classes>0].sum(1),
                             (attention*np.log1p(effective[ids])).sum(1), physical))
    x = np.empty((len(frame), len(FEATURES)))
    y = np.empty((len(frame), len(ARMS)))
    baseline = np.empty(len(frame))
    fold_fits = []
    for k in [*folds, None]:
        fit, eval_rows = (train, test) if k is None else (train & (block != k), train & (block == k))
        source, eta = fit_source_law(host, context, src, peer, labels, fit, w)
        base, _ = measure(source, labels, peer)
        lam = scalar_gate(base[fit], value[fit], w[fit]/w[fit].mean())
        if np.any(base<=0) or np.any(value<=0):
            raise ValueError('Every observed mark needs positive mass')
        gap = np.log(value) - np.log(base)
        tempered = np.log(blend(base, value, lam)) - np.log(base)
        baseline[eval_rows] = base[eval_rows]
        y[eval_rows] = np.column_stack((gap, tempered))[eval_rows]
        x[eval_rows] = np.column_stack((entropy(host)/np.log(classes),
                np.abs(source-template).sum(1)/2, entropy(template)-entropy(source), fixed))[eval_rows]
        fold_fits.append(dict(eval_block=int(k) if k is not None else 'held', fit=int(fit.sum()),
                              eval=int(eval_rows.sum()), source_context=eta, blend=lam))
    # The archived gate was fit to the same ordinary optimizer rows, before either panel.
    previous = json.loads(existing.read_text())
    raw = np.column_stack((sensitivity, physical))
    location = np.average(raw[train], axis=0, weights=w[train])
    same_source_mix = np.isclose(fold_fits[-1]['blend'], previous['mixture_weights']['routed'])
    if not same_source_mix or not np.allclose(location, previous['feature_means']):
        raise ValueError('Mismatched archived reliability training population')
    zg = (raw-previous['feature_means']) / np.array(previous['feature_scales'])
    wg = np.array(previous['reliability_coefficients']['reliability'])
    old_gate = expit(wg[0] + zg @ wg[1:])
    old_gain = np.log(blend(baseline, value, old_gate)) - np.log(baseline)
    alternatives_value = {}
    for name, law in [('pooled', np.broadcast_to(pooled, template.shape)),
                      ('host_groups', host @ host_groups), ('uniform', profiles[ids].mean(1))]:
        probability, _ = measure(law, labels, peer)
        alternatives_value[name] = {
            use: np.log(blend(baseline, probability, share)) - np.log(baseline)
            for use, share in [('matched_share', fold_fits[-1]['blend']),
                               ('own_share', previous['mixture_weights'][name])]}
    nblock = len(held_frames) if len(held_frames) <= 5 else (len(held_frames)+1)//2
    frame_block = np.searchsorted(held_frames, frame) // (1 if len(held_frames)<=5 else 2)
    draws = np.array(list(itertools.product(range(nblock), repeat=nblock)))
    fresh_mask = ~np.isin(frame, [219, 289, 309])
    panels = dict(ordinary=d['ordinary'], high=d['high'], host_wrong=d['wrong'], original_active=d['active'])
    if not np.all(fresh_mask[test]):
        panels.update(ordinary_seven=d['ordinary'] & fresh_mask, high_seven=d['high'] & fresh_mask,
                      host_wrong_seven=d['wrong'] & fresh_mask)
    results, alternatives = {}, {}
    selected_rows = test & d['ordinary']
    evidence = x[:,[5,6]]
    support_cut = np.array([weighted_quantiles(v[train], w[train])[1] for v in evidence.T])
    supported = (evidence >= support_cut).all(1)
    for name, cols in [('forecast_only', slice(0,3)), ('with_coverage',slice(0,6)), ('full', slice(None))]:
        loc, scale, offset, beta = ridge_fit(x[train,cols], y[train], w[train])
        predictions = offset + ((x[:,cols]-loc)/scale) @ beta
        alternatives[name] = {}
        for a, arm in enumerate(ARMS):
            realized, score = y[selected_rows, a], predictions[selected_rows, a]
            error = score - realized
            alternatives[name][arm] = dict(
                bias=float(np.average(error, weights=w[selected_rows])),
                mse=float(np.average(error**2, weights=w[selected_rows])),
                policy=float(np.average(realized * (score > 0), weights=w[selected_rows])))
        if name != 'full':
            continue
        for a, arm in enumerate(ARMS):
            pred = predictions[:,a]
            cuts = weighted_quantiles(pred[train], w[train])
            report = {}
            for panel, eligible in panels.items():
                sel = eligible & test
                weights = w if panel.startswith('ordinary') else d['union_weight']
                r = summarize(sel, pred, y[:,a], weights, frame_block, draws, cuts)
                if r['rows']:
                    mapped = sel & (labels>=0)
                    unseen = mapped & (enrolled_classes[labels.clip(min=0)] == 0)
                    r.update(mapped=int(mapped.sum()), unseen_mapped=int(unseen.sum()),
                             source_nll=float(-np.average(np.log(baseline[sel]),weights=weights[sel])),
                             reliability_gain=float(np.average(old_gain[sel],weights=weights[sel])))
                    if arm == 'blend':
                        on = (pred[sel]>0).astype(float)
                        positive = sel & (pred>0)
                        kept = positive & supported
                        excluded = positive & ~supported
                        r['support_conjunction'] = {}
                        for key, group in [('positive_supported',kept), ('positive_excluded',excluded)]:
                            r['support_conjunction'][key] = dict(rows=int(group.sum()),
                                population_fraction=float(weights[group].sum()/weights[sel].sum()),
                                predicted=float(np.average(pred[group], weights=weights[group]))
                                          if group.any() else None,
                                observed=block_interval(y[group,a],weights[group],frame_block[group],draws))
                        r['support_conjunction']['policy_vs_source'] = block_interval(
                            y[sel,a]*kept[sel], weights[sel], frame_block[sel], draws)
                        r['support_conjunction']['policy_vs_positive'] = block_interval(
                            -y[sel,a]*excluded[sel], weights[sel], frame_block[sel], draws)
                        r['selected_policy_vs_comparator'] = {
                            key: {mode: block_interval((y[sel, a] - gain[sel]) * on,
                                                       weights[sel], frame_block[sel], draws)
                                  for mode, gain in variants.items()}
                            for key, variants in alternatives_value.items()}
                report[panel] = r
            results[arm] = dict(intercept=float(offset[a]), coefficients=beta[:, a].tolist(),
                                cuts=cuts.tolist(), panels=report)
    if independent is None:
        for arm, comparator in zip(ARMS, ['template_alone','routed']):
            for panel in ('ordinary','high','host_wrong','original_active'):
                obs = results[arm]['panels'][panel]
                ref = previous['panels'][panel]['models']
                expected = [ref['source']['event_nll'] - ref[key]['event_nll']
                            for key in (comparator, 'reliability')]
                if not np.allclose([obs['always'][0], obs['reliability_gain']], expected, rtol=0, atol=1.e-10):
                    raise ValueError('Underlying forecasts differ from the previous study')
    p.write_json(output, dict(enrollment_rows=len(enroll), enrolled_class_rows=enrolled_classes.tolist(),
        folds=fold_fits, features=FEATURES, support_medians=dict(zip(FEATURES[5:], support_cut.tolist())),
        held_frames=held_frames.tolist(), results=results, ablations=alternatives))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cohort', type=Path)
    parser.add_argument('existing', type=Path, help='Earlier predictive-report.json containing the frozen comparator')
    parser.add_argument('output', type=Path)
    parser.add_argument('--held', type=Path, help='Optional held-only cohort with adjacent .json metadata')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        evaluate(args.cohort, args.existing, args.output, args.held)
