"""Function-preserving appearance, template and geometry learning for LiDAR anomaly scoring.

The unified model extends its fitted Native R3 coordinates, four-reference verifier
and connected-surface readout. Normal-only training uses a frozen copy of that
source as a teacher. Deployment loads the unified weights directly.
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import logsumexp
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
import prepare as p
from prepare import GRID_SIZE, SEED

V1_CHECKPOINT = p.ROOT / "assets/runs/metric-field/model.pt"
DEFAULT_CHECKPOINT = p.ROOT / "assets/runs/direct-field/model.pt"
APPEARANCE_SOURCE = p.ROOT / "assets/appearance-source.pt"
APPEARANCE_SOURCE_SHA = "d7e523eca37570d3ed4e103fe74e72d10e69badaf0480aec725e25b0e8cc9c33"


def network(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Linear(hidden, outputs)
    )


def other_neighbors(xyz, count):
    distances, near = cKDTree(xyz).query(xyz, k=count + 1, eps=0, workers=4)
    self_entry = near == np.arange(len(xyz))[:, None]
    order = np.argsort(np.where(self_entry, np.inf, distances), axis=1, kind="stable")[:, :count]
    near = np.take_along_axis(near, order, axis=1).astype(np.int32)
    distances = np.take_along_axis(distances, order, axis=1)
    if (near == np.arange(len(xyz))[:, None]).any():
        raise ValueError("Self neighbor remained")
    return near, distances


def surrounding_context(xyz, values, width, ids):
    """Equal-weight neighboring occupied cells. Exclude the query cell in all directions."""
    cells = np.floor(xyz / width).astype(np.int64)
    cells -= cells.min(0) - 1
    shape = tuple(cells.max(0) + 2)
    keys = np.ravel_multi_index(cells.T, shape)
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    counts = np.bincount(inverse)
    starts = np.r_[0, np.cumsum(counts[:-1])]
    sums_by_cell = np.add.reduceat(values[order].astype(np.float64), starts, axis=0)
    means = sums_by_cell / counts.clip(min=1)[:, None]
    requested = inverse[ids]
    bin_ids, reverse = np.unique(requested, return_inverse=True)
    coordinates = cells[first[bin_ids]]
    sums = np.zeros((len(bin_ids), values.shape[1]))
    mass = np.zeros(len(bin_ids), dtype=np.int64)
    # Each occupied face neighbor receives one vote, independent of return density.
    for axis in range(3):
        for sign in (-1, 1):
            shifted = coordinates.copy()
            shifted[:, axis] += sign
            wanted = np.ravel_multi_index(shifted.T, shape)
            idx = np.searchsorted(unique, wanted).clip(max=len(unique) - 1)
            ok = (unique[idx] == wanted) & (counts[idx] > 0)
            sums[ok] += means[idx[ok]]
            mass += ok
    return (sums / mass.clip(min=1)[:, None])[reverse], mass[reverse]


def neighbor_design(sample, encoded, ids):
    xyz = sample["xyzi"][:, :3].detach().cpu().numpy()
    meanings = torch.softmax(-encoded["semantic_full"], dim=1).detach().cpu().numpy()
    blocks = []
    for width in (0.75, 2.25):
        context, count = surrounding_context(xyz, meanings, width, ids)
        blocks.extend((context, count[:, None] / 6))
    return np.column_stack(blocks)


def raw_patch(xyzi, rows):
    # Four actual neighbors and the query share one point MLP. Each token
    # carries relative XYZ, native remission, height and range of the query.
    near, _ = other_neighbors(xyzi[:, :3], 4)
    ids = np.column_stack((rows, near[rows]))
    points = xyzi[ids].copy()
    points[:, :, :3] -= xyzi[rows, None, :3]
    center = xyzi[rows, :3]
    loc = np.column_stack((center[:, 2], np.linalg.norm(center, axis=1) / 50))
    return np.concatenate((points, np.broadcast_to(loc[:, None], (*ids.shape, 2))), axis=2)


def rule_physical(xyzi, rows=None):
    raw = xyzi.detach().cpu().numpy()
    moments = np.column_stack((raw[:, 2:4], raw[:, 2:4] ** 2))
    rows = np.arange(len(raw)) if rows is None else rows
    return torch.as_tensor(
        np.column_stack([surrounding_context(raw[:, :3], moments, width, rows)[0] for width in (0.75, 2.25)]),
        device=xyzi.device,
        dtype=xyzi.dtype,
    )


def native_detail(point, xyz):
    xyz = xyz.astype(np.float64)
    offset = ((xyz - (np.floor(xyz / GRID_SIZE) + 0.5) * GRID_SIZE) / GRID_SIZE).astype(np.float32)
    return torch.cat((point[:, :3] / 50, point[:, 3:], torch.as_tensor(offset, device=point.device)), 1)


def native_measurements(obs, rows):
    """Raw and native measurements before learned projections, in the requested point order."""
    intensity = np.zeros(len(obs.ids), np.float32) if obs.intensity is None else obs.intensity
    xyzi = np.column_stack((obs.xyz, intensity))
    device = obs.features.device
    points = torch.as_tensor(xyzi, device=device)
    detail = native_detail(points[rows], obs.xyz[rows])
    physical = rule_physical(points, rows)
    patch = torch.as_tensor(raw_patch(xyzi, rows), device=device)
    columns = [obs.features[rows], detail, obs.logits[rows], physical]
    return torch.cat(columns, 1), patch, points


def native_components(model, x, patch, extensions=None):
    width = model.native_width
    if model.detail is None:
        a = F.normalize(model.embedding(x[:,:width]),dim=1)
    else:
        detail = model.detail(x[:, width : width + 7])
        a = model.embedding(torch.cat((x[:, :width], detail), 1))
    logits = x[:, width + 7 : width + 7 + model.classes]
    physical = x[:, width + 7 + model.classes : width + 15 + model.classes]
    b, v = model.other_view(a, logits, physical, None if extensions is None else extensions["variance"])
    g, s = model.geometry_transfer(torch.cat((x[:, :width], physical), 1), patch,
                                   None if extensions is None else extensions["geometry"])
    if model.appearance_adapter is not None:
        a, b = a + model.appearance_adapter(a), b + model.appearance_adapter(b)
    if extensions is not None:
        a = a + extensions["appearance"]
        b = b + extensions["alternate"]
        s = s + extensions["support"].reshape_as(s)
    return a, b, g, s, v


class RegionStatistics(torch.autograd.Function):
    """Historical FP64 reductions, with derivatives for the selected order statistics.

    Group and rank are discrete. At a tie use the original stable row order as
    the selected subgradient. A constant group's standard deviation has zero
    subgradient. All reductions run on CPU in original point order.
    """

    @staticmethod
    def forward(ctx, score, group, counts):
        values = score.detach().numpy()
        mean = np.bincount(group, weights=values) / counts
        variance = np.bincount(group, weights=values.astype(np.float64)**2) / counts - mean**2
        std = np.sqrt(np.maximum(variance, 0))
        order = np.lexsort((values, group))
        starts = np.r_[0, np.cumsum(counts[:-1])]
        ranks = ((counts[:, None] - 1) * np.array([0.25, 0.5, 0.75])).astype(int)
        selected = order[starts[:, None] + ranks]
        ctx.save_for_backward(score, *(torch.from_numpy(v) for v in
                              (group.astype(np.int64, copy=False), counts, mean, std, selected)))
        return torch.from_numpy(np.column_stack((mean, std, values[selected])).astype(np.float32))

    @staticmethod
    def backward(ctx, grad):
        score, group, count, mean, std, selected = ctx.saved_tensors
        g = grad.double()
        scaled = torch.where(std > 0, g[:, 1] / std, 0.)
        derivative = (g[group, 0] + scaled[group] * (score.double() - mean[group])) / count[group]
        derivative.index_add_(0, selected.flatten(), g[:, 2:].reshape(-1))
        return derivative.to(score), None, None


def region_structure(xyz, semantic, *, grid_xyz=None):
    """Identify fixed native-semantic surface components and measure their extents.

    A voxel belongs to one native class. Touching occupied voxels of that class
    form a component. Positions are in meters and all actual returns contribute
    once. Query-specific scores and coordinates are addressed by original row.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Membership can be measured in a second sensor grid while physical extents stay in source axes.
    cells = np.floor((xyz if grid_xyz is None else grid_xyz) / 0.3).astype(np.int64)
    cells -= cells.min(0) - 1
    shape = tuple(cells.max(0) + 2)
    stride = int(np.prod(shape))
    keys = semantic.astype(np.int64) * stride + np.ravel_multi_index(cells.T, shape)
    unique, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    sources, targets = [], []
    for dx in range(2):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                shift = (dx * shape[1] + dy) * shape[2] + dz
                wanted = unique + shift
                hit = np.searchsorted(unique, wanted).clip(max=len(unique)-1)
                valid = unique[hit] == wanted
                sources.append(np.flatnonzero(valid))
                targets.append(hit[valid])
    src = np.concatenate(sources)
    graph = coo_matrix((np.ones(len(src), dtype=bool), (src, np.concatenate(targets))),
                       shape=(len(unique), len(unique)))
    n, group = connected_components(graph, directed=False)
    group = group[inverse]
    counts = np.bincount(group)
    order = np.argsort(group, kind="stable")
    start = np.r_[0, np.cumsum(counts[:-1])]
    extent = np.maximum.reduceat(xyz[order],start,axis=0) - np.minimum.reduceat(xyz[order],start,axis=0)
    shape_features = np.column_stack((np.log1p(counts), np.log1p(np.linalg.norm(extent[:, :2], axis=1)),
                                      np.log1p(extent[:, 2]))).astype(np.float32)
    return torch.from_numpy(shape_features), group, counts


def region_features(structure, score):
    """Recompute score-dependent statistics on the fixed same-class surface components."""
    shape_features, group, counts = structure
    statistics = RegionStatistics.apply(torch.as_tensor(score).cpu(), group, counts)
    features = torch.cat((shape_features, statistics), dim=1)[group]
    return features.to(score.device) if torch.is_tensor(score) else features.numpy()


class RegionReadout(nn.Module):
    """Select support across an entire physical component for a single return."""

    def __init__(self):
        super().__init__()
        self.weights = network(12, 64, 4)
        nn.init.zeros_(self.weights[-1].weight)
        nn.init.zeros_(self.weights[-1].bias)

    def forward(self, point, region, delta=None):
        # The bounded residual is zero at initialization. The mean and inner
        # quartiles provide four estimates of the region's persistent support.
        representatives = region[:, [3, 5, 6, 7]]
        logits = self.weights(torch.cat((point,region),1))
        shifts = (logits if delta is None else logits + delta).tanh()
        return point[:,0] + ((representatives-point[:,:1])*shifts).mean(1)


def angular_observations(xyz, rows, *, allow_missing=False):
    """Gather eight other observed returns using direction only, never query distance."""
    xyz = np.asarray(xyz,np.float64)
    rows = np.asarray(rows,dtype=np.int64)
    r = np.linalg.norm(xyz,axis=1)
    if (r<=0).any():
        raise ValueError("Expected positive ranges in sensor coordinates")
    u = xyz/r[:,None]
    tree = cKDTree(u)
    result = np.zeros((len(rows),8),np.int64)
    found = np.zeros(len(rows),bool)
    pending = np.arange(len(rows))
    k = min(16,len(xyz))
    while k>=8 and len(pending) and np.linalg.norm(np.ptp(u,axis=0))>1.e-6:
        # Bound temporary candidate arrays even for scans with many coincident directions.
        size = max(1,262144//k)
        for start in range(0,len(pending),size):
            batch = pending[start:start+size]
            d,near = tree.query(u[rows[batch]],k=k,workers=1)
            valid = (d>1.e-6)&(near!=rows[batch,None])
            good = valid.sum(1)>=8
            chosen = np.argsort(~valid[good],axis=1,kind="stable")[:,:8]
            result[batch[good]] = np.take_along_axis(near[good],chosen,axis=1)
            found[batch[good]] = True
        if k==len(xyz):
            break
        pending = pending[~found[pending]]
        k = min(2*k,len(xyz))
    if not allow_missing and not found.all():
        raise ValueError("Fewer than eight observed returns off the query direction")
    near = result[found]
    rows = rows[found]
    yaw=np.arctan2(u[rows,1],u[rows,0])
    east=np.column_stack((-np.sin(yaw),np.cos(yaw),np.zeros(len(yaw))))
    north=np.cross(u[rows],east)
    delta=u[near]-u[rows,None]
    ranges=np.log(r[near])
    median=np.median(ranges,axis=1,keepdims=True)
    x=np.stack(((delta*east[:,None]).sum(2),(delta*north[:,None]).sum(2),
                ranges-median,np.broadcast_to(median,ranges.shape),
                np.broadcast_to(u[rows,2,None],ranges.shape)),2)
    values = x.astype(np.float32),ranges.astype(np.float32),np.log(r[rows]).astype(np.float32)
    return (values,found) if allow_missing else values


class RayDensity(torch.nn.Module):
    def __init__(self,center,scale):
        super().__init__()
        self.register_buffer("center",center)
        self.register_buffer("scale",scale)
        self.edge=network(5,24,3)

    def parameters_for(self,x,log_range,mixture):
        weight,offset,width=self.edge((x-self.center)/self.scale).unbind(2)
        log_w=weight.log_softmax(1)
        w=log_w.exp()
        mu=log_range+.1*offset
        # One common scale per query allows distinct visible surfaces to remain separate.
        b=F.softplus((w*width).sum(1,keepdim=True)-4)+1.e-4
        if not mixture:
            mean=(w*mu).sum(1,keepdim=True)
            b=(b.square()+.5*(w*(mu-mean).square()).sum(1,keepdim=True)).sqrt()
            mu=mean
            log_w=torch.zeros_like(mean)
        return log_w,mu,b

    def forward(self,x,log_range,target,mixture):
        log_w,mu,b=self.parameters_for(x,log_range,mixture)
        z=(target[:,None]-mu)/b
        nll=-torch.logsumexp(log_w-z.abs()-(2*b).log(),1)
        cdf=.5+.5*z.sign()*(-torch.expm1(-z.abs()))
        return nll,(log_w.exp()*cdf).sum(1)


def lower_density_mass(log_w,mu,b,target):
    """Integrate where the conditional density is at most the query density, including both outer tails."""
    order=np.argsort(mu,axis=1,kind="stable")
    mu=np.take_along_axis(mu,order,axis=1).astype(float)
    log_w=np.take_along_axis(log_w,order,axis=1).astype(float)
    log_w-=logsumexp(log_w,axis=1,keepdims=True)
    b=np.asarray(b,dtype=float).reshape(-1,1)
    if not (b>0).all():
        raise ValueError("Laplace scale must be positive")
    gap=np.diff(mu,axis=1)/b
    log_d=logsumexp(log_w-np.abs(target[:,None]-mu)/b,axis=1)
    left,right=log_w.copy(),log_w.copy()
    for i in range(1,mu.shape[1]):
        left[:,i]=np.logaddexp(left[:,i],left[:,i-1]-gap[:,i-1])
        right[:,-i-1]=np.logaddexp(right[:,-i-1],right[:,-i]-gap[:,-i])
    tail=np.logaddexp(np.minimum(log_d,right[:,0]),np.minimum(log_d,left[:,-1]))-np.log(2.)
    for i,h in enumerate(gap.T):
        a,c=left[:,i],right[:,i+1]
        # For z=(u-mu_i)/b in [0,h], the scaled density is exp(a-z)+exp(c+z-h).
        log_ratio=np.log(4.)+a+c-h-2*log_d
        root=np.sqrt(-np.expm1(np.minimum(log_ratio,0.)))
        log_sum=log_d+np.log1p(root)
        lo=np.maximum(0.,np.log(2.)+a-log_sum)
        hi=np.minimum(h,h+log_sum-np.log(2.)-c)
        ok=(log_ratio<=0)&(hi>lo)
        if ok.any():
            width=hi[ok]-lo[ok]
            integral=(np.logaddexp(a[ok]-lo[ok],c[ok]+hi[ok]-h[ok])-np.log(2.)
                      +np.log(-np.expm1(-width)))
            tail[ok]=np.logaddexp(tail[ok],integral)
    return np.minimum(tail,0.)


def support_quantiles(ray,original):
    # Preserve empirical quantiles, including resolution in the upper and lower scale tails.
    levels=np.unique(np.r_[np.linspace(0,1,101),2.**-np.arange(2,16),1-2.**-np.arange(2,16)])
    x,y=np.quantile(ray,levels),np.quantile(original,levels)
    knots,start,count=np.unique(x,return_index=True,return_counts=True)
    return knots,np.add.reduceat(y,start)/count


def energy_terms(mean, observed):
    # Distribution mixes a point mass at mean with a vertex drawn from mean.
    # Both components have exactly the same 19-dimensional expectation.
    def vertex_distances(p):
        return (1 + p.square().sum(1, keepdim=True) - 2*p).clamp_min(0).sqrt()
    a = (mean - observed).norm(dim=1)
    b = (mean * vertex_distances(observed)).sum(1)
    c = (mean * vertex_distances(mean)).sum(1)
    d = 2**0.5 * (1 - mean.square().sum(1))
    return a, b - a - c, c - 0.5*d


class SemanticLaw(nn.Module):
    """Score a center host distribution under its normal geometry and surrounding semantics."""

    def __init__(self, classes, knots, values):
        super().__init__()
        inputs = 9 + 2*(classes+1)
        self.mean_head = nn.Sequential(nn.Linear(inputs,48),nn.SiLU(),nn.Linear(48,classes))
        self.register_buffer("location",torch.zeros(inputs))
        self.register_buffer("scale",torch.ones(inputs))
        self.register_buffer("dispersion",torch.zeros(()))
        self.register_buffer("knots",torch.as_tensor(knots,dtype=torch.float64))
        self.register_buffer("values",torch.as_tensor(values,dtype=torch.float64))

    def raw(self, points, observed):
        mean = self.mean_head((points-self.location)/self.scale).softmax(1)
        a,b,c = energy_terms(mean,observed)
        return a+self.dispersion*(b+self.dispersion*c)

    def forward(self,points,observed):
        raw = self.raw(points,observed).double().clamp(self.knots[0],self.knots[-1])
        hi = torch.searchsorted(self.knots,raw).clamp(1,len(self.knots)-1)
        lo = hi-1
        fraction = (raw-self.knots[lo])/(self.knots[hi]-self.knots[lo])
        return self.values[lo]+fraction*(self.values[hi]-self.values[lo])


class RaySupport(nn.Module):
    """Replace pointwise geometry excess with normal range probability in the enrolled support units."""

    def __init__(self, density, knots, values):
        super().__init__()
        self.density = density
        self.register_buffer("knots",torch.as_tensor(knots,dtype=torch.float64))
        self.register_buffer("values",torch.as_tensor(values,dtype=torch.float64))

    def forward(self, xyz, original):
        # The analytic, piecewise integral runs on the CPU in float64; the density uses
        # the same small CPU edge network as its normal fit. No host features enter it.
        scores = ray_surprise(self.density, xyz, np.arange(len(xyz)),allow_missing=True)
        calibrated = np.interp(scores,self.knots.detach().cpu().numpy(),self.values.detach().cpu().numpy())
        result = torch.as_tensor(calibrated,device=original.device,dtype=original.dtype)
        return torch.where(result.isnan(),original,result)


@torch.no_grad()
def ray_surprise(head, xyz, rows, *, allow_missing=False):
    data,valid = angular_observations(xyz,rows,allow_missing=True)
    if not allow_missing and not valid.all():
        raise ValueError("Insufficient off-query directions for a measured probability")
    output = np.full(len(rows),np.nan)
    inputs = tuple(torch.from_numpy(v) for v in data)
    device = head.center.device
    parts = []
    for block in torch.arange(int(valid.sum())).split(4096):
        if not block.numel():
            continue
        x,r,y = (v[block] for v in inputs)
        lw,mu,b = head.parameters_for(x.to(device),r.to(device),True)
        parts.append(-lower_density_mass(lw.cpu().numpy(),mu.cpu().numpy(),b.cpu().numpy(),y.numpy()))
    if parts:
        output[valid] = np.concatenate(parts)
    return output


class GeometryTransfer(nn.Module):
    """Recover independent physical support coordinates from native features and raw returns."""

    def __init__(self, width):
        super().__init__()
        self.point = network(6, 48, 48)
        self.register_buffer("location", torch.zeros(width + 8))
        self.register_buffer("scale", torch.ones(width + 8))
        self.affine = nn.Linear(width + 8, 64)
        self.hidden = nn.Sequential(
            nn.Linear(width + 8 + 96, 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Linear(192, 192),
            nn.LayerNorm(192),
            nn.GELU(),
        )
        self.direction = nn.Linear(192, 64)
        self.excess = nn.Linear(192, 1)
        nn.init.zeros_(self.direction.weight)
        nn.init.zeros_(self.direction.bias)
        nn.init.zeros_(self.excess.weight)
        nn.init.zeros_(self.excess.bias)

    def forward(self, x, patch, direction_delta=None):
        x = ((x - self.location) / self.scale).clamp(-16, 16)
        tokens = self.point(patch)
        h = self.hidden(torch.cat((x, tokens.mean(1), tokens.amax(1)), 1))
        direction = self.affine(x) + self.direction(h)
        if direction_delta is not None:
            direction = direction + direction_delta
        return F.normalize(direction, dim=1), self.excess(h).flatten()


class OrderedNeighborhood(nn.Module):
    """Interpolate the inherited order statistic toward the valid-neighbor mean."""

    def __init__(self):
        super().__init__()
        self.mean_shift = nn.Parameter(torch.zeros((), dtype=torch.float64))

    def forward(self, value, neighbors, valid, maximum=False, order_weights=None):
        near = torch.as_tensor(neighbors, device=value.device)
        mask = torch.as_tensor(valid, device=value.device)
        values = torch.cat((value[:, None], value[near].masked_fill(~mask, torch.inf)), 1)
        ordered = values.sort(dim=1, stable=True).values
        count = mask.sum(1, keepdim=True) + 1
        if maximum:
            center = ordered.gather(1, count - 1)
        else:
            center = 0.5 * (ordered.gather(1, (count - 1) // 2) + ordered.gather(1, count // 2))
        mean = (value[:, None] + value[near].masked_fill(~mask, 0).sum(1, keepdim=True)) / count
        base = center + self.mean_shift * (mean - center)
        if order_weights is not None:
            logits, fraction = order_weights
            invalid = torch.arange(ordered.shape[1], device=value.device) >= count
            weights = logits.expand_as(ordered).masked_fill(invalid, -torch.inf).softmax(1)
            learned = (weights * ordered.masked_fill(invalid, 0)).sum(1, keepdim=True)
            base = base + fraction * (learned - base)
        return base.flatten()


class RankAttention(nn.Module):
    """Mix ordered observations conditional on the number of valid returns, preserving constants."""
    def __init__(self):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(2, 9, 9, dtype=torch.float64))

    @torch.no_grad()
    def inherit(self, model):
        for stage, pool in enumerate(model.neighborhood):
            logits, mix = model.extension_readout.order(stage)
            for count in range(1, 10):
                base = torch.zeros(count, dtype=logits.dtype, device=logits.device)
                if stage:
                    base[-1] = 1
                else:
                    base[(count-1)//2] += .5
                    base[count//2] += .5
                base += pool.mean_shift * (1/count - base)
                self.weights[stage,count-1,:count].copy_(base + mix * (logits[:count].softmax(0)-base))

    def forward(self, stage, value, neighbors, valid):
        near = torch.as_tensor(neighbors, device=value.device)
        mask = torch.as_tensor(valid, device=value.device)
        x = torch.cat((value[:,None],value[near].masked_fill(~mask,torch.inf)),1).sort(1).values
        count = mask.sum(1) + 1
        valid_rank = torch.arange(x.shape[1],device=value.device)[None] < count[:,None]
        w = self.weights[stage,count-1,:x.shape[1]].masked_fill(~valid_rank,0)
        # Affine projection preserves an input shift at every learned setting.
        w = w + valid_rank * ((1-w.sum(1))/count)[:,None]
        return (w*x.masked_fill(~valid_rank,0)).sum(1)


def reference_indices(query, bank, count, threads):
    """Stable nearest normal identities for each role, with gradients on selected distances."""
    x, b = query.detach().numpy(), bank.detach().numpy()
    def select(start):
        distances = cdist(x[start:start+512], b)
        rows = np.arange(len(distances))
        ids = np.empty((len(rows),count),np.int64)
        for k in range(count):
            ids[:,k] = distances.argmin(1)
            distances[rows,ids[:,k]] = np.inf
        return ids

    if len(x)<=512:
        return torch.from_numpy(select(0))
    with ThreadPoolExecutor(max_workers=threads) as pool:
        return torch.from_numpy(np.concatenate(list(pool.map(select,range(0,len(x),512)))))


class NormalMemory(nn.Module):
    def __init__(self, dimensions, retrieval):
        super().__init__()
        self.search_threads = 16
        self.retrieval = retrieval
        self.metric = nn.Parameter(torch.eye(dimensions, dtype=torch.float64))
        self.bank = nn.Parameter(torch.empty(512, dimensions, dtype=torch.float64))
        self.register_buffer("classes", torch.empty(512, dtype=torch.long))


class OutcomeHead(nn.Module):
    def __init__(self,mean,scale,dimensions,classes):
        super().__init__()
        self.register_buffer("center",torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer("scale",torch.as_tensor(scale,dtype=torch.float32))
        self.width = dimensions
        self.network = nn.Sequential(nn.Linear(len(mean),64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,dimensions+2+classes))

    def forward(self,x):
        out = self.network((x-self.center)/self.scale)
        return out[:,:self.width],out[:,self.width].clamp(-12,12),out[:,self.width+1],out[:,self.width+2:]


    def select(self,query,memory,verifier):
        """Forecast repeat compatibility for selection and return observed distances for scoring."""
        device = self.center.device
        mu,logvar,available,logits = self(query.to(device=device,dtype=torch.float32))
        physical = verifier.compatibility
        bank = physical.profiles.double()/physical.scale.double()
        # Twice the cross term and the squared bank norm suffice for ranking.
        # The predictive variance and squared predicted mean are common to every identity.
        d = bank.shape[1]
        cost = (bank.square().sum(1)/2-mu.double() @ bank.T)/d
        cost = cost - available.sigmoid().double()[:,None]*(logits.softmax(1).double() @ verifier.relation.classes.double().log().T)
        ids = torch.argsort(cost,dim=1,stable=True)[:,:4]
        # Resolve exact observed-distance ties by enrollment identity.
        ids = ids.sort(1).values.cpu()
        distance = (query[:,None]-memory.bank.cpu()[ids]).norm(dim=2)
        order = distance.argsort(dim=1,stable=True)
        return ids.gather(1,order).to(device),distance.gather(1,order).to(device)


class JointMemory(nn.Module):
    def __init__(self):
        super().__init__()
        self.search_threads = 16
        self.bank = nn.Parameter(torch.empty(512, 128, dtype=torch.float64))
        self.transform = nn.Parameter(torch.eye(128, dtype=torch.float64))
        self.register_buffer("center", torch.zeros(128, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(128, dtype=torch.float64))

    def coordinates(self, features, residual=None):
        query = ((features.double().cpu() - self.center.cpu()) / self.scale.cpu()) @ self.transform.cpu()
        return query if residual is None else query + residual.double().cpu()

    def forward(self, features, *, all_distances=False, residual=None):
        x = self.coordinates(features,residual)
        bank = self.bank.cpu()
        indices = reference_indices(x,bank,4,self.search_threads)
        if all_distances:
            distances = torch.linalg.vector_norm(x[:,None]-bank[indices],dim=2).to(features.device)
            return distances[:,0],indices.to(features.device),distances
        score = torch.linalg.vector_norm(x-bank[indices[:,0]],dim=1).to(features.device)
        return score,indices.to(features.device)


class SharedScene(nn.Module):
    def __init__(self):
        super().__init__()
        self.from_appearance = nn.Sequential(nn.Linear(48, 64), nn.GELU(), nn.Linear(64, 16))
        self.from_geometry = nn.Sequential(nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 16))

    def forward(self, appearance, geometry):
        a = self.from_appearance(F.normalize(appearance, dim=1) * math.sqrt(48))
        g = self.from_geometry(F.normalize(geometry, dim=1) * math.sqrt(64))
        return a, g


class ReferenceProjection(nn.Module):
    """One two-output projection over hidden pair evidence and measured physical evidence.

    The physical block contracts measurement features with three reference conditions
    before the final sum. This order exactly represents the fitted legacy projection.
    Both the response and routing rows can now use both feature blocks.
    """

    def __init__(self, learned):
        super().__init__()
        self.learned = learned
        self.measured = nn.Parameter(torch.zeros(2, 3, 17))

    def forward(self, hidden, physical=None, condition=None):
        learned = self.learned(hidden)
        if physical is None:
            return learned, None, learned
        # Preserve reduction order independently for each output, including when only
        # the response row occupies the physical block in a migrated checkpoint.
        contributions = torch.stack([((condition @ w) * physical).sum(2) for w in self.measured], dim=2)
        return learned + contributions, contributions, learned

    def anchor(self, hidden, physical, condition):
        # Only the 232 original output coefficients need a frozen copy. Both
        # projections use the same queried keys, pair units and measurements.
        learned = F.linear(hidden, self.anchor_weight, self.anchor_bias)
        return learned + torch.stack([((condition @ w) * physical).sum(2)
                                      for w in self.anchor_measured], dim=2)


RESPONSE_MODES = ("full", "common", "contrast", "routing", "contrast-routing")
INTRINSIC = "intrinsic"


class CenteredUtility(nn.Module):
    """A scalar utility on the four candidates with a fixed inherited level and route.

    Over the reals the response is mean(base) + utility - mean(utility). Evaluate
    that centering about the original four responses to preserve the FP32 function
    of already fitted contrast checkpoints, including near ranking and clipping ties.
    """

    def __init__(self, source):
        super().__init__()
        self.measured = nn.Parameter(source.measured[0].detach().flatten()[1:].clone())
        self.weight = nn.Parameter(source.learned.weight[0].detach().clone())
        self.register_buffer("level_and_route", source.anchor_weight)
        self.register_buffer("offset", source.anchor_bias)
        self.register_buffer("level_physical", source.anchor_measured[0].clone())
        if torch.count_nonzero(source.anchor_measured[1]):
            self.register_buffer("route_physical", source.anchor_measured[1].clone())
        if (not torch.equal(source.learned.weight[1], source.anchor_weight[1])
                or not torch.equal(source.learned.bias[1], source.anchor_bias[1])
                or not torch.equal(source.measured[1], source.anchor_measured[1])):
            # Legacy host-free calls use the raw routing row. Production contrast
            # fits leave this row equal to the inherited route and share its storage.
            self.register_buffer("raw_route", torch.cat((source.learned.weight[1], source.learned.bias[1:],
                                                         source.measured[1].flatten())).detach())
        # These two constant utility terms cancel under centering over the reals.
        # Carry their inherited values solely to reproduce addition rounding.
        self.register_buffer("constant", torch.stack((source.learned.bias[0], source.measured[0, 0, 0])).detach())

    def forward(self, hidden, modulated, physical, condition, *, centered=True):
        design = torch.cat((self.constant[1:], self.measured)).reshape(3, 17)
        if not centered:
            route_weight, route_bias = self.level_and_route[1], self.offset[1:]
            route_physical = getattr(self, "route_physical", None)
            if hasattr(self, "raw_route"):
                route_weight, route_bias, coefficients = self.raw_route.split((self.weight.numel(), 1, 51))
                route_physical = coefficients.reshape(3, 17)
            pair = F.linear(hidden, torch.stack((self.weight, route_weight)),
                            torch.cat((self.constant[:1], route_bias)))
            learned, route = pair.unbind(2)
            if physical is None:
                return learned, route, None, learned
            observed = ((condition @ design) * physical).sum(2)
            if route_physical is not None:
                route = route + ((condition @ route_physical) * physical).sum(2)
            return learned + observed, route, observed, learned

        level, route = F.linear(hidden, self.level_and_route, self.offset).unbind(2)
        # Keep the original matrix product width for reproducible CPU/CUDA GEMM.
        # Padding has no learned coefficient or route, and only column zero is read.
        weight = F.pad(self.weight[None], (0, 0, 0, 1))
        bias = F.pad(self.constant[:1], (0, 1))
        learned = F.linear(modulated, weight, bias)[:, :, 0]
        observed = torch.zeros_like(learned)
        if physical is not None:
            level = level + ((condition @ self.level_physical) * physical).sum(2)
            if hasattr(self, "route_physical"):
                route = route + ((condition @ self.route_physical) * physical).sum(2)
            observed = ((condition @ design) * physical).sum(2)
        change = (learned + observed) - level
        response = level + (change - change.mean(1, keepdim=True))
        return response, route, observed, learned


class TemplateVerifier(nn.Module):
    def __init__(self, context, width=64):
        super().__init__()
        inputs = context + 13
        self.register_buffer("mean", torch.zeros(inputs))
        self.register_buffer("scale", torch.ones(inputs))
        self.register_buffer("initial_keys", torch.zeros(512, width))
        self.tokens = nn.Parameter(torch.zeros(512, 128))
        self.project = nn.Sequential(nn.Linear(128, width), nn.SiLU(), nn.Linear(width, width))
        self.query = nn.Sequential(nn.Linear(inputs - 4, width), nn.SiLU(), nn.Linear(width, width))
        self.distance = nn.Linear(1, width)
        self.semantic_query = nn.Linear(context, width)
        self.physical_query = nn.Linear(8, width)
        self.match = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 2))
        self.readout = nn.Sequential(nn.Linear(width + 2, width), nn.SiLU(), nn.Linear(width, 1))

    def enable_joint_projection(self, classes):
        # Move the original rank-two projection into the common pair output. Neither
        # its parameter tensors nor their initialization are duplicated.
        self.output = ReferenceProjection(self.match[2])
        self.match = self.match[:2]
        self.compatibility = PhysicalProfile()
        self.relation = TemplateMeasure(classes, self.output.learned.in_features)
        self.response_mode = "full"

    def constrain_response(self, mode):
        if self.response_mode != "full" or mode not in RESPONSE_MODES[1:]:
            raise ValueError("A response constraint needs an unconstrained physical starting point")
        self.response_mode = mode
        self.register_buffer("response_mode_id", torch.tensor(RESPONSE_MODES.index(mode)))
        self.output.register_buffer("anchor_weight", self.output.learned.weight.detach().clone())
        self.output.register_buffer("anchor_bias", self.output.learned.bias.detach().clone())
        self.output.register_buffer("anchor_measured", self.output.measured.detach().clone())

    def use_centered_utility(self):
        if self.response_mode == "full":
            if self.relation.modulation.any() or self.relation.confidence.any():
                raise ValueError("Learned full response and routing cannot migrate to a fixed-route utility")
            self.constrain_response("contrast")
        if self.response_mode != "contrast":
            raise ValueError("Only a fixed-route contrast can migrate to the centered utility")
        self.output = CenteredUtility(self.output)
        self.relation.modulation = nn.Parameter(self.relation.modulation[:, :-1].detach().clone())
        del self.relation.confidence
        self.response_mode = INTRINSIC
        self.response_mode_id.fill_(len(RESPONSE_MODES))

    def template_keys(self):
        return self.initial_keys + self.project(self.tokens)

    def context_logits(self, z, keys):
        semantic = self.semantic_query(z[:, :-13])
        physical = self.physical_query(z[:, -13:-5])
        return tuple((q[:, None] * keys).sum(-1) / math.sqrt(keys.shape[-1]) for q in (semantic, physical))

    def pooling_weights(self, z, keys, logits):
        return sum((logits + q).softmax(1) for q in self.context_logits(z, keys)) * 0.5

    def relation_inputs(self, x, ids, query_delta=None, key_delta=None):
        z = (x - self.mean) / self.scale
        q = self.query(z[:, :-4])
        keys = self.template_keys()[ids]
        if query_delta is not None:
            q = q + query_delta
            keys = keys + key_delta
        return q, keys

    def pair_state(self, x, ids, q, keys, *, measured=None, neighborhood=None, host_prob=None, record=None):
        """Form the two coupled pair outputs and their measure from the same A/T/G state."""
        z = (x - self.mean) / self.scale
        distance = self.distance(z[:, -4:, None])
        query = q[:, None, :].expand_as(keys)
        interactions = torch.cat((query * keys, keys - query, distance), dim=-1)
        hidden = self.match[1](self.match[0](interactions))
        initial_hidden = hidden
        intrinsic = getattr(self, "response_mode", None) == INTRINSIC
        log_mass = None
        if host_prob is not None:
            features = self.relation.features(ids, host_prob, x[:, :-13], z[:, -4:],
                                              self.compatibility, measured, neighborhood)
            # Multiplicative modulation changes the original response and routing units.
            # A zero log-scale leaves the existing activation exactly representable.
            modulation = self.relation.modulation
            if intrinsic:
                modulation = F.pad(modulation, (0, 1))
            changes = (features @ modulation).tanh()
            hidden = hidden * changes[:, :, :-1].exp()
            log_mass = changes[:, :, -1]
        if hasattr(self, "output"):
            physical = condition = None
            if measured is not None:
                physical = self.compatibility.design(measured, neighborhood, ids)
                condition = torch.stack((torch.ones_like(z[:, -4:]), z[:, -4:],
                                         F.cosine_similarity(q[:, None], keys, dim=2)), dim=2)
            if intrinsic:
                surprise, relative, correction, base = self.output(initial_hidden, hidden, physical, condition,
                                                                    centered=host_prob is not None)
            else:
                pair, observed, learned = self.output(hidden, physical, condition)
                if record is not None and measured is not None:
                    correction, base = observed[:, :, 0], learned[:, :, 0]
        else:
            pair = self.match[2](hidden)
        if not intrinsic:
            surprise, relative = pair.unbind(2)
        if intrinsic and host_prob is not None:
            log_mass = torch.zeros_like(relative)
            absolute = self.relation.logits(surprise)
        elif log_mass is not None:
            mode = self.response_mode
            if mode == "full":
                route_response = surprise
            else:
                # Project the *change* from the frozen physical responses. A
                # common change can depend on all four template observations.
                base_response, base_route = self.output.anchor(initial_hidden, physical, condition).unbind(2)
                change = surprise - base_response
                mean_change = change.mean(1, keepdim=True)
                if mode == "common":
                    surprise = base_response + mean_change
                elif mode == "routing":
                    surprise = base_response
                else:
                    surprise = base_response + (change - mean_change)
                route_response = base_response
            if mode in ("common", "contrast"):
                relative = base_route
                log_mass = torch.zeros_like(relative)
            else:
                # In constrained modes an updated response cannot leak back
                # into either normalized set of weights through log q.
                log_mass = log_mass + self.relation.confidence.tanh() * F.logsigmoid(self.relation.logits(route_response))
                relative = relative + log_mass
            absolute = self.relation.logits(surprise)
        attention = self.pooling_weights(z, keys, relative)
        if log_mass is None:
            average = surprise.mean(1, keepdim=True)
        else:
            # Only relative mass enters this mean. Subtracting a shared log mass
            # preserves its value when an absolute compatibility logit is extreme.
            mass = (log_mass - log_mass.amax(1,keepdim=True)).exp()
            average = ((mass / mass.mean(1, keepdim=True)) * surprise).mean(1, keepdim=True)
        if measured is not None and record is not None:
            prior = self.compatibility.agreement(measured, ids)
            physical_logit = torch.logit(prior.double(), eps=1.e-12).to(correction) - correction
            entry = dict(logits=-surprise, anchored_logits=physical_logit, physical_prior=prior,
                         correction=correction, base=-base, surprise=surprise, attention=attention,
                         distance=x[:, -4:], query=q, measured=measured, neighborhood=neighborhood, keys=keys)
            if log_mass is not None:
                entry.update(semantic_match_logits=absolute, relation_mass=mass)
            record.append(entry)
        return surprise, attention, average

    def relations(self, x, ids, query_delta=None, key_delta=None, **inputs):
        q, keys = self.relation_inputs(x, ids, query_delta, key_delta)
        response, attention, _ = self.pair_state(x, ids, q, keys, **inputs)
        return q, response, attention

    def forward(self, x, ids, query_delta=None, key_delta=None, **inputs):
        q, keys = self.relation_inputs(x, ids, query_delta, key_delta)
        surprise, attention, average = self.pair_state(x, ids, q, keys, **inputs)
        return self.readout(torch.cat((q, (attention * surprise).sum(1, keepdim=True), average), 1)).flatten()


def enrolled_class_profiles(counts, global_counts):
    """Class probabilities for a random enrolled draw given each reference identity."""
    counts = torch.as_tensor(counts, dtype=torch.float64)
    global_counts = torch.as_tensor(global_counts, dtype=torch.float64, device=counts.device)
    if (counts.ndim != 2 or global_counts.shape != counts.shape[1:] or (counts < 0).any()
            or (global_counts < 0).any() or global_counts.sum() <= 0):
        raise ValueError("Expected nonnegative enrollment class counts and at least one mapped observation")
    population = (global_counts + .5) / (global_counts.sum() + .5 * len(global_counts))
    return ((counts + 8 * population) / (counts.sum(1, keepdim=True) + 8)).float()


class TemplateMeasure(nn.Module):
    """A reference's class and physical agreement conditions both matching and evidence pooling."""

    def __init__(self, classes, width):
        super().__init__()
        self.register_buffer("classes", torch.full((512, classes), 1. / classes))
        self.register_buffer("location", torch.zeros(()))
        self.register_buffer("scale", torch.ones(()))
        self.modulation = nn.Parameter(torch.zeros(7, width + 1))
        self.confidence = nn.Parameter(torch.zeros(()))

    def logits(self, surprise):
        return (self.location - surprise) / self.scale

    def features(self, ids, host_prob, context, distance, physical, measured, neighborhood):
        profile = self.classes[ids]
        a = 2 * (host_prob[:, None] * profile).sum(2) - 1
        cells = context.reshape(len(context), 2, host_prob.shape[1] + 1)
        coverage = cells[:, :, -1:]
        # Occupied neighboring faces at the two spatial scales vote for the context class.
        surrounding = (cells[:, :, :-1] * coverage).sum(1) / coverage.sum(1).clamp_min(1.e-12)
        c = (2 * (surrounding[:, None] * profile).sum(2) - 1) * (coverage.sum(1) > 0)
        g = 2 * physical.agreement(measured, ids) - 1
        h = 2 * physical.agreement(neighborhood, ids) - 1
        return torch.stack((a, c, g, h, a*g, c*h, distance.tanh()), dim=2)


class MarginalReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mask", torch.eye(6)[2:])
        self.register_buffer("center", torch.zeros(6))
        self.register_buffer("scale", torch.ones(6))
        self.hidden = nn.Sequential(nn.Linear(6, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        self.output = nn.Linear(32, 4)

    def features(self, x):
        z = (x - self.center) / self.scale
        return self.hidden(z[:, None, :] * self.mask)


class EvidenceInteraction(nn.Module):
    """One learnable map of absolute joint distance, context discrepancy and template response."""
    def __init__(self, source):
        super().__init__()
        dims = slice(2,5)
        self.location = nn.Parameter(source.center[dims].clone())
        self.width = nn.Parameter(source.scale[dims].clone())
        first, _, self.shared, _ = source.hidden
        h = first.out_features
        self.input = nn.Linear(3,3*h).to(first.weight)
        self.output = nn.Linear(3*h,3).to(first.weight)
        with torch.no_grad():
            self.input.weight.copy_(torch.block_diag(*(first.weight[:,j:j+1] for j in range(2,5))))
            self.input.bias.copy_(first.bias.repeat(3))
            self.output.weight.copy_(torch.block_diag(*(source.output.weight[j:j+1] for j in range(3))))
            self.output.bias.copy_(source.output.bias[:3])
        self.hidden_width = h

    def forward(self,x):
        z = (x-self.location)/self.width.clamp_min(1.e-8)
        hidden = F.silu(self.input(z)).reshape(-1,3,self.hidden_width)
        return x + self.output(F.silu(self.shared(hidden)).flatten(1))


class JointVerifier(nn.Module):
    def __init__(self, context):
        super().__init__()
        self.verifier = TemplateVerifier(context)
        self.readout = MarginalReadout()
        self.register_buffer("offset", torch.zeros(()))
        self.register_buffer("width", torch.ones(()))

    def forward(self, x, ids, evidence):
        return self.integrate(self.verifier(x, ids), evidence)

    def integrate(self, surprise, evidence, readout=None, *, term_blocks=None):
        c = (surprise - self.offset) / self.width.clamp_min(1.e-8)
        # R1's fourth (shape) branch is absent, including its learned shift.
        if isinstance(self.readout, EvidenceInteraction):
            values = self.readout(torch.cat((evidence[:,2:4],c[:,None]),1))
        else:
            z = torch.cat((evidence, c[:, None], torch.zeros_like(c[:, None])), 1)
            shifts = self.readout.output(self.readout.features(z)).diagonal(dim1=1, dim2=2)
            values = z[:, 2:5] + shifts[:, :3]
        terms = values.clamp(0, 1) if readout is None else readout.calibrate(values, slice(0, 3))
        if term_blocks is not None:
            term_blocks.append(terms)
        return terms.sum(1)


def shortlist_local(model, enc, context, ranges, ids, joint, error, physical, *, term_blocks=None, record=None, distances=None):
    """Verify the four current joint templates with separate appearance and physical queries."""
    if distances is None:
        memory = model.joint_memory
        delta = enc.get("joint_residual")
        metric = hasattr(model, "bank_coordinates")
        features = model.joint_features(enc["appearance"],enc["geometry"],None if metric else delta)
        query = memory.coordinates(features,delta if metric else None)
        distances = torch.cat(
            [
                (x[:, None] - memory.bank.cpu()[j.cpu()]).norm(dim=2)
                for x, j in zip(query.split(4096), ids.split(4096))
            ]
        ).to(context.device)
    x = torch.cat((context, physical, ranges[:, None], torch.log1p(distances).float()), 1)
    if hasattr(model, "evidence_location"):
        d = model.standardize(joint, 3)
        residual = model.standardize(error, 4)
    else:
        q = model.score_quantiles[3]
        e = model.neighbor_quantiles
        d = (joint - q[3]) / (q[2] - q[0])
        residual = (error - e[3]) / (e[2] - e[0])
    z = torch.stack((torch.zeros_like(d), torch.zeros_like(d), d, residual), 1).float()
    scores, states = [], []
    for start in range(0, len(x), 4096):
        block = slice(start, start + 4096)
        inputs, ordered, evidence = x[block], ids[block], z[block]
        if "atg" in enc:
            dq, dk, state = model.post_interaction(enc["atg"][block], ordered, context[block],
                                                   physical[block], ranges[block])
            response = model.shortlist.verifier(inputs, ordered, dq, dk, measured=enc["observed_support"][block],
                                               neighborhood=enc["neighbor_support"][block],
                                               host_prob=enc["host_prob"][block], record=record)
            states.append(state)
        else:
            response = model.shortlist.verifier(inputs, ordered)
        scores.append(model.shortlist.integrate(response, evidence, getattr(model, "extension_readout", None),
                                               term_blocks=term_blocks))
    return torch.cat(scores).double(), torch.cat(states) if states else None


class LearnableReadout(nn.Module):
    """Extend bounded evidence calibration, ordered spatial pooling and region selection.

    Each calibrated channel interpolates between two monotone clipped ramps.
    The mixing weights include the boundary zero exactly. The first ramp uses
    the original shifts and scales upstream. Spatial changes are internal to
    the inherited softmax and tanh, keeping their original ranges.
    """

    def __init__(self, width):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(4))
        self.center = nn.Parameter(torch.full((4,), -0.25))
        self.log_scale = nn.Parameter(torch.full((4,), math.log(1.5)))
        self.geometry_mix = nn.Parameter(torch.zeros(()))
        self.order_logits = nn.Parameter(torch.zeros(2, 9, dtype=torch.float64))
        self.order_mix = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.edge_embed = nn.Linear(width, 16)
        self.edge_gate = nn.Linear(32, 1, bias=False)
        self.region_gate = nn.Linear(width, 4)
        nn.init.zeros_(self.edge_gate.weight)
        nn.init.zeros_(self.region_gate.weight)
        nn.init.zeros_(self.region_gate.bias)

    def calibrate(self, z, channels):
        base = z.clamp(0, 1)
        scale = self.log_scale[channels].clamp(-8, 8).exp().to(z)
        other = ((z - self.center[channels].to(z)) / scale).clamp(0, 1)
        return base + self.mix[channels].clamp(0, 1).to(z) * (other - base)

    def order(self, index):
        return self.order_logits[index], self.order_mix[index].clamp(0, 1)

    def edge_delta(self, h, rows, neighbors):
        center, other = h[rows, None], h[neighbors]
        pair = torch.cat((center * other, other - center), dim=-1)
        return self.edge_gate(pair).squeeze(-1)


class NativeR3(nn.Module):
    def __init__(self, width, classes):
        super().__init__()
        self.native_width, self.classes = width, classes
        self.detail = network(7, 32, 32)
        self.embedding = network(width + 32, 96, 48)
        self.appearance_adapter = nn.Linear(48, 48, bias=False)
        self.geometry_transfer = GeometryTransfer(width)
        self.region_readout = RegionReadout()
        self.alternate = network(48 + classes + 8, 192, 49)
        nn.init.zeros_(self.alternate[-1].weight)
        nn.init.zeros_(self.alternate[-1].bias)
        self.register_buffer("input_mean", torch.zeros(48 + classes + 8))
        self.register_buffer("input_scale", torch.ones(48 + classes + 8))
        self.appearance_memory = NormalMemory(48, retrieval="k4")
        self.geometry_memory = NormalMemory(64, retrieval="nearest")
        self.joint_memory = JointMemory()
        self.shared_scene = SharedScene()
        self.shortlist = JointVerifier(2 * (classes + 1))
        self.neighbor_weight = nn.Parameter(torch.empty(2 * (classes + 1), 112))
        self.neighbor_bias = nn.Parameter(torch.empty(112))
        for name, shape in [
            ("view_affine", (2,)),
            ("range_centers", (4,)),
            ("range_scales", (4,)),
            ("score_quantiles", (4, 4)),
            ("neighbor_quantiles", (4,)),
        ]:
            self.register_buffer(name, torch.empty(shape, dtype=torch.float64))
        self.neighborhood = nn.ModuleList(OrderedNeighborhood() for _ in range(2))
        self.edge_attention = network(7, 32, 1)
        nn.init.zeros_(self.edge_attention[-1].weight)
        nn.init.zeros_(self.edge_attention[-1].bias)
        self.calibration_shift = nn.Parameter(torch.zeros(6, dtype=torch.float64))
        self.calibration_log_scale = nn.Parameter(torch.zeros(6, dtype=torch.float64))
        self.appearance_log_weight = nn.Parameter(torch.zeros(2, dtype=torch.float64))
        self.support_gain = nn.Parameter(torch.ones(6, dtype=torch.float64))
        self.support_offset = nn.Parameter(torch.zeros(6, dtype=torch.float64))

    @staticmethod
    def edge_features(points, probs, rows, neighbors):
        # Pairwise cues are observed at deployment. The target local verifier
        # score never enters the affinity network.
        delta = points[neighbors] - points[rows, None]
        query, surrounding = probs[rows, None], probs[neighbors]
        overlap = torch.minimum(query, surrounding).sum(-1)
        return torch.stack((
            delta[:, :, :2].norm(dim=2).log1p(), delta[:, :, 2].abs().log1p(),
            delta[:, :, 3].abs(), overlap, query.amax(-1).expand_as(overlap),
            surrounding.amax(-1), points[rows, :3].norm(dim=1)[:, None].expand_as(overlap) / 50,
        ), -1)

    def spatial_prediction(self, logits, scores, delta=None, *, weight_blocks=None):
        weights = (logits if delta is None else logits + delta).softmax(-1)
        if weight_blocks is not None:
            weight_blocks.append(weights)
        return (weights * scores).sum(-1)

    def other_view(self, a, logits, physical, variance_delta=None):
        unit = F.normalize(a, dim=1)
        x = torch.cat((unit, logits, physical), 1)
        correction = self.alternate(((x - self.input_mean) / self.input_scale).clamp(-16, 16))
        # The squared RMS radius can include positive conditional view variance.
        variance = correction[:, 48]
        if variance_delta is not None:
            variance = variance + variance_delta.reshape_as(variance)
        return F.normalize(unit + correction[:, :48], dim=1), variance.clamp_min(0)

    def predict(self, observations, *, evidence=None, decomposition=None):
        inputs = native_measurements(observations, np.arange(len(observations.ids)))
        return self.predict_measurements(observations, inputs, evidence=evidence, decomposition=decomposition)

    def encode_measurements(self, obs, inputs, extensions=None):
        if obs.features.shape[1] != self.native_width or obs.logits.shape[1] != self.classes:
            raise ValueError("Native features or vocabulary differ from this fitted semantic adapter")
        x, patch, points = inputs
        values = []
        for start in range(0, len(x), 8192):
            block = slice(start, start + 8192)
            delta = None if extensions is None else {k: v[block] for k, v in extensions.items()}
            values.append(native_components(self, x[block], patch[block], delta))
        a, b, g, s = (torch.cat([r[j] for r in values]) for j in range(4))
        enc = dict(
            appearance=a,
            alternate_appearance=b,
            geometry=g,
            estimated_support=s.clamp(0, 1),
            semantic=-obs.logits,
            semantic_full=-obs.logits,
            physical=x[:, -8:],
        )
        enc["view_variance"] = torch.cat([r[4] for r in values])
        sample = dict(xyzi=points)
        return sample, enc

    def predict_measurements(self, obs, inputs, *, evidence=None, decomposition=None, reference_context=None):
        sample, enc = self.encode_measurements(obs, inputs)
        if reference_context is not None:
            if reference_context.shape != (len(obs.ids), 2 * (self.classes + 1)):
                raise ValueError("Precomputed full-scan reference context is not aligned with source rows")
            enc["reference_context"] = reference_context
        pred = self.score_encoded(sample, enc, evidence=evidence, decomposition=decomposition)
        pred["slots"] = obs.ids
        return pred

    def excess(self, value, q, index, readout=None):
        # Preserve native scalar promotion before applying an adjustable affine
        # calibration and the inherited positive, bounded support transformation.
        z = (value - q[3]) / (q[2] - q[0])
        z = z * self.calibration_log_scale[index].to(z).exp() + self.calibration_shift[index].to(z)
        return z.clamp(0, 1) if readout is None else readout.calibrate(z, 3)

    @staticmethod
    def appearance_coordinates(first, alternate, memory):
        a, b = (F.normalize(v.double().cpu(),dim=1) for v in (first, alternate))
        metric = memory.metric.cpu()
        return ((a+b)*.5) @ metric, ((a-b)*.5) @ metric

    @staticmethod
    def marginal(query, memory, alternate=None):
        # Bank ordering breaks exact ties. Only selected distances carry gradients.
        if alternate is not None:
            query, displacement = NativeR3.appearance_coordinates(query, alternate, memory)
        else:
            query = F.normalize(query.double().cpu(),dim=1) @ memory.metric.cpu()
        bank = memory.bank.cpu()
        count = 1 if memory.retrieval == "nearest" else 4
        ids = reference_indices(query,bank,count,memory.search_threads)
        delta = query - bank[ids[:, -1]]
        if alternate is not None:
            delta = torch.cat((delta, displacement), 1)
        return torch.linalg.vector_norm(delta, dim=1), ids

    def retrieve(self, enc, *, with_distances=False):
        device = enc["semantic"].device
        parts, refs, distances = [], [], []
        start = 0
        for a, g, alt in zip(
            *(enc[k].split(8192) for k in ("appearance", "geometry", "alternate_appearance"))
        ):
            radius, _ = self.marginal(a, self.appearance_memory, alt)
            radius = (radius.square() + enc["view_variance"][start : start + len(a)].double().cpu()).sqrt()
            geo, _ = self.marginal(g, self.geometry_memory)
            delta = enc["joint_residual"][start:start + len(a)] if "joint_residual" in enc else None
            metric = hasattr(self, "bank_coordinates")
            features = self.joint_features(a,g,None if metric else delta)
            residual = delta if metric else None
            if hasattr(self,"outcome"):
                query = self.joint_memory.coordinates(features,residual)
                ids,observed = self.outcome.select(query,self.joint_memory,self.shortlist.verifier)
                if hasattr(self.outcome,"unconditional_support"):
                    bank = self.joint_memory.bank.cpu()
                    nearest = reference_indices(query,bank,1,self.joint_memory.search_threads)[:,0]
                    joint = (query-bank[nearest]).norm(dim=1).to(device)
                else:
                    joint = observed[:,0]
                if with_distances:
                    distances.append(observed)
            else:
                selected = self.joint_memory(features,all_distances=with_distances,residual=residual)
                joint,ids = selected[:2]
                if with_distances:
                    distances.append(selected[2])
            start += len(a)
            parts.append(
                torch.stack(
                    (radius.to(device) * self.view_affine[0] + self.view_affine[1], geo.to(device), joint), 1
                )
            )
            refs.append(ids)
        radius, geo, joint = torch.cat(parts).T
        result = (radius,geo,joint,torch.cat(refs))
        return (*result,torch.cat(distances)) if with_distances else result

    def joint_features(self, appearance, geometry, delta=None):
        a, g = self.shared_scene(appearance, geometry)
        features = torch.cat((F.normalize(appearance, dim=1), F.normalize(geometry, dim=1), a - g), dim=1)
        return features if delta is None else features + delta

    def neighbor_residual(self, design, target):
        inputs = torch.as_tensor(design, device=target.device, dtype=torch.float32)
        expected = inputs @ self.neighbor_weight + self.neighbor_bias
        return (target - expected).square().sum(1)

    def score_encoded(self, sample, enc, *, evidence=None, decomposition=None, appearance_quantiles=None):
        """Pool marginal appearance, geometry support and four-template compatibility per return."""
        xyz = sample["xyzi"][:, :3].detach().cpu().numpy()
        energy = enc["semantic"]
        device = energy.device
        selected = self.retrieve(enc,with_distances=hasattr(self,"rank_attention"))
        radius,geo,joint,ids = selected[:4]
        context = enc.get("reference_context")
        if context is None:
            design = neighbor_design(sample, enc, np.arange(len(xyz)))
            context = torch.as_tensor(design, device=device, dtype=energy.dtype)
        ranges = torch.linalg.vector_norm(sample["xyzi"][:, :3], dim=1)
        if hasattr(self,"semantic_law"):
            points = torch.cat((ranges[:,None],enc["observed_support"],context),1).float()
            ambiguity = self.semantic_law(points,(-energy).softmax(1))
        else:
            ambiguity = p.semantic_ambiguity(energy)
        values = torch.stack((ambiguity, radius, geo, joint), 1)
        if hasattr(self, "evidence_location"):
            normalized = self.standardize(values[:, :2], slice(0, 2))
        else:
            q = self.score_quantiles
            normalized = (values[:, :2] - q[:2, 1]) / (q[:2, 2] - q[:2, 0])
        raw = (normalized * self.appearance_log_weight.exp()).sum(1)
        distance = np.linalg.norm(xyz.astype(np.float64), axis=1)
        near, dist = other_neighbors(xyz, 32)
        near, dist = near[:, :8], dist[:, :8]
        readout = getattr(self, "extension_readout", None)
        if hasattr(self, "rank_attention"):
            knots = self.range_centers
            r = torch.as_tensor(distance, device=knots.device).clamp(knots[0],knots[-1])
            hi = torch.searchsorted(knots,r).clamp(1,len(knots)-1)
            lo = hi-1
            slope = (self.range_scales[hi]-self.range_scales[lo])/(knots[hi]-knots[lo])
            scale = (self.range_scales[lo]+slope*(r-knots[lo])).clamp_min(1.e-8)
            smooth = self.rank_attention(0, raw/scale, near, dist <= 1.)
            composed = self.rank_attention(1, smooth, near, dist <= .25)
        else:
            scale = np.interp(distance, self.range_centers.cpu().numpy(), self.range_scales.cpu().numpy())
            order = (None, None) if readout is None else (readout.order(0), readout.order(1))
            smooth = self.neighborhood[0](raw / torch.as_tensor(scale, device=device), near, dist <= 1.0,
                                          order_weights=order[0])
            composed = self.neighborhood[1](smooth, near, dist <= 0.25, maximum=True, order_weights=order[1])
        if appearance_quantiles is None:
            appearance_quantiles = torch.quantile(composed, composed.new_tensor([0.25, 0.5, 0.75]))
        low, mid, high = appearance_quantiles
        if evidence is not None:
            evidence["appearance_quantiles"] = appearance_quantiles
        if high - low <= 1e-12:
            raise ValueError("Degenerate scan scale")
        appearance = (composed - mid) / (high - low)
        scale_support = enc["estimated_support"]
        if hasattr(self,"ray_support"):
            scale_support = self.ray_support(xyz,scale_support)
        if hasattr(self, "evidence_location"):
            z = self.standardize(geo, 2) * self.calibration_log_scale[0].to(geo).exp() + self.calibration_shift[0].to(geo)
            distance_support = readout.calibrate(z, 3)
        else:
            distance_support = self.excess(geo, q[2], 0, readout)
        geom = torch.maximum(distance_support, scale_support)
        if readout is not None:
            mean = (distance_support + scale_support) * 0.5
            geom = geom + readout.geometry_mix.clamp(0, 1) * (mean - geom)
        target = torch.cat([F.normalize(enc[k], dim=1) for k in ("appearance", "geometry")], 1)
        neighbors = torch.as_tensor(near, device=device, dtype=torch.long)
        probs = (-energy).softmax(1)
        enc["host_prob"] = probs
        row_blocks = torch.arange(len(xyz), device=device).split(8192)
        # Compute the eight shared affinities once. Before verification these weights pool
        # observations, independent of template and score. The inherited spatial readout
        # can subsequently refine the same logits with the verifier's joint relation.
        logits = torch.cat([self.edge_attention(self.edge_features(sample["xyzi"], probs, rows, neighbors[rows])
                                                ).squeeze(-1) for rows in row_blocks])
        if "observed_support" in enc:
            enc["neighbor_support"] = torch.cat([(logits[rows].softmax(1)[:, :, None]
                                                  * enc["observed_support"][neighbors[rows]]).sum(1)
                                                 for rows in row_blocks])
        term_blocks = [] if decomposition is not None else None
        record = [] if evidence is not None else None
        local_score, relation = shortlist_local(
            self, enc, context, ranges, ids, joint, self.neighbor_residual(context, target), enc["physical"],
            term_blocks=term_blocks, record=record, distances=selected[4] if len(selected)>4 else None
        )
        delta = readout.region_gate(relation) if relation is not None else None
        if hasattr(self, "rank_attention"):
            gain = self.point_gain * (1 + delta[:,:3].double().tanh())
            a = appearance * gain[:,0] + self.point_offset[0]
            g = geom * gain[:,1] + self.point_offset[1]
            delta = delta[:,3:]
        else:
            a = appearance * self.support_gain[0] + self.support_offset[0]
            g = geom * self.support_gain[1] + self.support_offset[1]
        semantic = energy.argmin(1)
        edge_state = readout.edge_embed(relation) if relation is not None else None
        blocks = []
        weight_blocks = [] if decomposition is not None else None
        for rows in row_blocks:
            ids_near = neighbors[rows]
            edge_delta = readout.edge_delta(edge_state, rows, ids_near) if relation is not None else None
            blocks.append(self.spatial_prediction(logits[rows], local_score[ids_near], edge_delta, weight_blocks=weight_blocks))
        local = torch.cat(blocks)
        if hasattr(self, "rank_attention"):
            local = local * gain[:,2]
        if evidence is not None:
            evidence.update({k: enc[k] for k in ("appearance", "alternate_appearance", "geometry",
                                                  "estimated_support", "view_variance", "physical")})
            if "joint_residual" in enc:
                evidence["joint_residual"] = enc["joint_residual"]
            if record:
                evidence["compatibility"] = {k: torch.cat([r[k] for r in record]) for k in record[0]}
            evidence.update(reference_context=context, range=ranges, estimated_support=scale_support)
            evidence["neighbors"] = neighbors
            evidence.update(A=appearance, G=geom, local_score=local_score, spatial=local)
            evidence.update(
                reference_ids=ids, appearance_radius=radius, geometry_distance=geo, joint_distance=joint
            )
        score = (a + g + local).float()
        point = torch.stack((score, a.float(), g.float(), local.float()), 1)
        structure = region_structure(xyz, semantic.detach().cpu().numpy())
        region = region_features(structure, score)
        score = self.region_readout(point, region, delta)
        if evidence is not None:
            evidence.update(point_before_region=point, region=region, region_groups=structure[1])
        if decomposition is not None:
            decomposition.update(region_structure=structure, region_delta=delta, local_terms=torch.cat(term_blocks),
                                 edge_weights=torch.cat(weight_blocks))
        return dict(score=score, semantic=semantic, logits=-energy)


def attention_block(width, heads):
    return nn.TransformerEncoderLayer(width, heads, 3 * width, dropout=0., activation="gelu",
                                      batch_first=True, norm_first=True)


class RelativeMetric(nn.Module):
    """Change a fitted metric W to W(I+D), with ||D||_2 < 1/2."""

    def __init__(self, width):
        super().__init__()
        self.displacement = nn.Parameter(torch.zeros(width, width, dtype=torch.float64))

    def forward(self, original):
        delta = self.displacement
        return original + original @ (0.5 * delta / (1 + torch.linalg.vector_norm(delta)))


def occupied_cells(xyz, meters):
    cells = np.floor(xyz.astype(np.float64) / meters).astype(np.int64)
    cells -= cells.min(0)
    key = np.ravel_multi_index(cells.T, tuple(cells.max(0) + 1))
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    return inverse, counts, order


def cell_support(xyz, inverse, counts, order):
    """Cell count, horizontal extent, vertical relief and RMS orthogonal plane departure (metres).

    The minimum eigenvalue of centered metric covariance is the least-squares plane residual variance.
    Fewer than four returns always admit a plane through every observed point.
    """
    starts = np.r_[0, counts.cumsum()[:-1]]
    ordered = xyz[order].astype(np.float64)
    center = np.add.reduceat(ordered, starts, axis=0) / counts[:, None]
    offsets = ordered - np.repeat(center, counts, axis=0)
    outer = offsets[:, :, None] * offsets[:, None, :]
    covariance = np.add.reduceat(outer, starts, axis=0) / counts[:, None, None]
    spread = covariance.diagonal(axis1=1, axis2=2)
    thickness = np.zeros(len(counts))
    valid = counts >= 4
    thickness[valid] = np.sqrt(np.linalg.eigvalsh(covariance[valid])[:, 0].clip(min=0))
    evidence = np.column_stack((np.log1p(counts), np.sqrt(spread[:, :2].sum(1)), np.sqrt(spread[:, 2]), thickness))
    return evidence[inverse].astype(np.float32)


def measured_support(xyz):
    return np.column_stack([cell_support(xyz, *occupied_cells(xyz, width)) for width in (0.35, 1.4)])


class PhysicalProfile(nn.Module):
    """A template’s enrolled physical profile supplies the measured block of the joint projection."""

    def __init__(self):
        super().__init__()
        self.register_buffer("profiles", torch.zeros(512, 8))
        self.register_buffer("scale", torch.ones(8))

    def agreement(self, measured, ids):
        residual = (measured[:, None] - self.profiles[ids]) / self.scale
        return (-0.5 * residual.square().mean(2)).exp()

    def design(self, measured, neighborhood, ids):
        means = self.profiles[ids]
        center_delta = (measured[:, None] - means) / self.scale
        neighbor_delta = (neighborhood[:, None] - means) / self.scale
        return F.pad(torch.cat((center_delta.square(), neighbor_delta.square()), 2), (1, 0), value=1.)


class ScanHierarchy(nn.Module):
    """Aggregate learned appearance and raw-return states within nested metric cells."""

    def __init__(self, native_width, classes, width):
        super().__init__()
        self.appearance = network(native_width + classes + 7, 2 * width, width)
        self.point = network(6, width, width)
        self.local = network(2 * width, 2 * width, width)
        self.appearance_levels = nn.ModuleList(network(2 * width + 4, 2 * width, width) for _ in range(2))
        self.physical_levels = nn.ModuleList(network(2 * width + 4, 2 * width, width) for _ in range(2))

    def forward(self, observations, inputs):
        measured, patch, points = inputs
        # Omit the eight inherited physical moments from the appearance input.
        appearance = self.appearance(measured[:, :-8])
        local = []
        for block in patch.split(2048):
            fine = self.point(block)
            local.append(self.local(torch.cat((fine.mean(1), fine.amax(1)), 1)))
        geometry = torch.cat(local)
        xyz = observations.xyz
        support = []
        for meters, appearance_level, physical_level in zip(
            (0.35, 1.4), self.appearance_levels, self.physical_levels
        ):
            inverse, counts, indices = occupied_cells(xyz, meters)
            support.append(cell_support(xyz, inverse, counts, indices))
            order = torch.as_tensor(indices, device=points.device)
            group = torch.as_tensor(inverse, device=points.device)
            count = torch.as_tensor(counts, device=points.device)
            features = torch.cat((appearance, geometry, points[:, :3]), 1)
            mean = torch.segment_reduce(features[order], "mean", lengths=count)[group]
            a, g, center = mean.split((appearance.shape[1], geometry.shape[1], 3), dim=1)
            location = torch.cat(((points[:, :3] - center) / meters, count[group, None].log1p()), 1)
            # Each scale conveys its own surface state and position within the cell.
            # Appearance and raw geometry stay independent until template interaction.
            appearance = appearance + appearance_level(torch.cat((appearance, a, location), 1))
            geometry = geometry + physical_level(torch.cat((geometry, g, location), 1))
        return torch.stack((appearance, geometry), 1), torch.as_tensor(np.column_stack(support), device=points.device)


class FunctionPreservingATG(NativeR3):
    """One native scoring graph with learned expansions before and after hard retrieval."""

    def __init__(self, native_width, classes, width=64):
        super().__init__(native_width, classes)
        self.width = width
        self.hierarchy = ScanHierarchy(native_width, classes, width)
        self.bank_projection = nn.ModuleList(nn.Linear(size, width) for size in (48, 64, 128))
        self.template_identity = nn.Parameter(torch.randn(3, 512, width) * 0.02)
        self.template_pool = nn.Parameter(torch.randn(3, width) * 0.02)
        self.role = nn.Parameter(torch.randn(6, width) * 0.02)
        self.interaction = attention_block(width, 4)
        self.expansion = nn.ModuleDict({
            "appearance": nn.Linear(width, 48), "alternate": nn.Linear(width, 48),
            "variance": nn.Linear(width, 1), "geometry": nn.Linear(width, 64),
            "support": nn.Linear(width, 1), "joint_residual": nn.Linear(2 * width, 128),
        })
        self.blind_semantic = network(2 * (classes + 1), width, width)
        self.blind_physical = network(9, width, width)
        self.blind_query = nn.Linear(2 * width, width)
        self.query_delta = nn.Linear(width + 1, 64)
        self.key_delta = nn.Linear(width + 1, 64)
        self.extension_readout = LearnableReadout(width)
        self.shortlist.verifier.enable_joint_projection(classes)
        self.register_buffer("reference_prior", torch.full((4, 512), 1. / 512))
        for head in (*self.expansion.values(), self.query_delta, self.key_delta):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for memory, name in self.metric_parameters():
            size = getattr(memory, name).shape[1]
            nn.utils.parametrize.register_parametrization(memory, name, RelativeMetric(size))
            memory.parametrizations[name].original.requires_grad_(False)

    def learn_pooling(self):
        if hasattr(self, "rank_attention"):
            return
        self.rank_attention = RankAttention().to(self.range_scales.device)
        self.rank_attention.inherit(self)
        # One relation query controls both the three point evidence coordinates
        # and the four regional representatives. Preserve the fitted regional rows.
        old = self.extension_readout.region_gate
        gate = nn.Linear(old.in_features,7).to(old.weight)
        with torch.no_grad():
            gate.weight.zero_()
            gate.bias.zero_()
            gate.weight[3:].copy_(old.weight)
            gate.bias[3:].copy_(old.bias)
        self.extension_readout.region_gate = gate
        self.point_gain = nn.Parameter(torch.cat((self.support_gain[:2].detach(), self.support_gain.new_ones(1))))
        self.point_offset = nn.Parameter(self.support_offset[:2].detach().clone())
        del self.support_gain, self.support_offset
        self.shortlist.readout = EvidenceInteraction(self.shortlist.readout)
        del self.neighborhood, self.extension_readout.order_logits, self.extension_readout.order_mix
        scales = self.range_scales
        del self.range_scales
        self.range_scales = nn.Parameter(scales)
        output = self.shortlist.verifier.output
        output.level_physical = nn.Parameter(output.level_physical)
        self.shortlist.offset = nn.Parameter(self.shortlist.offset)
        self.shortlist.width = nn.Parameter(self.shortlist.width)

    def learn_evidence_scale(self):
        q = torch.cat((self.score_quantiles, self.neighbor_quantiles[None]))
        self.evidence_location = nn.Parameter(torch.cat((q[:2, 1], q[2:, 3])))
        self.evidence_width = nn.Parameter(q[:, 2] - q[:, 0])
        del self.score_quantiles, self.neighbor_quantiles

    def standardize(self, observation, index):
        return (observation - self.evidence_location[index]) / self.evidence_width[index].clamp_min(1.e-8)

    def metric_parameters(self):
        return ((self.appearance_memory, "metric"), (self.geometry_memory, "metric"),
                (self.joint_memory, "transform"))

    @classmethod
    def from_reference(cls, reference, width=64, *, seed=SEED):
        """Copy the full fitted graph, leaving expansion initialization reproducible."""
        if type(reference) is not NativeR3:
            raise ValueError("Unified initialization requires the connected-surface Native R3 model")
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            model = cls(reference.native_width, reference.classes, width)
        state = model.state_dict()
        source = reference.state_dict()
        for key, value in source.items():
            if key in ("appearance_memory.metric", "geometry_memory.metric", "joint_memory.transform"):
                module, name = key.split(".")
                key = f"{module}.parametrizations.{name}.original"
            key = key.replace("shortlist.verifier.match.2.", "shortlist.verifier.output.learned.")
            state[key] = value
        model.load_state_dict(state, strict=True)
        return model.to(reference.input_mean.device).train(reference.training)

    @torch.no_grad()
    def learn_direct_summaries(self, summaries=None):
        """Initialize the two sufficient vectors from live pools or a serialized reduced field."""
        if summaries is None:
            _, pooled = self.template_tokens()
            summaries = pooled[:2]
        self.marginal_summaries = nn.Parameter(summaries.detach().clone())
        self.joint_template_projection = self.bank_projection[2]
        self.joint_identity = nn.Parameter(self.template_identity[2].detach().clone())
        self.joint_pool = nn.Parameter(self.template_pool[2].detach().clone())
        self.role = nn.Parameter(torch.cat((self.role[:2], self.role[-2:])).detach())
        del self.bank_projection, self.template_identity, self.template_pool

    def template_tokens(self):
        if hasattr(self, "marginal_summaries"):
            keys = self.joint_template_projection(self.joint_memory.bank.float()) + self.joint_identity + self.role[-2]
            weights = (keys*self.joint_pool).sum(1).div(math.sqrt(self.width)).softmax(0)
            # The native batched CUDA reduction uses a different FP32 sum order
            # for a singleton batch. A stride-zero view retains exact initialization.
            weighted_keys = keys * weights[:,None]
            pooled = weighted_keys.expand(2,-1,-1).sum(1)[0]
            return keys, torch.cat((self.marginal_summaries,pooled[None]))
        banks = (self.appearance_memory.bank, self.geometry_memory.bank, self.joint_memory.bank)
        keys = torch.stack([project(bank.float()) for project, bank in zip(self.bank_projection, banks)])
        keys = keys + self.template_identity + self.role[2:5, None]
        # One bank-wide normal knowledge token per role, independent of the scan.
        weights = (keys * self.template_pool[:, None]).sum(2).div(math.sqrt(self.width)).softmax(1)
        return keys[2], (keys * weights[:, :, None]).sum(1)

    def pre_interaction(self, tokens, global_templates):
        roles = tokens + self.role[None, :2]
        inputs = torch.cat((roles, global_templates.expand(len(tokens), -1, -1)), 1)
        return self.interaction(inputs)[:, :2]

    def encode_measurements(self, obs, inputs):
        independent, measured = self.hierarchy(obs, inputs)
        a, g = independent.unbind(1)
        _, global_templates = self.template_tokens()
        tokens = torch.cat([self.pre_interaction(block, global_templates) for block in independent.split(1024)])
        # The two absolute metrics keep their own observation paths even after
        # fitting. Shared template knowledge changes the joint query and verifier.
        extensions = {name: self.expansion[name](a) for name in ("appearance", "alternate", "variance")}
        extensions.update({name: self.expansion[name](g) for name in ("geometry", "support")})
        for name in ("variance", "support"):
            extensions[name] = extensions[name].flatten()
        sample, enc = super().encode_measurements(obs, inputs, extensions=extensions)
        enc["atg"] = tokens
        enc["observed_support"] = measured
        enc["joint_residual"] = self.expansion["joint_residual"](tokens.flatten(1))
        return sample, enc

    def reference_range_bin(self, ranges):
        cuts = (self.range_centers[1:] + self.range_centers[:-1]) * 0.5
        return torch.bucketize(ranges.flatten().contiguous(), cuts.to(ranges))

    def blind_context(self, context, physical, ranges, global_templates):
        # The semantic and physical inputs are surrounding-cell statistics. Neither
        # the center coordinate being matched nor its retrieved identities enter.
        a = self.blind_semantic(context)
        g = self.blind_physical(torch.cat((physical, ranges.reshape(-1, 1) / 50), 1))
        tokens = self.pre_interaction(torch.stack((a, g), 1), global_templates)
        return self.blind_query(tokens.flatten(1))

    def context_distribution(self, context, physical, ranges, keys, global_templates):
        query = self.blind_context(context, physical, ranges, global_templates)
        log_prior = self.reference_prior[self.reference_range_bin(ranges)].log()
        logits = log_prior + (query @ keys.T) / math.sqrt(self.width)
        return query, log_prior, logits

    def context_logits(self, context, physical, ranges):
        return self.context_distribution(context, physical, ranges, *self.template_tokens())[2]

    def post_interaction(self, tokens, ids, context, physical, ranges):
        keys, global_templates = self.template_tokens()
        query, log_prior, logits = self.context_distribution(context, physical, ranges, keys, global_templates)
        conditional = logits.log_softmax(1)
        ratio = (log_prior.gather(1, ids) - conditional.gather(1, ids)).unsqueeze(2)
        # The same interaction weights now verify the four actual retrieved events.
        # Query-conditioned token copies cannot modify a persistent metric coordinate.
        joint = torch.cat((tokens, query[:, None] + self.role[-1], keys[ids]), 1)
        result = self.interaction(joint)
        shared = result[:, 2]
        q_delta = self.query_delta(torch.cat((shared, ratio.mean(1)), 1))
        k_delta = self.key_delta(torch.cat((result[:, 3:], ratio), 2))
        return q_delta, k_delta, shared


def install_native_projection(model,weight):
    """One trainable native-to-A coordinate map replaces the random detail embedding and adapter."""
    projection = nn.Linear(model.native_width,48,bias=False,device=model.view_affine.device)
    with torch.no_grad():
        projection.weight.copy_(weight)
    model.embedding = projection
    model.detail = None
    model.appearance_adapter = None


def angular_basis(features):
    # Equal return weights in the cosine metric: preserve as much uncentered unit-vector
    # energy as a 48-dimensional orthogonal projection can retain on the enrollment scans.
    x = np.asarray(features,dtype=np.float64)
    x = x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-12)
    _,basis = np.linalg.eigh(x.T@x/len(x))
    return basis[:,-48:]


def restore_unified(model, state):
    """Migrate previous projections exactly; partially missing recent checkpoints remain invalid."""
    prefix = "shortlist.verifier."
    state = dict(state)
    if "marginal_summaries" in state:
        summaries = state["marginal_summaries"]
        if summaries.shape != (2,model.width):
            raise ValueError("Expected one appearance and one geometry summary")
        model.learn_direct_summaries(summaries)
    if "embedding.weight" in state:
        install_native_projection(model,state["embedding.weight"])
    if "semantic_law.knots" in state:
        model.semantic_law = SemanticLaw(model.classes,state["semantic_law.knots"],state["semantic_law.values"])
    if "ray_support.knots" in state:
        density = RayDensity(state["ray_support.density.center"],state["ray_support.density.scale"])
        model.ray_support = RaySupport(density,state["ray_support.knots"],state["ray_support.values"])
    if "outcome.center" in state:
        model.outcome = OutcomeHead(state["outcome.center"],state["outcome.scale"],8,model.classes)
        if "outcome.unconditional_support" in state:
            model.outcome.register_buffer("unconditional_support",state["outcome.unconditional_support"].clone())
    if "bank_coordinates" in state:
        model.register_buffer("bank_coordinates", state["bank_coordinates"].clone())
    if "evidence_location" in state:
        model.learn_evidence_scale()
    mode_id = state.get(prefix + "response_mode_id")
    if mode_id is not None:
        verifier = model.shortlist.verifier
        if int(mode_id) == len(RESPONSE_MODES):
            verifier.use_centered_utility()
            for key in ("route_physical", "raw_route"):
                value = state.get(prefix + "output." + key)
                if value is not None:
                    verifier.output.register_buffer(key, torch.empty_like(value))
        else:
            verifier.constrain_response(RESPONSE_MODES[int(mode_id)])
    if "rank_attention.weights" in state:
        model.learn_pooling()
    defaults = model.state_dict()
    if prefix + "match.2.weight" in state:
        for key in ("weight", "bias"):
            state[prefix + "output.learned." + key] = state.pop(prefix + "match.2." + key)
        measured = torch.zeros_like(defaults[prefix + "output.measured"])
        previous = prefix + "compatibility.coefficients"
        if previous in state:
            measured[0].copy_(state.pop(previous))
        else:
            for key in ("compatibility.scale", "compatibility.profiles"):
                state[prefix + key] = defaults[prefix + key]
        state[prefix + "output.measured"] = measured
        state.update({k: v for k, v in defaults.items() if k.startswith(prefix + "relation.")})
    model.load_state_dict(state, strict=True)


def load_model(path=DEFAULT_CHECKPOINT, *, init_seed=SEED, device="cuda"):
    """Load the unified pointwise detector for prediction or official evaluation."""
    p.configure_runtime()
    p.seed_all(init_seed)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("kind") != "function-preserving-atg":
        raise ValueError("Expected a function-preserving A/T/G checkpoint")
    model = FunctionPreservingATG(saved["native_width"], saved["classes"], width=saved["width"])
    restore_unified(model, saved["model"])
    model.to(device).eval()
    if hasattr(model,"ray_support"):
        model.ray_support.cpu()
    return model


def _load_reference():
    """Load the connected-surface teacher for initialization and normal targets."""
    if p.digest(APPEARANCE_SOURCE) != APPEARANCE_SOURCE_SHA:
        raise ValueError("Function-preserving initialization requires the exact connected Native R3 source")
    p.configure_runtime()
    p.seed_all(SEED)
    saved = torch.load(APPEARANCE_SOURCE, map_location="cpu", weights_only=True)
    state = saved["model"]
    classes = state["input_mean"].numel() - 48 - 8
    model = NativeR3(saved["native_width"], classes).cuda().eval()
    # The source export also contains retired Gaussian statistics and scene-gate weights.
    model.load_state_dict({name: state[name] for name in model.state_dict()})
    return model.requires_grad_(False)


def physical_patches(obs, rows):
    """Gather relative returns at the fine, part and region scales for physical supervision."""
    xyzi = obs.metric_returns()
    rows = np.asarray(rows, dtype=np.int64)
    xyz = xyzi[:, :3]
    query = xyz[rows]
    references = [np.arange(len(xyz))]
    for width in (0.35, 1.4):
        cells = np.floor(xyz / width).astype(np.int64)
        _, ids = np.unique(cells, axis=0, return_index=True)
        references.append(ids)
    patches = []
    for refs in references:
        # Keep the original neighbor query size and order, including equal-distance ties.
        tree = cKDTree(xyz[refs])
        k = min(len(refs), 65)
        _, order = tree.query(query, k=np.arange(1, k + 1), workers=1)
        ids = refs[order]
        other = ids != rows[:, None]
        select = np.argsort(~other, axis=1, kind="stable")[:, :16]
        chosen = np.take_along_axis(ids, select, axis=1)
        valid = np.take_along_axis(other, select, axis=1)
        patch = np.zeros((len(rows), 16, 6), np.float32)
        values = xyzi[chosen].copy()
        values[:, :, :3] -= query[:, None]
        n = chosen.shape[1]
        patch[:, :n, :4] = values * valid[:, :, None]
        patch[:, :n, 4] = valid * float(obs.intensity is not None)
        patch[:, :n, 5] = valid
        patches.append(patch)
    return torch.as_tensor(np.stack(patches, axis=1), device=obs.features.device)


def normal_fit_groups(fit):
    """Separate template, scale and optimizer scans in blocks of consecutive fit frames."""
    blocks = ([], [], [])
    for frame, record in fit:
        role = min((frame // 10) % 7, 2)
        blocks[role].append((frame, record))
    return blocks


def surface_planes(patches):
    """Local planes from actual fine returns. Reject edges, poor extent and noisy fits."""
    xyz = patches[:, :, :3].astype(np.float64)
    keep = (patches[:, :, 5] > 0) & ((xyz*xyz).sum(2) <= 0.6**2)
    n = keep.sum(1).clip(min=1)
    mean = (xyz * keep[:, :, None]).sum(1) / n[:, None]
    delta = (xyz - mean[:, None]) * keep[:, :, None]
    variance = delta.transpose(0, 2, 1) @ delta / n[:, None, None]
    eigen, vectors = np.linalg.eigh(variance)
    center_in_plane = np.einsum("bi,bij->bj", mean, vectors)
    eccentricity = (center_in_plane[:, 1:]**2 / eigen[:, 1:].clip(min=1e-10)).sum(1)
    valid = ((n >= 7) & (eigen[:, 1] > 0.012**2) & (eigen[:, 0] < 0.12*eigen[:, 1])
             & (np.abs(center_in_plane[:, 0]) <= .035) & (eccentricity <= 1.5))
    return vectors[:, :, 0], valid


def surface_repeats(data, labels):
    """Adjacent observations on a mutually registered, planar surface over three frames.

    Require a closed correspondence triangle, agreement of both observed tangent
    planes, and unambiguous mutual-nearest association. These are surface
    correspondences; lidar and ego poses alone cannot establish material identity.
    Unknown fine labels may match each other without creating a new class.
    """
    frames = data["frame"]
    world, normal = data["world"], data["normal_world"]
    valid = data["surface_valid"]
    order = np.argsort(frames, kind="stable")
    frame, starts = np.unique(frames[order], return_index=True)
    indices = dict(zip(frame, np.split(order, starts[1:])))
    trees = {f: cKDTree(world[rows]) for f, rows in indices.items()}

    def pair(a, b):
        left, right = indices[a], indices[b]
        dist, dst = trees[b].query(world[left], k=2)
        back, src = trees[a].query(world[right], k=2)
        local = dst[:, 0]
        j = right[local]
        offset = world[left]-world[j]
        gate = ((np.arange(len(left)) == src[local, 0]) & (dist[:, 0] <= .15)
                & (dist[:, 0] < .8*dist[:, 1]) & (back[local, 0] < .8*back[local, 1])
                & valid[left] & valid[j] & (labels[left] == labels[j])
                & (np.abs((normal[left]*normal[j]).sum(1)) >= .95)
                & (np.abs((offset*normal[left]).sum(1)) <= .035)
                & (np.abs((offset*normal[j]).sum(1)) <= .035))
        return np.where(gate, local, -1)

    adjacent = {f: pair(f, f+1) for f in frame if f+1 in indices}
    pairs = []
    for f, first in adjacent.items():
        if f+1 not in adjacent:
            continue
        second, cross = adjacent[f+1], pair(f, f+2)
        ok = (first >= 0) & (cross >= 0) & (second[first.clip(min=0)] == cross)
        if ok.any():
            a, b, c = indices[f][ok], indices[f+1][first[ok]], indices[f+2][cross[ok]]
            pairs.extend((np.stack((a, b), 1), np.stack((b, c), 1)))
    return np.unique(np.concatenate(pairs), axis=0) if pairs else np.empty((0, 2), dtype=np.int64)


def physical_targets(left, right):
    """Squared Gaussian MMD of actual metric return offsets at each shared scale.

    The biased empirical kernel mean distance includes each set's diagonal
    terms. Empty scales supply no witness. A pair with no common scale gets NaN.
    """
    x, y = left[..., :3], right[..., :3]
    a, b = left[..., 5], right[..., 5]
    wa = a / a.sum(-1, keepdim=True).clamp_min(1)
    wb = b / b.sum(-1, keepdim=True).clamp_min(1)
    bandwidth = x.new_tensor((.2, .7, 2.0))[None, :, None, None]

    def kernel(s, t, u, v):
        d = torch.cdist(s, t, compute_mode="donot_use_mm_for_euclid_dist")
        k = torch.exp(-.5 * (d / bandwidth).square())
        return (k * u.unsqueeze(-1) * v.unsqueeze(-2)).sum((-2, -1))

    value = (kernel(x, x, wa, wa) + kernel(y, y, wb, wb) - 2*kernel(x, y, wa, wb)).clamp_min(0)
    valid = a.any(-1) & b.any(-1)
    count = valid.sum(-1)
    return torch.where(count > 0, (value*valid).sum(-1) / count.clamp_min(1), torch.nan)


@torch.no_grad()
def unified_prior(model, reference, host, enrollment, seed):
    """Estimate the range-conditioned frequency of a uniformly drawn top-four identity."""
    counts = torch.full_like(model.reference_prior, .5, dtype=torch.float64)
    for frame, record in enrollment:
        raw = p.read_normal_record(record)
        full = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        rng = np.random.default_rng([seed, frame, 31])
        center = full.xyz[rng.choice(p.normal_queries(frame, raw))]
        center = center @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
        obs, _, inside = unified_crop(raw, full, center)
        rows = np.flatnonzero(inside)
        inputs = native_measurements(obs, np.arange(len(obs.ids)))
        sample, enc = reference.encode_measurements(obs, inputs)
        _, ids = reference.joint_memory(reference.joint_features(enc["appearance"], enc["geometry"]))
        ids = ids[rows]
        bins = model.reference_range_bin(sample["xyzi"][rows, :3].norm(dim=1))
        indices = (bins[:, None] * counts.shape[1] + ids).flatten().cpu()
        counts += torch.bincount(indices, minlength=counts.numel()).reshape_as(counts).to(counts) / 4
    model.reference_prior.copy_(counts / counts.sum(1, keepdim=True))


@torch.no_grad()
def raw_observations(raw):
    """Aligned returns for geometry-only frame roles, without running the frozen semantic host."""
    empty = torch.empty((len(raw["slots"]), 0))
    return p.PointObservations(raw["xyzi"][:, :3], raw["slots"], empty, empty, (), raw["xyzi"][:, 3])


def unified_crop(raw, full, world_center):
    """Use the same physical location across frames. Retain scan-order IDs and full-host features."""
    rotation, translation = raw["pose"][:3, :3], raw["pose"][:3, 3]
    center = (world_center - translation) @ rotation
    radius2 = np.square(full.xyz - center).sum(1)
    # Keep surrounding observations available to inference, supervise the inner half only.
    nearest = np.argsort(radius2, kind="stable")[:2048]
    rows = np.sort(nearest)
    interior = np.isin(rows, nearest[:len(rows)//2]) & raw["normal"][rows]
    obs = p.PointObservations(full.xyz[rows], full.ids[rows], full.features[rows], full.logits[rows],
                              full.vocabulary, None if full.intensity is None else full.intensity[rows])
    allowed = raw["allowed"][rows]
    labels = np.where(allowed.any(1), allowed.argmax(1), -1)
    return obs, labels, interior


@torch.no_grad()
def unified_correspondences(frames, crops, records):
    """Reuse the three-frame reciprocal plane check before supervising shared surface scores."""
    parts = []
    for frame, (obs, _, inside), (raw, _) in zip(frames, crops, records):
        patches = physical_patches(obs, np.arange(len(obs.ids)))
        plane, valid = surface_planes(patches[:, 0].cpu().numpy())
        rotation, translation = raw["pose"][:3, :3], raw["pose"][:3, 3]
        parts.append(dict(world=obs.xyz @ rotation.T + translation, normal_world=plane @ rotation.T,
                          surface_valid=valid & inside, frame=np.full(len(obs.ids), frame)))
    data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    matches = surface_repeats(data, np.concatenate([crop[1] for crop in crops]))
    first, second = len(crops[0][0].ids), len(crops[1][0].ids)
    matches = matches[(matches[:, 0] < first) & (matches[:, 1] >= first) & (matches[:, 1] < first+second)]
    left, right = matches.T
    right = right - first
    eligible = crops[0][2][left] & crops[1][2][right]
    return left[eligible], right[eligible]


def unified_metric_drift(current, fixed, rows, widths):
    """RMS change of each deployed distance in units of its inherited normal interquartile width."""
    names = ("appearance_radius", "geometry_distance", "joint_distance")
    differences = torch.stack([(current[k][rows] - fixed[k][rows]) / w for k, w in zip(names, widths)])
    return differences.square().mean(1).sqrt()


def save_unified(model, path, seed, steps, **details):
    temp = path.with_suffix(".tmp")
    try:
        torch.save(dict(kind="function-preserving-atg", native_width=model.native_width, classes=model.classes,
                        width=model.width, model=model.state_dict(), seed=seed, steps=steps,
                        source_sha256=None if details.get("normal_initialization") else APPEARANCE_SOURCE_SHA, region_pooling="connected", **details), temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def fit_relation(destination, checkpoint, cohort, steps, seed, sampling=None, seconds=1800,
                 mode=None, draw_seed=None):
    """Export the migrated parent, or fit its template relation on independent normal annotations."""
    if destination.exists() or steps < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Use a fresh relation output, nonnegative steps and a positive time budget")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("kind") != "function-preserving-atg" or saved.get("seed") != seed:
        raise ValueError("Expected a unified checkpoint with the declared seed")
    p.seed_all(seed)
    model = FunctionPreservingATG(saved["native_width"], saved["classes"], saved["width"]).eval()
    restore_unified(model, saved["model"])
    verifier = model.shortlist.verifier
    controlled = (mode is not None or draw_seed is not None or verifier.response_mode != "full" or
                  saved.get("fit_threads", 1 if "draw_seed" in saved else None) == 1)
    mode = mode or verifier.response_mode
    converting = mode == INTRINSIC and verifier.response_mode != INTRINSIC
    if converting:
        if verifier.response_mode == "full" and saved.get("objective") not in ("relation-initial", "anchored-compatibility"):
            raise ValueError("The centered utility requires a physical initialization or fitted fixed-route contrast")
        verifier.use_centered_utility()
        if "optimizer_state" in saved:
            # Retain the moments of each surviving coordinate and the original
            # sampler state, so the migrated trained checkpoint supports resume.
            old = saved["optimizer_state"]
            moments = {}
            selectors = (lambda x: x[0].flatten()[1:], lambda x: x[0], lambda x: x[:, :-1])
            for new_id, (old_id, select) in enumerate(zip((0, 1, 3), selectors)):
                moments[new_id] = {k: select(v).clone() if v.ndim else v
                                   for k, v in old["state"][old_id].items()}
            saved["optimizer_state"] = dict(state=moments, param_groups=[dict(old["param_groups"][0], params=[0, 1, 2])])
    elif mode != verifier.response_mode:
        if saved.get("objective") not in ("anchored-compatibility", "relation-initial"):
            raise ValueError("Constrained relations must start at the untrained physical anchor")
        if verifier.relation.modulation.any() or verifier.relation.confidence.any():
            raise ValueError("The constraint requires zero initial semantic modulation")
        verifier.constrain_response(mode)
    draw_seed = saved.get("draw_seed", seed) if draw_seed is None else draw_seed
    if saved.get("objective") == "normal-relation" and draw_seed != saved.get("draw_seed", seed):
        raise ValueError("A continuation must retain its optimizer sampling stream")
    destination.mkdir(parents=True)
    if steps == 0:
        objective = saved.get("objective")
        if objective in ("normal-relation", "relation-initial"):
            details = {
                k: v
                for k, v in saved.items()
                if k
                not in (
                    "kind",
                    "steps",
                    "model",
                    "seed",
                    "classes",
                    "width",
                    "native_width",
                    "source_sha256",
                    "region_pooling",
                )
            }
        else:
            details = dict(objective="relation-initial", starting_checkpoint=p.digest(checkpoint))
        if controlled:
            details["draw_seed"] = draw_seed
            details["fit_threads"] = 1
        if converting:
            details["projection_source"] = p.digest(checkpoint)
        save_unified(model, destination / "initial.pt", seed, int(saved["steps"]), **details)
        return
    sampling = sampling or saved.get("sampling", "mixed")
    threads = torch.get_num_threads()
    try:
        if controlled:
            torch.set_num_threads(1)
        train_normal_relations(model, saved, destination, checkpoint, cohort, steps, seed, sampling, seconds, draw_seed)
    finally:
        if controlled:
            torch.set_num_threads(threads)


def supervision_masks(source, peer, verified, enrolled):
    """Eligibility of independently measured source class, joint peer, and fallback physical evidence."""
    source_supported = (source >= 0) & enrolled[source.clamp_min(0)]
    peer_supported = (peer >= 0) & enrolled[peer.clamp_min(0)]
    return source_supported, verified & peer_supported, verified & ~(source_supported & peer_supported)


def relation_loss(absolute, category, joint, physical, masks):
    source, peer, physical_only = masks
    semantic = ((absolute + category) * source).sum() / source.sum().clamp_min(1)
    peer_loss = joint * peer + physical * physical_only
    return semantic + peer_loss.sum() / (peer | physical_only).sum().clamp_min(1)


def explanation_order(surprise, expected):
    """Count correct comparisons among the six pairs with unequal enrollment targets."""
    left, right = torch.triu_indices(4, 4, offset=1, device=surprise.device)
    target = (expected[:, left] - expected[:, right]).sign()
    prediction = (surprise[:, right] - surprise[:, left]).sign()
    eligible = target != 0
    return (((1 + prediction * target) * .5) * eligible).sum(1), eligible.sum(1)


def train_normal_relations(model, saved, destination, checkpoint, cohort, steps, seed, sampling, seconds, draw_seed):
    """Fit the pair projection and its measure. Frozen inputs come from the full deployment scans."""
    import tail

    started = time.perf_counter()
    manifest = json.loads(cohort.with_suffix(".json").read_text())
    parent_digest = p.digest(checkpoint)
    continuing = saved.get("objective") == "normal-relation"
    source_digest = (
        saved.get("cohort_source", saved.get("starting_checkpoint", parent_digest))
        if (continuing or saved.get("objective") == "relation-initial")
        else parent_digest
    )
    cohort_digest = p.digest(cohort)
    if continuing and cohort_digest != saved.get("cohort_sha256"):
        raise ValueError("Continuing a relation fit requires the original sampled observations and targets")
    if manifest["checkpoint"] != source_digest:
        raise ValueError("Cached query/keys must come from the declared parent of this relation fit")
    with np.load(cohort) as archive:
        data = {k: archive[k] for k in archive.files}
    split = data["split"]
    if set(np.unique(split)) != {0, 1, 2} or any(
        set(data["frame"][split == i]) & set(data["frame"][split == j]) for i, j in [(0, 1), (0, 2), (1, 2)]
    ):
        raise ValueError("Enrollment, fitting and validation need disjoint normal source frames")
    verifier = model.shortlist.verifier
    relation = verifier.relation
    counts = data.pop("enroll_class_counts")
    population = data.pop("enroll_global_class_counts")
    if not np.array_equal(counts.sum(0), 4 * population):
        raise ValueError("Enrollment votes must use all four actual reference identities")
    relation.classes.copy_(enrolled_class_profiles(counts, population))
    available = torch.from_numpy(population > 0)
    arrays = {k: torch.from_numpy(v) for k, v in data.items()}
    ids = arrays["ids"]
    labels = arrays["label"].long()
    # Calibrate location, scale and mean agreement from separate enrollment scans.
    # Weight its representative per-frame draws by the known number of eligible returns.
    enrollment = np.flatnonzero((split == 0) & data["ordinary"] & (data["label"] >= 0))
    values = arrays["surprise"][enrollment].double()
    y = relation.classes[ids[enrollment], labels[enrollment, None]].double()
    weight = arrays["ordinary_weight"][enrollment].double()
    weight = (weight / weight.sum())[:, None] / ids.shape[1]
    center = (weight * values).sum()
    scale = (weight * (values - center).square()).sum().sqrt()
    level = (weight * y).sum()
    if scale <= 0 or not 0 < level < 1:
        raise ValueError("Insufficient variation among normal enrollment responses")
    relation.location.copy_(center + scale * level.logit())
    relation.scale.copy_(scale)

    def forward(rows, *, details=False):
        x, query, keys, candidates, measured, neighborhood, appearance = (
            arrays[k][rows] for k in ("x", "query", "keys", "ids", "measured", "neighborhood", "host_prob")
        )
        diagnostics = [] if details else None
        surprise, attention, average = verifier.pair_state(
            x, candidates, query, keys, measured=measured, neighborhood=neighborhood, host_prob=appearance,
            record=diagnostics)
        logits = relation.logits(surprise)
        profiles = relation.classes[candidates]
        # Rows without a mapping enter the coverage report only. Use a valid
        # gather index there, then exclude them from every label-scored mean.
        source_label = labels[rows].clamp_min(0)
        expected = profiles.gather(2, source_label[:, None, None].expand(-1, 4, 1)).squeeze(2)
        predicted = (attention[:, :, None] * profiles).sum(1)
        peer_label = arrays["peer_label"][rows].long()
        masks = supervision_masks(labels[rows], peer_label, arrays["peer_valid"][rows], available)
        source_available, peer_observed, physical_only = masks
        absolute_loss = F.binary_cross_entropy_with_logits(logits, expected, reduction="none").mean(1)
        class_loss = -predicted.gather(1, source_label[:, None]).squeeze(1).log()
        # On verified revisits, a random enrolled class draw must agree with the
        # independently labeled partner and its measured surface must match as well.
        peer_classes = peer_label.clamp_min(0)
        peer_agreement = profiles.gather(2, peer_classes[:, None, None].expand(-1, 4, 1)).squeeze(2)
        observed = verifier.compatibility.agreement(arrays["peer_measured"][rows], candidates)
        joint_target = peer_agreement * observed
        # log(sigmoid(logits)*p_physical) in double precision avoids clipping
        # the range of the deployed semantic agreement or its gradients.
        log_joint = (
            F.logsigmoid(logits.double()) + arrays["physical_prior"][rows].double().clamp_min(1.0e-30).log()
        )
        log_complement = (-torch.expm1(log_joint)).clamp_min(1.0e-30).log()
        joint_loss = -(joint_target * log_joint + (1 - joint_target) * log_complement).mean(1)
        # A verified surface still supplies a physical observation if its class
        # lacks enrollment. Its repeat agreement supervises both a measured
        # per-template prediction and the likelihood of the observed patch
        # under the selected templates (all use the same physical scale).
        prior = arrays["physical_prior"][rows].double()
        shift = (surprise - arrays["surprise"][rows]).double() / relation.scale
        physical_loss = F.binary_cross_entropy_with_logits(
            torch.logit(prior, eps=1e-12) - shift, observed.double(), reduction="none").mean(1)
        physical_nll = -(attention.double() * observed.double()).sum(1).clamp_min(1e-30).log()
        if not details:
            return relation_loss(absolute_loss, class_loss, joint_loss, physical_loss + physical_nll, masks)
        combined = torch.cat((query, (attention * surprise).sum(1, keepdim=True), average), 1)
        raw = verifier.readout(combined).flatten()
        terms = []
        model.shortlist.integrate(raw, raw.new_zeros(len(raw), 4), model.extension_readout, term_blocks=terms)
        centered_prediction = logits.sigmoid() - logits.sigmoid().mean(1, keepdim=True)
        centered_target = expected - expected.mean(1, keepdim=True)
        correct_pairs, total_pairs = explanation_order(surprise, expected)
        return dict(
            absolute=absolute_loss,
            category=class_loss,
            joint=joint_loss,
            peer=peer_observed,
            supported=source_available,
            physical_only=physical_only,
            physical_error=physical_loss,
            correct_pairs=correct_pairs,
            total_pairs=total_pairs,
            within=(centered_prediction - centered_target).square().mean(1),
            correct=predicted.argmax(1) == labels[rows],
            term=terms[0][:, 2],
            surprise=surprise,
            attention=attention,
            set_weights=F.normalize(diagnostics[0]["relation_mass"], p=1, dim=1),
        )

    fit = (split == 1) & (data["label"] >= 0)
    ordinary = np.flatnonzero(fit & data["ordinary"])
    hard_flags = ("active", "boundary", "high", "discordant")
    cases = [np.flatnonzero(fit & data[k]) for k in hard_flags]
    if not len(ordinary) or any(not len(v) for v in cases):
        raise ValueError("Requested normal training strata are empty")
    # A stratified without-replacement panel supplies exact inclusion probabilities.
    # The ordinary outcome uses only the random sample, weighted by its sampling design.
    held = np.flatnonzero(split == 2)
    inclusion = tail.inclusion_probability(data, manifest["frames"])

    @torch.no_grad()
    def validate():
        parts = [forward(row, details=True) for row in np.array_split(held, math.ceil(len(held) / 1024))]
        predictions = {k: torch.cat([part[k] for part in parts]).numpy() for k in parts[0]}
        summaries = {}
        for k in ("ordinary", *hard_flags, "sparse", "rough", "ambiguous", "rare", "wrong"):
            keep = data[k][held]
            mapped = keep & (data["label"][held] >= 0)
            supported = keep & predictions["supported"]
            paired = keep & predictions["peer"]
            physical_only = keep & predictions["physical_only"]
            mass = data["ordinary_weight"][held] if k == "ordinary" else 1 / inclusion[held]

            def mean(v, mask):
                return float(np.average(v[mask], weights=mass[mask])) if mask.any() else None

            summaries[k] = dict(
                centers=int(keep.sum()),
                mapped=int(mapped.sum()),
                witnessed=int(paired.sum()),
                supported=int(supported.sum()),
                informative_pairs=int(predictions["total_pairs"][supported].sum()),
                pair_accuracy=(float(np.sum(mass[supported] * predictions["correct_pairs"][supported]) /
                                     np.sum(mass[supported] * predictions["total_pairs"][supported]))
                               if predictions["total_pairs"][supported].any() else None),
                physical_only=int(physical_only.sum()),
                physical_bce=mean(predictions["physical_error"], physical_only),
                bce=mean(predictions["absolute"], supported),
                class_nll=mean(predictions["category"], supported),
                class_accuracy=mean(predictions["correct"], supported),
                joint_bce=mean(predictions["joint"], paired),
                within_set_mse=mean(predictions["within"], supported),
                active=mean(predictions["term"] > 0, keep),
                mean_term=mean(predictions["term"], keep),
            )
        errors = {
            k: float(np.max(np.abs(predictions[k] - data[k][held]))) for k in ("surprise", "attention", "term")
        }
        return summaries, errors, {k: predictions[k] for k in ("surprise", "attention", "set_weights")}

    model.requires_grad_(False)
    parameters = {k: v for k, v in verifier.named_parameters() if k.startswith(("relation.", "output."))}
    for v in parameters.values():
        v.requires_grad_(True)
    initial = {k: v.detach().clone() for k, v in parameters.items()}
    before, errors, initial_outputs = validate()
    # CPU vs full-scan GPU can differ at single-precision rounding scale.
    if not continuing and (
        errors["surprise"] > 0.001 or errors["attention"] > 0.0001 or errors["term"] > 0.0001
    ):
        raise ValueError(f"Cached full-scan verifier could not be replayed: {errors}")
    optimizer = torch.optim.Adam(parameters.values(), lr=0.001)
    ordinary_rng, comparison_rng = [np.random.default_rng([draw_seed, 8021, i]) for i in (0, 1)]
    if continuing:
        optimizer.load_state_dict(saved["optimizer_state"])
        ordinary_rng.bit_generator.state = saved["ordinary_rng"]
        comparison_rng.bit_generator.state = saved["comparison_rng"]
    selected = []
    grad = {}
    gradient_active = {k: torch.zeros_like(v, dtype=torch.bool) for k, v in parameters.items()}
    history = []
    optimizer_start = time.perf_counter()
    for step in range(steps):
        common = ordinary_rng.choice(ordinary, 128)
        others = (
            comparison_rng.choice(ordinary, 128)
            if sampling == "ordinary"
            else np.concatenate([comparison_rng.choice(pool, 32) for pool in cases])
        )
        rows = np.concatenate((common, others))
        selected.append(rows)
        optimizer.zero_grad(set_to_none=True)
        loss = forward(rows)
        loss.backward()
        nn.utils.clip_grad_norm_(parameters.values(), 5.0, error_if_nonfinite=True)
        for k, v in parameters.items():
            if v.grad is not None:
                grad[k] = max(grad.get(k, 0.0), float(v.grad.norm()))
                gradient_active[k] |= v.grad != 0
        optimizer.step()
        history.append(float(loss.detach()))
        if time.perf_counter() - optimizer_start >= seconds:
            break
    optimization = time.perf_counter() - optimizer_start
    after, movement, final_outputs = validate()
    difference = {k: out.astype(np.float64) - initial_outputs[k] for k, out in final_outputs.items()}
    delta = difference["surprise"]
    common_delta = delta.mean(1, keepdims=True)
    changes = dict(common=common_delta, contrast=delta-common_delta, context_route=difference["attention"],
                   set_route=difference["set_weights"])
    invariant = {k: dict(max_abs=float(np.abs(value).max()), rms=float(np.sqrt(np.mean(value**2))))
                 for k, value in changes.items()}
    rows = np.concatenate(selected)
    updates = {k: float((v.detach() - initial[k]).norm()) for k, v in parameters.items()}
    physical_delta = verifier.output.measured.detach() - initial["output.measured"]
    physical_rows = physical_delta[None] if physical_delta.ndim == 1 else physical_delta.flatten(1)
    physical_change = physical_rows.norm(dim=1)
    # The trained output projection and measure have separate roles. Disable each
    # parameter group in turn while evaluating the same held-out scan observations.
    diagnostic = {}
    for group in ("relation.", "output."):
        original = {k: v.detach().clone() for k, v in parameters.items() if k.startswith(group)}
        with torch.no_grad():
            for k in original:
                parameters[k].copy_(initial[k])
            diagnostic["reset_" + group[:-1]], _, _ = validate()
            for k, v in original.items():
                parameters[k].copy_(v)
    save_unified(
        model,
        destination / "model.pt",
        seed,
        int(saved["steps"]) + len(history),
        objective="normal-relation",
        sampling=sampling,
        draw_seed=draw_seed,
        fit_threads=torch.get_num_threads(),
        starting_checkpoint=parent_digest,
        cohort_source=source_digest,
        cohort_sha256=cohort_digest,
        optimizer_state=optimizer.state_dict(),
        ordinary_rng=ordinary_rng.bit_generator.state,
        comparison_rng=comparison_rng.bit_generator.state,
    )
    p.write_json(
        destination / "fit.json",
        dict(
            steps=len(history),
            requested_steps=steps,
            time_limit=seconds,
            sampling=sampling,
            seed=seed,
            mode=verifier.response_mode,
            draw_seed=draw_seed,
            fit_threads=torch.get_num_threads(),
            draw_sha256=hashlib.sha256(rows.astype("<i8", copy=False).tobytes()).hexdigest(),
            source_without_enrollment=int((population[data["label"][rows]] == 0).sum()),
            physical_only_draws=int((data["peer_valid"][rows] & (
                (population[data["label"][rows]] == 0) | (data["peer_label"][rows] < 0) |
                (population[data["peer_label"][rows].clip(0)] == 0))).sum()),
            batch=256,
            enrollment_class_mean=float(level),
            response_loc=float(relation.location),
            response_scale=float(relation.scale),
            ordinary_fit=int(len(ordinary)),
            strata=dict(zip(hard_flags, map(len, cases))),
            draws=len(rows),
            unique_centers=int(len(np.unique(rows))),
            witnessed_draws=int((data["peer_valid"][rows] & (data["peer_label"][rows] >= 0)).sum()),
            draw_strata={
                k: int(data[k][rows].sum()) for k in (*hard_flags, "ordinary", "wrong", "rare", "ambiguous")
            },
            trained_parameters=sum(v.numel() for v in parameters.values()),
            update_l2=updates,
            max_clipped_gradient=grad,
            nonzero_gradient_coordinates={k: int(mask.sum()) for k, mask in gradient_active.items()},
            physical_row_update_l2=physical_change.tolist(),
            before=before,
            after=after,
            controls=diagnostic,
            initial_replay_errors=None if continuing else errors,
            start_vs_anchor=errors,
            max_change=movement,
            held_response_changes=invariant,
            training_loss=history,
            optimizer_seconds=optimization,
            elapsed_seconds=time.perf_counter() - started,
            parent=parent_digest,
            cohort_source=source_digest,
            optimizer="Adam",
            learning_rate=0.001,
            gradient_clip=5.0,
        ),
    )


@torch.no_grad()
def normal_appearance_samples(host, frames, *, stride=1):
    """Sample real inliers with the frozen public feature and the deployed raw detail input."""
    examples = []
    for frame, record in frames:
        raw = p.read_normal_record(record)
        rows = p.normal_queries(frame, raw)[::stride]
        obs = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        points = torch.as_tensor(raw["xyzi"][rows], device=obs.features.device)
        detail = native_detail(points, raw["xyzi"][rows, :3])
        x = torch.cat((obs.features[rows], detail), dim=1)
        allowed = raw["allowed"][rows]
        labels = np.where(allowed.any(1), allowed.argmax(1), -1)
        examples.append((x, torch.as_tensor(labels, device=x.device)))
    return tuple(torch.stack(column) for column in zip(*examples))


def sampled_appearance(model, x):
    features = x[:, :model.native_width]
    detail = model.detail(x[:, model.native_width:])
    base = model.embedding(torch.cat((features,detail),dim=1))
    return F.normalize(base + model.appearance_adapter(base),dim=1)


def appearance_draw(data, seed, step):
    x, labels = data
    rng = np.random.default_rng([seed,step,4801])
    frames = rng.choice(len(x),4,replace=False)
    rows = np.stack([np.sort(rng.choice(x.shape[1],64,replace=False)) for _ in frames])
    return x[frames[:,None],rows].flatten(0,1), labels[frames[:,None],rows].flatten()


@torch.enable_grad()
def fit_appearance_kernel(model, data, seed, mode="kernel"):
    """Fit the deployed marginal coordinate on measured similarities between real normal returns."""
    if mode not in ("local","class","kernel"):
        raise ValueError("Unknown appearance comparison")
    parts = (model.detail, model.embedding, model.appearance_adapter)
    params = [v for part in parts for v in part.parameters()]
    initial = [v.detach().clone() for v in params]
    opt = torch.optim.Adam(params,lr=.001)
    groups = torch.arange(4,device=data[0].device).repeat_interleave(64)
    history = []
    started = time.perf_counter()
    for step in range(512):
        x, labels = appearance_draw(data,seed,step)
        coord = sampled_appearance(model,x)
        if mode == "local":
            peers = torch.arange(len(x),device=x.device).reshape(4,64).roll(1,1).flatten()
            valid = (labels>=0) & (labels[peers]>=0)
            similarity = (coord * coord[peers]).sum(1)
            target = (labels==labels[peers]).to(coord)
        else:
            valid = (groups[:,None]!=groups) & (labels[:,None]>=0) & (labels>=0)
            similarity = coord @ coord.T
            target = (labels[:,None]==labels).to(coord)
            if mode == "kernel":
                native = F.normalize(x[:,:model.native_width],dim=1)
                target = target * (native @ native.T)
        if not valid.any():
            raise ValueError("No mapped normal pair in appearance draw")
        loss = F.mse_loss(similarity[valid],target[valid])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        history.append([float(loss.detach()),int(valid.sum()),float(norm)])
    return dict(history=history,seconds=time.perf_counter()-started,source_centers=512*256,
                update_norms=[float((v.detach()-start).norm()) for v,start in zip(params,initial)])


def enrollment_assignment(x,centers):
    # Squared Euclidean assignment in the independent deployment's joint coordinates.
    norm=np.square(centers).sum(1)
    return np.concatenate([(norm-2*b@centers.T).argmin(1) for b in np.array_split(x,16)])


def enrollment_medoids(x,initial):
    chosen=initial.copy()
    costs=[]
    for step in range(9):
        index=enrollment_assignment(x,x[chosen])
        costs.append(float(np.square(x-x[chosen[index]]).sum(1).mean()))
        if step==8:
            break
        for group in np.unique(index):
            rows=np.flatnonzero(index==group)
            # Within a cell the observed point nearest its mean minimizes total squared distance.
            center=x[rows].mean(0)
            chosen[group]=rows[np.square(x[rows]-center).sum(1).argmin()]
    assert (np.diff(costs)<=1.e-9).all()
    return chosen,costs


def enrollment_profiles(x,physical,allowed,chosen,pooled):
    means=physical[chosen].copy()
    hist=allowed[chosen].copy()
    if pooled:
        index=enrollment_assignment(x,x[chosen])
        for i in np.unique(index):
            rows=index==i
            means[i]=physical[rows].mean(0)
            hist[i]=allowed[rows].sum(0)
    return means,(hist+1/hist.shape[1])/(hist.sum(1,keepdims=True)+1)


@torch.no_grad()
def initialize_normal_field(seed, *, appearance_report=None, pooled_medoids=False, compact_native=False):
    """Enroll real, aligned marginal and joint references and estimate scales on disjoint frames."""
    p.seed_all(seed)
    host = p.FrozenHost()
    enrollment, scale_frames, optimizer_frames = normal_fit_groups(p.normal_populations()[0])
    observations = []
    host_enrollment = []
    model = None
    for role, frames in enumerate((enrollment,scale_frames)):
        for index in np.linspace(0,len(frames)-1,8,dtype=int):
            f,record = frames[index]
            raw = p.read_normal_record(record)
            obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
            if model is None:
                model = FunctionPreservingATG(obs.features.shape[1],obs.logits.shape[1]).cuda().eval()
                model.view_affine.copy_(model.view_affine.new_tensor([1.,0.]))
                model.range_centers.copy_(model.range_centers.new_tensor([0.,15.,30.,50.]))
                model.range_scales.fill_(1.)
                model.neighbor_weight.zero_()
                model.neighbor_bias.zero_()
                if appearance_report is not None:
                    frames_for_kernel = [(i,r) for i,r in optimizer_frames if i < 210 and i % 10 in (3,6)]
                    before = time.perf_counter()
                    samples = normal_appearance_samples(host, frames_for_kernel)
                    appearance_report["preparation_seconds"] = time.perf_counter()-before
                    appearance_report.update(fit_appearance_kernel(model,samples,seed))
                    appearance_report["frames"] = [i for i,_ in frames_for_kernel]
                    del samples
            # Select full-scan raw neighborhoods before encoding the enrollment returns.
            rows = p.normal_queries(f,raw)
            if role or not pooled_medoids:
                rows = rows[::64]
            x,patch,points = native_measurements(obs,rows)
            a,b,g,_,var = native_components(model,x,patch)
            joint = model.joint_features(a,g)
            if role == 0 and pooled_medoids:
                # Preserve the original 64-row forward on the anchors of each enrollment frame.
                original_a,_,original_g,_,_ = native_components(model,x[::64],patch[::64])
                a[::64],g[::64] = original_a,original_g
                joint[::64] = model.joint_features(original_a,original_g)
            measured = torch.as_tensor(measured_support(obs.xyz)[rows],device=a.device)
            label = raw["allowed"][rows]
            if role == 0:
                observations.append((a,g,joint,measured,torch.as_tensor(label,device=a.device)))
                if compact_native:
                    host_enrollment.append(obs.features[rows])
            else:
                enc = dict(appearance=a,alternate_appearance=b,geometry=g,view_variance=var,semantic=-obs.logits[rows])
                radius,geom,distance,_ = model.retrieve(enc)
                diagnostics.append(torch.stack((p.semantic_ambiguity(-obs.logits[rows]),radius,geom,distance),1))
        if role == 0:
            a,g,j,physical,labels = [torch.cat(column) for column in zip(*observations)]
            if compact_native:
                features = torch.cat(host_enrollment)
                basis = angular_basis(features.cpu().numpy())
                install_native_projection(model,torch.from_numpy(basis.T))
                a = F.normalize(model.embedding(features),dim=1)
                j = model.joint_features(a,g)
                host_enrollment.clear()
            v = model.shortlist.verifier
            original = slice(None,None,64) if pooled_medoids else slice(None)
            profile_scale = physical[original].std(0).clamp_min(.001)
            bias = torch.cat((F.normalize(a[original]),F.normalize(g[original])),1).mean(0)
            if pooled_medoids:
                coordinates = j.double().cpu().numpy()
                chosen,_ = enrollment_medoids(coordinates,np.arange(0,len(j),64))
                means,prior = enrollment_profiles(coordinates,physical.double().cpu().numpy(),
                                                 labels.double().cpu().numpy(),chosen,True)
                a,g,j,labels = (tensor[chosen] for tensor in (a,g,j,labels))
                physical = torch.as_tensor(means,device=a.device)
                classes = torch.as_tensor(prior,device=a.device)
            else:
                classes = (labels.float()+1/model.classes)/(labels.sum(1,keepdim=True)+1)
            for bank,values in ((model.appearance_memory,F.normalize(a)),(model.geometry_memory,F.normalize(g))):
                bank.bank.copy_(values)
                bank.classes.copy_(torch.where(labels.any(1),labels.long().argmax(1),-1))
            model.joint_memory.bank.copy_(j)
            v.tokens.copy_(j)
            v.compatibility.profiles.copy_(physical)
            v.compatibility.scale.copy_(profile_scale)
            v.relation.classes.copy_(classes)
            model.neighbor_bias.copy_(bias)
            diagnostics = []
    values = torch.cat(diagnostics).double()
    quantiles = torch.quantile(values,values.new_tensor([.25,.5,.75,.95]),dim=0).T
    quantiles[:,2] = torch.maximum(quantiles[:,2],quantiles[:,0]+1.e-5)
    model.score_quantiles.copy_(quantiles)
    model.neighbor_quantiles.copy_(model.neighbor_quantiles.new_tensor([0.,1.,2.,2.]))
    model.shortlist.verifier.use_centered_utility()
    return model


def ray_training_observations(fit):
    """Draw the same ordinary 1,024 mapped or unmapped inlier points per optimizer scan."""
    samples = []
    frames = []
    for frame,record in normal_fit_groups(fit)[2]:
        if frame >= 210 or frame%10 not in (3,6):
            continue
        raw = p.read_normal_record(record)
        eligible = np.flatnonzero(raw["normal"])
        rng = np.random.default_rng([206,frame,4191])
        rows = np.sort(rng.choice(eligible,min(len(eligible),1024),replace=False))
        samples.append(angular_observations(raw["xyzi"][:,:3],rows))
        frames.append(frame)
    return tuple(torch.from_numpy(np.concatenate(v)) for v in zip(*samples)),frames


def fit_ray_density(data, seed, steps, *, mixture=True, seconds=float("inf"), head=None, resume=None, report=None):
    """Fit a conditional range law on CPU with identical draws for the distribution controls."""
    if steps<1 or seconds<=0:
        raise ValueError("Range-density fitting requires positive updates and time")
    started = time.perf_counter()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(seed)
        x = data[0]
        if head is None:
            head = RayDensity(x.mean((0,1)),x.std((0,1)).clamp_min(1.e-6))
        optimizer = torch.optim.Adam(head.parameters(),lr=.001)
        if report is not None:
            initial = {name:v.detach().clone() for name,v in head.named_parameters()}
            gradients = {name:0. for name in initial}
        rng = np.random.default_rng(seed)
        if resume is not None:
            optimizer.load_state_dict(resume["optimizer"])
            rng.bit_generator.state = resume["draws"]
        losses = []
        for step in range(steps):
            if step and time.perf_counter()-started>=seconds:
                break
            rows = rng.integers(len(x),size=256)
            nll,_ = head(*(v[rows] for v in data),mixture)
            loss = nll.mean()
            optimizer.zero_grad()
            loss.backward()
            if report is not None:
                for name,v in head.named_parameters():
                    if v.grad is not None:
                        gradients[name] = max(gradients[name],float(v.grad.norm()))
            optimizer.step()
            losses.append(float(loss.detach()))
        if report is not None:
            report["max_gradient"] = gradients
            report["parameter_updates"] = {name:float((v.detach()-initial[name]).norm())
                                           for name,v in head.named_parameters()}
    finally:
        torch.set_num_threads(threads)
    return head,losses,dict(optimizer=optimizer.state_dict(),draws=rng.bit_generator.state)


def fit_semantic_law(destination, checkpoint, steps, seed, seconds, *, point=False):
    """Replace the host ambiguity coordinate within the existing appearance rank pooling."""
    if destination.exists() or steps<1 or seconds<=0:
        raise ValueError("A new semantic-law fit needs a fresh destination and positive allocation")
    model = load_model(checkpoint)
    if hasattr(model,"semantic_law"):
        raise ValueError("Start a new conditional fit from the accepted appearance field")
    fit,_,_ = p.normal_populations()
    _,scale_frames,training = normal_fit_groups(fit)
    started = time.perf_counter()
    host = p.FrozenHost()
    def observed(frame,record,training):
        raw = p.read_normal_record(record)
        obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
        rows = np.flatnonzero(raw["normal"])
        if training:
            rng = np.random.default_rng([206,frame,4191])
            rows = np.sort(rng.choice(rows,min(1024,len(rows)),replace=False))
        xyz = torch.as_tensor(obs.xyz,device=obs.logits.device)
        context = neighbor_design({"xyzi":xyz},{"semantic_full":-obs.logits},rows)
        x = np.column_stack((xyz[rows].norm(dim=1).cpu().numpy(),measured_support(obs.xyz)[rows],context))
        return torch.from_numpy(x).float(),obs.logits[rows].softmax(1).cpu(),p.semantic_ambiguity(-obs.logits[rows]).cpu()

    # Match the fixed ordinary panel frame selection, using original scans and host outputs.
    with np.load(p.ROOT/"assets/runs/normal-tail/cohort.npz") as cohort:
        frames = np.unique(cohort["frame"][cohort["split"]==1]).tolist()
    records = dict(training)
    with torch.no_grad():
        batches = [observed(f,records[f],True) for f in frames]
    x,y = [torch.cat([v[k] for v in batches]) for k in (0,1)]
    torch.manual_seed(seed)
    law = SemanticLaw(model.classes,[0.,1.],[0.,1.])
    law.location.copy_(x.mean(0))
    law.scale.copy_(x.std(0).clamp_min(1e-6))
    opt = torch.optim.Adam(law.mean_head.parameters(),lr=.003)
    gen = torch.Generator().manual_seed(seed)
    for step in range(steps):
        if time.perf_counter()-started>=seconds:
            raise TimeoutError("Conditional mean fit did not complete its allocated draws")
        ix = torch.randint(len(x),(256,),generator=gen)
        logp = law.mean_head((x[ix]-law.location)/law.scale).log_softmax(1)
        loss = -(y[ix]*logp).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        _,b,c = energy_terms(law.mean_head((x-law.location)/law.scale).softmax(1),y)
        if not point:
            law.dispersion.copy_((-b.mean()/(2*c.mean())).clamp(0,1))
        scores,old = [],[]
        chosen = [scale_frames[i] for i in np.linspace(0,len(scale_frames)-1,8,dtype=int)]
        for f,record in chosen:
            features,observations,ambiguity = observed(f,record,False)
            scores.append(law.raw(features,observations).numpy())
            old.append(ambiguity.numpy())
        knots,values = support_quantiles(np.concatenate(scores),np.concatenate(old))
        if len(knots)<2 or not np.isfinite(values).all():
            raise ValueError("Degenerate normal semantic calibration")
        law.knots,law.values = torch.from_numpy(knots),torch.from_numpy(values)
    model.semantic_law = law
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    destination.mkdir(parents=True)
    save_unified(model,destination/"model.pt",seed,saved["steps"]+steps,objective="semantic-point" if point else "semantic-law",
                 starting_checkpoint=p.digest(checkpoint),normal_initialization=saved.get("normal_initialization",False))
    p.write_json(destination/"fit.json",dict(frames=frames,scale_frames=[f for f,_ in chosen],
        samples=len(x),scale_samples=sum(map(len,old)),steps=steps,dispersion=law.dispersion.item(),
        seconds=time.perf_counter()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated()))


def fit_ray_field(destination, checkpoint, steps, seed, seconds):
    """Learn conditional geometry and place it in the existing geometric excess channel."""
    if destination.exists() or not math.isfinite(seconds) or seconds<=0 or steps<1:
        raise ValueError("Use a fresh destination and positive finite training allocation")
    model = load_model(checkpoint)
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    continuing = hasattr(model,"ray_support")
    if continuing and (saved.get("objective")!="ray-support" or saved["seed"]!=seed or "ray_state" not in saved):
        raise ValueError("Continuing the fitted ray law requires its original seed, draws and Adam state")
    fit,_,_ = p.normal_populations()
    preparation = time.perf_counter()
    observed,frames = ray_training_observations(fit)
    measured = dict(preparation_seconds=time.perf_counter()-preparation)
    started = time.perf_counter()
    density,losses,ray_state = fit_ray_density(observed,seed,steps,seconds=seconds,
        head=model.ray_support.density if continuing else None,resume=saved.get("ray_state") if continuing else None,
        report=measured)
    fit_time = time.perf_counter()-started
    calibration = time.perf_counter()
    host = p.FrozenHost()
    scale = normal_fit_groups(fit)[1]
    scores,old,scale_frames = [],[],[]
    with torch.no_grad():
        for i in np.linspace(0,len(scale)-1,8,dtype=int):
            f,record = scale[i]
            raw = p.read_normal_record(record)
            obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
            _,enc = model.encode_measurements(obs,native_measurements(obs,np.arange(len(obs.ids))))
            rows = p.normal_queries(f,raw)
            scores.append(ray_surprise(density,obs.xyz,rows))
            old.append(enc["estimated_support"][rows].cpu().numpy())
            scale_frames.append(f)
    knots,values = support_quantiles(np.concatenate(scores),np.concatenate(old))
    model.ray_support = RaySupport(density,knots,values)
    destination.mkdir(parents=True)
    save_unified(model,destination/"model.pt",seed,saved["steps"]+len(losses),objective="ray-support",ray_state=ray_state,
                 starting_checkpoint=p.digest(checkpoint),normal_initialization=saved.get("normal_initialization",False))
    p.write_json(destination/"fit.json",dict(frames=frames,scale_frames=scale_frames,examples=len(observed[0]),
                 updates=len(losses),exposures=len(losses)*256,fit_seconds=fit_time,
                 scale_seconds=time.perf_counter()-calibration,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 **measured,nll=[float(np.mean(losses[i:i+256])) for i in range(0,len(losses),256)]))


def reference_query(model, evidence, rows):
    residual = evidence["joint_residual"][rows]
    metric = hasattr(model, "bank_coordinates")
    features = model.joint_features(evidence["appearance"][rows], evidence["geometry"][rows],
                                    None if metric else residual)
    return model.joint_memory.coordinates(features,residual if metric else None)


def registered_panel(folder, split, records):
    with np.load(folder / "cohort.npz") as data:
        rows = (data["split"] == split) & data["ordinary"] & data["peer_valid"]
        values = {k: data[k][rows] for k in ("frame", "slot", "peer_slot", "measured", "peer_measured",
                                             "ordinary_weight", "peer_label")}
    for frame in np.unique(values["frame"]):
        mask = values["frame"] == frame
        for shift, slots, target in ((0, "slot", "measured"), (-1, "peer_slot", "peer_measured")):
            raw = p.read_normal_record(records[frame + shift])
            ids = values[slots][mask]
            indices = np.searchsorted(raw["slots"], ids)
            if not np.array_equal(raw["slots"][indices], ids) or not raw["normal"][indices].all():
                raise ValueError("Registered observations lost their normal original slots")
            actual = measured_support(raw["xyzi"][:, :3])[indices]
            if not np.array_equal(actual, values[target][mask]):
                raise ValueError("Cached physical measurement differs from current raw geometry")
    return values


@torch.inference_mode()
def registered_encodings(model, host, data, records):
    for frame in np.unique(data["frame"]):
        mask = data["frame"]==frame
        raw = p.read_normal_record(records[frame])
        peer = p.read_normal_record(records[frame-1])
        peer_rows = np.searchsorted(peer["slots"],data["peer_slot"][mask])
        y = peer["allowed"][peer_rows]
        if not np.array_equal(np.where(y.any(1),y.argmax(1),-1),data["peer_label"][mask]):
            raise ValueError("Registered peer class and original-slot annotation differ")
        obs = p.adapted_observations(host,raw["xyzi"],raw["slots"])
        rows = np.searchsorted(obs.ids,data["slot"][mask])
        if not np.array_equal(obs.ids[rows],data["slot"][mask]):
            raise ValueError("Source joint coordinates lost their original slots")
        _,enc = model.encode_measurements(obs,native_measurements(obs,np.arange(len(obs.ids))))
        yield mask,enc,rows


@torch.inference_mode()
def registered_queries(model, host, data, records):
    queries = np.empty((len(data["frame"]),model.joint_memory.bank.shape[1]))
    selected = np.empty((len(queries),4),dtype=np.int64)
    for mask,enc,rows in registered_encodings(model,host,data,records):
        queries[mask] = reference_query(model,enc,rows).numpy()
        sub = {k:v[rows] for k,v in enc.items() if k in (
            "semantic","appearance","alternate_appearance","geometry","view_variance","joint_residual")}
        selected[mask] = model.retrieve(sub)[3].cpu().numpy()
    return queries, selected


def outcome_losses(prediction,physical,labels):
    mu,logvar,available,logits = prediction
    error = (physical-mu).square().mean(1)
    nll = .5*(error*(-logvar).exp()+logvar)
    indicator = F.binary_cross_entropy_with_logits(available,(labels>=0).float())
    categorical = F.cross_entropy(logits,labels,ignore_index=-1,reduction="sum")/len(labels)
    return nll.mean(),indicator,categorical


def fit_outcomes(x,physical,labels,weights,classes,seed,*,head=None,resume=None,steps=512,seconds=float("inf")):
    torch.manual_seed(seed)
    d = physical.shape[1]
    center = np.average(x,axis=0,weights=weights)
    scale = np.sqrt(np.average((x-center)**2,axis=0,weights=weights)).clip(1.e-8)
    if head is None:
        head = OutcomeHead(center,scale,d,classes)
        mapped = labels>=0
        mean = np.average(physical,axis=0,weights=weights)
        variance = np.average(((physical-mean)**2).mean(1),weights=weights)
        mass = np.average(mapped,weights=weights)
        prior = np.bincount(labels[mapped],weights=weights[mapped]*len(x),minlength=classes)+.5
        bias = np.r_[mean,np.log(variance),np.log(mass/(1-mass)),np.log(prior/prior.sum())]
        with torch.no_grad():
            head.network[-1].weight.zero_()
            head.network[-1].bias.copy_(torch.from_numpy(bias))
    x,physical = (torch.as_tensor(v,dtype=torch.float32) for v in (x,physical))
    labels = torch.as_tensor(labels,dtype=torch.long)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(head.parameters(),lr=.001)
    if resume is not None:
        opt.load_state_dict(resume["optimizer"])
        rng.bit_generator.state = resume["rng"]
    initial = {k:v.detach().clone() for k,v in head.named_parameters()}
    gradients = {k:0. for k in initial}
    started = time.perf_counter()
    history = []
    for _ in range(steps):
        if history and time.perf_counter()-started>=seconds:
            break
        rows = rng.choice(len(x),256,replace=True,p=weights)
        terms = outcome_losses(head(x[rows]),physical[rows],labels[rows])
        loss = sum(terms)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for k,v in head.named_parameters():
            gradients[k] = max(gradients[k],float(v.grad.norm()))
        opt.step()
        history.append([float(v.detach()) for v in terms])
    updates = {k:float((v.detach()-initial[k]).norm()) for k,v in head.named_parameters()}
    return head,history,dict(optimizer=opt.state_dict(),rng=rng.bit_generator.state),dict(
        seconds=time.perf_counter()-started, max_gradient=gradients,updates=updates)


def fit_registered(destination,checkpoint,steps,seconds,seed,*,unconditional_support=False):
    """Train the repeat-outcome selector against raw-verified optimizer observations."""
    if destination.exists() or steps<0 or not math.isfinite(seconds) or seconds<=0:
        raise ValueError("Use a fresh output and a valid training budget")
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model = load_model(checkpoint)
    continuing = hasattr(model,"outcome")
    if continuing and saved["seed"]!=seed:
        raise ValueError("Resume a registered fit with its original draw seed")
    if not steps:
        if not continuing or not unconditional_support or hasattr(model.outcome,"unconditional_support"):
            raise ValueError("A zero-update intervention requires a fitted conditional selector")
        model.outcome.register_buffer("unconditional_support",torch.tensor(True))
        destination.mkdir(parents=True)
        save_unified(model,destination/"model.pt",seed,saved["steps"],objective="registered",
                     starting_checkpoint=p.digest(checkpoint),normal_initialization=saved["normal_initialization"],
                     registered_updates=saved["registered_updates"],registered_state=saved["registered_state"])
        return
    started = time.perf_counter()
    fit_records = p.normal_populations()[0]
    records = dict(fit_records)
    data = registered_panel(p.ROOT/"assets/runs/normal-tail",1,records)
    if not set(data["frame"]).issubset(dict(normal_fit_groups(fit_records)[2])):
        raise ValueError("Registered fit requires normal optimizer rows")
    x,_ = registered_queries(model,p.FrozenHost(),data,records)
    weights = data["ordinary_weight"].astype(float)
    for f in np.unique(data["frame"]):
        mask = data["frame"]==f
        weights[mask] /= weights[mask].sum()
    weights /= weights.sum()
    scale = model.shortlist.verifier.compatibility.scale.cpu().numpy().astype(float)
    prep = time.perf_counter()-started
    head,history,state,report = fit_outcomes(x,data["peer_measured"]/scale,data["peer_label"],weights,
        model.classes,seed,head=model.outcome.cpu() if continuing else None,resume=saved.get("registered_state"),
        steps=steps,seconds=seconds)
    if unconditional_support and not hasattr(head,"unconditional_support"):
        head.register_buffer("unconditional_support",torch.tensor(True))
    model.outcome = head.to(model.neighbor_weight.device)
    destination.mkdir(parents=True)
    save_unified(model,destination/"model.pt",seed,saved["steps"]+len(history),objective="registered",
                 starting_checkpoint=p.digest(checkpoint),normal_initialization=saved.get("normal_initialization",False),
                 registered_updates=saved.get("registered_updates",0)+len(history),registered_state=state)
    p.write_json(destination/"fit.json",dict(**report,history=history,seed=seed,preparation_seconds=prep,
                fit_pairs=len(x),frames=np.unique(data["frame"]).tolist(),exposures=256*len(history),
                peak_cuda_bytes=torch.cuda.max_memory_allocated()))


def reference_boundary(parent, evidence, rows):
    """Compare each selected reference with its closest outside competitor on normal crops."""
    distances = torch.cdist(reference_query(parent,evidence,rows), parent.joint_memory.bank.cpu())
    ids = evidence["reference_ids"][rows].cpu()
    competitor = distances.scatter(1, ids, float("inf")).argmin(1, keepdim=True)
    ids = torch.cat((ids, competitor), 1)
    selected = distances.gather(1, ids)
    gap = (selected[:, 4:] - selected[:, 3:4]).clamp_min(1.e-7)
    return ids, gap, ((selected[:, 4:] - selected[:, :4]) / gap).sigmoid()


FIELD_OBJECTIVES = ("joint", "pooled", "explain", "metric", "gap-metric", "norm-metric", "bounded-metric", "semantic-reliability", "region-reliability", "normal-field", "registered-joint", "patch-joint")


def peer_mark_cost(profile,classes,measured,ids,allowed=None):
    """Uniform observed-template mixture cost, omitting the common physical normalizer."""
    delta=(measured[:,None]-profile.profiles[ids])/profile.scale
    log_mass=-.5*delta.square().mean(2)
    if allowed is not None:
        probability=(classes[ids]*allowed[:,None]).sum(2)
        # An unmapped true inlier supplies no categorical observation.
        probability=torch.where(allowed.any(1,keepdim=True),probability,torch.ones_like(probability))
        log_mass=log_mass+probability.log()
    return math.log(ids.shape[1])-torch.logsumexp(log_mass,dim=1)


def fit_joint(destination, checkpoint, steps, seed, objective, seconds, *, appearance_kernel=False, field_optimizer=None, pooled_medoids=False, compact_native=False,peer_mark=None,direct_summaries=False,observe_metric_terms=None):
    """Fit the deployed graph on measured normal surfaces with optional migration supervision."""
    if destination.exists() or steps < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Use a fresh output, nonnegative steps and positive finite seconds")
    independent = objective == "normal-field"
    pooled = objective != "joint"
    registered = objective in ("registered-joint", "patch-joint")
    reliability = objective in ("semantic-reliability","region-reliability")
    bounded = objective == "bounded-metric" or reliability
    metric = objective in ("metric", "gap-metric", "norm-metric") or bounded
    explain = registered or objective == "explain" or metric
    if observe_metric_terms is not None and not metric:
        raise ValueError("Loss attribution is defined for the complete metric fit")
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True) if checkpoint else {}
    previous_mark=saved.get("peer_mark")
    if previous_mark is not None and peer_mark not in (None,previous_mark):
        raise ValueError("Cannot switch the enrolled peer-mark objective during a continuation")
    peer_mark=peer_mark or previous_mark
    if peer_mark and not independent:
        raise ValueError("Peer-mark supervision requires a teacher-free normal field")
    if independent and saved and not saved.get("normal_initialization"):
        raise ValueError("Teacher-free continuation requires a normal-only initialization")
    continuing = saved.get("objective") == objective
    if continuing and saved["seed"] != seed:
        raise ValueError("A continuation requires its original normal draw seed")
    completed = 0
    teacher = None if independent else V1_CHECKPOINT if registered else checkpoint
    if continuing:
        if "field_draws" in saved:
            completed = saved["field_draws"]
            if not independent:
                teacher = p.ROOT / saved["field_teacher"]
                if p.digest(teacher) != saved["field_teacher_digest"]:
                    raise ValueError("The migration teacher differs from the saved field fit")
        else:
            # Earlier field endpoints recorded cumulative updates. Their initial
            # export is the migrated teacher in the same scoring coordinates.
            initial = checkpoint.parent / "initial.pt"
            completed = saved["steps"] - torch.load(initial,map_location="cpu",weights_only=True)["steps"]
            if not independent:
                teacher = initial
    teacher_path = teacher.resolve() if teacher else None
    if teacher_path and teacher_path.is_relative_to(p.ROOT):
        teacher_path = teacher_path.relative_to(p.ROOT)
    details = dict(objective=objective, normal_initialization=independent,
                   starting_checkpoint=p.digest(checkpoint) if checkpoint else None,
                   field_teacher=str(teacher_path) if teacher_path else None,
                   field_teacher_digest=p.digest(teacher) if teacher else None)
    if peer_mark:
        details["peer_mark"]=peer_mark
    parent = load_model(teacher) if teacher is not None else None
    if appearance_kernel and (not independent or checkpoint is not None):
        raise ValueError("Appearance pretraining precedes fresh normal-only enrollment")
    appearance_report = {} if appearance_kernel else None
    if appearance_kernel or saved.get("appearance_initialization") == "kernel":
        details["appearance_initialization"] = "kernel"
    if pooled_medoids and (not independent or checkpoint is not None):
        raise ValueError("Pooled medoid enrollment requires fresh normal-only initialization")
    if pooled_medoids or saved.get("enrollment") == "pooled-medoids":
        details["enrollment"] = "pooled-medoids"
    if compact_native and (not independent or checkpoint is not None or appearance_kernel or not pooled_medoids):
        raise ValueError("Compact native initialization uses fresh pooled medoids without a category-kernel fit")
    if compact_native or saved.get("appearance_initialization")=="compact-native":
        details["appearance_initialization"] = "compact-native"
    model = load_model(checkpoint) if checkpoint is not None else initialize_normal_field(
        seed, appearance_report=appearance_report, pooled_medoids=pooled_medoids, compact_native=compact_native)
    if direct_summaries and not hasattr(model,"marginal_summaries"):
        if continuing and saved.get("field_optimizer")=="adam" and "optimizer_state" in saved:
            raise ValueError("Folding a running Adam field requires migrating its optimizer state")
        model.learn_direct_summaries()
    if registered and (not hasattr(model,"outcome") or not hasattr(model.outcome,"unconditional_support")):
        raise ValueError("Registered joint refinement requires the all-bank absolute support selector")
    if model.shortlist.verifier.response_mode != INTRINSIC:
        raise ValueError("Joint training requires the intrinsic response operator")
    if not hasattr(model, "evidence_location"):
        model.learn_evidence_scale()
    if pooled:
        model.learn_pooling()
    if (metric or (independent and checkpoint is None)) and not hasattr(model, "bank_coordinates"):
        if any(parameter.count_nonzero() for parameter in model.expansion["joint_residual"].parameters()):
            raise ValueError("Distance-coordinate migration requires a zero raw residual")
        model.register_buffer("bank_coordinates", torch.tensor(True))
    field_optimizer = field_optimizer or saved.get("field_optimizer", "adam" if registered or bounded else "sgd")
    if field_optimizer not in ("sgd", "adam") or (field_optimizer == "adam" and not (independent or registered or bounded)):
        raise ValueError("Adaptive field fitting requires independent or registered joint training")
    if field_optimizer == "adam":
        details["field_optimizer"] = "adam"
        if saved.get("field_optimizer") == "adam" and "optimizer_state" in saved:
            details["optimizer_state"] = saved["optimizer_state"]
    destination.mkdir(parents=True)
    if appearance_report is not None:
        p.write_json(destination/"appearance-fit.json", appearance_report)
    saved_steps = saved.get("steps",0)
    save_unified(model,destination/"initial.pt",seed,saved_steps,field_draws=completed,**details)
    if not steps:
        return
    if field_optimizer == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=1.e-4)
        if "optimizer_state" in details:
            optimizer.load_state_dict(details.pop("optimizer_state"))
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=1.e-4)
    fit = dict(normal_fit_groups(p.normal_populations()[0])[2])
    starts = [i for i in fit if i < 207 and i+1 in fit and i+2 in fit]
    host = p.FrozenHost()
    started = time.perf_counter()
    initial = {k:v.detach().clone() for k,v in model.named_parameters()}
    max_gradient = {k:0. for k in initial}
    history = []
    semantic_history = []
    for step in range(completed,completed+steps):
        if history and time.perf_counter()-started >= seconds:
            break
        rng = np.random.default_rng([seed, step, 1181])
        frame = int(rng.choice(starts))
        frames = range(frame, frame+3)
        with torch.no_grad():
            records = []
            for f in frames:
                raw = p.read_normal_record(fit[f])
                records.append((raw, p.adapted_observations(host, raw["xyzi"], raw["slots"])))
            raw, full = records[0]
            center = full.xyz[rng.choice(p.normal_queries(frame,raw))] @ raw["pose"][:3,:3].T + raw["pose"][:3,3]
            crops = [unified_crop(r,o,center) for r,o in records]
            left,right = unified_correspondences(frames,crops,records)
            obs,labels,inside = crops[0]
            rows = np.flatnonzero(inside)
            rows = np.sort(rng.choice(rows,min(256,len(rows)),replace=False))
            fixed = {} if metric else None
            target = parent.predict(obs,evidence=fixed)["score"] if parent is not None else None
            if metric:
                teacher_ids,gap,probability = reference_boundary(parent,fixed,rows)
            peer = parent.predict(crops[1][0])["score"][right] if parent is not None and len(right) and not explain else None
            if objective == "patch-joint":
                # Match the number of supervised peers per draw, changing their selection rule only.
                # Patch eligibility is computed in the complete scans before subsampling.
                if len(left):
                    import tail
                    interior = np.flatnonzero(inside)
                    slots = obs.ids[interior]
                    source_rows = np.searchsorted(raw["slots"],slots)
                    if not np.array_equal(raw["slots"][source_rows],slots):
                        raise ValueError("Patch source slots differ from the original returns")
                    patch = tail.patch_witness(*(r for r,_ in records),source_rows)
                    pool = np.flatnonzero(patch["peer_valid"])
                    if len(pool) < len(left):
                        raise ValueError("Insufficient patch matches for the paired exposure control")
                    draw = np.random.default_rng([seed,step,9813]).choice(pool,len(left),replace=False)
                    draw.sort()
                    left = interior[draw]
                    physical_peer = torch.as_tensor(patch["peer_measured"][draw],device=obs.features.device)
                    peer_label = torch.as_tensor(patch["peer_label"][draw],device=obs.features.device,dtype=torch.long)
            elif len(right) and registered:
                raw_peer,observed_peer = records[1]
                slots = crops[1][0].ids[right]
                peer_rows = np.searchsorted(observed_peer.ids,slots)
                if not np.array_equal(observed_peer.ids[peer_rows],slots) or not np.array_equal(raw_peer["slots"][peer_rows],slots):
                    raise ValueError("Registered joint target lost its original slot identity")
                physical_peer = torch.as_tensor(measured_support(observed_peer.xyz)[peer_rows],device=obs.features.device)
                allowed = raw_peer["allowed"][peer_rows]
                peer_label = torch.as_tensor(np.where(allowed.any(1),allowed.argmax(1),-1),device=obs.features.device)
            elif len(right) and (peer_mark or reliability):
                peer_raw,peer_obs=records[1]
                slots=crops[1][0].ids[right]
                peer_rows=np.searchsorted(peer_obs.ids,slots)
                if not np.array_equal(peer_raw["slots"][peer_rows],slots) or not peer_raw["normal"][peer_rows].all():
                    raise ValueError("Independent peer mark requires an aligned real inlier")
                physical_peer=torch.as_tensor(measured_support(peer_obs.xyz)[peer_rows],device=obs.features.device)
                allowed_peer=torch.as_tensor(peer_raw["allowed"][peer_rows],device=obs.features.device)
            elif len(right) and pooled:
                physical_peer = torch.as_tensor(measured_support(crops[1][0].xyz)[right],device=obs.features.device)
            if not explain:
                patch = physical_patches(obs,rows)
                patch_distances = physical_targets(patch,patch.roll(1,0))
                labels = torch.as_tensor(labels[rows],device=obs.features.device)
        e = {}
        score = model.predict(obs,evidence=e)["score"]
        if target is not None and not registered and not continuing and not history and not torch.allclose(score,target,rtol=0,atol=2.e-5 if pooled else 0):
            raise ValueError("Migrated scale changes first normal crop")
        loss = F.smooth_l1_loss(score[rows],target[rows]) if target is not None else score.new_zeros(())
        if reliability:
            slots = obs.ids[rows]
            pos = np.searchsorted(raw["slots"],slots)
            if not np.array_equal(raw["slots"][pos],slots) or not raw["normal"][pos].all():
                raise ValueError("Semantic reliability requires verified normal source slots")
            allowed = torch.as_tensor(raw["allowed"][pos],device=score.device)
            def semantic_loss(indices,mask):
                # A higher score softens the categorical law. Marginalize the
                # class likelihood over all fine-to-native admissible classes.
                use = mask.any(1)
                scaled = obs.logits[indices][use] * torch.exp(-0.5*torch.asinh(score[indices][use]))[:,None]
                logp = scaled.log_softmax(1)
                return -logp.masked_fill(~mask[use],-torch.inf).logsumexp(1).mean()
            if objective=="region-reliability":
                # Preserve the teacher's relative evidence at one actual normal
                # peak per connected component. Large surfaces receive one vote.
                interior = np.flatnonzero(inside)
                groups = e["region_groups"][interior]
                old = target[interior].detach().cpu().numpy()
                order = np.lexsort((interior,-old,groups))
                peaks = interior[order[np.r_[True,np.diff(groups[order])!=0]]]
                old_log = target[peaks].double().log_softmax(0)
                new_log = score[peaks].double().log_softmax(0)
                loss = loss + (old_log.exp()*(old_log-new_log)).sum()
            semantic_losses = []
            if allowed.any():
                semantic_losses.append(semantic_loss(rows,allowed))
            peer_count = 0
            if len(left):
                peer_count = int(allowed_peer.any(1).sum())
                if peer_count:
                    semantic_losses.append(semantic_loss(left,allowed_peer))
            semantic = torch.stack(semantic_losses).mean() if semantic_losses else score.new_zeros(())
            loss = loss + semantic
            semantic_history.append([int(allowed.any(1).sum()),peer_count,float(semantic.detach())])
        terms = {"score_anchor":loss} if observe_metric_terms is not None else None
        if metric:
            query = reference_query(model,e,rows)
            distances = (query[:,None] - model.joint_memory.bank.cpu()[teacher_ids]).norm(dim=2)
            logits = (distances[:,4:] - distances[:,:4]) / gap
            if objective in ("gap-metric","norm-metric"):
                # Relative teacher odds use a local gap as temperature. Weighting by that
                # same gap cancels inverse-gap leverage in distance-coordinate gradients.
                per_row = F.binary_cross_entropy_with_logits(logits,probability,reduction="none").mean(1)
                width = gap.flatten()
                boundary = (per_row * (width/width.mean())).mean().to(loss.device)
                if objective=="norm-metric":
                    # Control for magnitude in parameter space, retaining the original
                    # direction. Both derivatives use this control's identical current state.
                    ordinary = per_row.mean().to(loss.device)
                    active = [v for v in model.parameters() if v.requires_grad]
                    def boundary_norm(value):
                        grad = torch.autograd.grad(value,active,allow_unused=True,retain_graph=True)
                        return sum(v.detach().double().square().sum().item() for v in grad if v is not None)**.5
                    old_norm,new_norm = boundary_norm(ordinary),boundary_norm(boundary)
                    if old_norm==0 and new_norm!=0:
                        raise ValueError("Nonzero weighted boundary has no unweighted gradient direction")
                    factor = new_norm/old_norm if old_norm else 1.
                    boundary = ordinary * factor
            else:
                boundary = F.binary_cross_entropy_with_logits(logits,probability).to(loss.device)
            if bounded:
                # Bound this teacher term before combining it with independent
                # supervision. A small teacher gap cannot consume the whole clip.
                active = [v for v in model.parameters() if v.requires_grad]
                gradients = torch.autograd.grad(boundary,active,allow_unused=True,retain_graph=True)
                norm = torch.stack([g.detach().double().norm().to(loss.device) for g in gradients if g is not None]).norm()
                boundary = boundary / norm.clamp_min(1.)
                if reliability:
                    semantic_history[-1].append(float(norm))
            loss = loss + boundary
            if terms is not None:
                terms["retrieval_boundary"] = boundary
        if len(left) and pooled:
            profile = model.shortlist.verifier.compatibility
            ids = e["reference_ids"][left]
            agreement = profile.agreement(physical_peer,ids).detach()
            if registered:
                query = reference_query(model,e,left).to(device=physical_peer.device,dtype=torch.float32)
                loss = loss + sum(outcome_losses(model.outcome(query),physical_peer/profile.scale,peer_label))
            v = model.shortlist.verifier
            prediction = v.relation.logits(e["compatibility"]["surprise"][left])
            physical_loss = F.binary_cross_entropy_with_logits(prediction,agreement)
            loss = loss + physical_loss
            if terms is not None:
                terms["peer_agreement"] = physical_loss
            if target is None:
                # Supervise the deployed scalar from an independently observed normal peer.
                if peer_mark:
                    goal=peer_mark_cost(profile,v.relation.classes,physical_peer,ids,
                                        allowed_peer if peer_mark=="joint" else None).detach()
                else:
                    goal=-agreement.amax(1).clamp_min(1.e-6).log()
                loss = loss + F.smooth_l1_loss(score[left],goal)
        if peer is not None:
            loss = loss + F.smooth_l1_loss(score[left],peer)
        if not explain:
            g = e["geometry"][rows]
            valid = patch_distances.isfinite()
            if valid.any():
                loss = loss + F.smooth_l1_loss((g-g.roll(1,0)).square().sum(1)[valid],patch_distances[valid])
            a = F.normalize(e["appearance"][rows],dim=1)
            marked = (labels>=0) & (labels.roll(1)>=0)
            if marked.any():
                loss = loss + F.mse_loss((a*a.roll(1,0)).sum(1)[marked],(labels==labels.roll(1)).float()[marked])
        if terms is not None:
            observe_metric_terms(model,step,terms,loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        for name,parameter in model.named_parameters():
            if parameter.grad is not None:
                max_gradient[name] = max(max_gradient[name],float(parameter.grad.norm()))
        optimizer.step()
        history.append([frame,len(rows),len(left),float(loss.detach())])
    if field_optimizer == "adam":
        details["optimizer_state"] = optimizer.state_dict()
    save_unified(model,destination/"model.pt",seed,saved_steps+len(history),field_draws=completed+len(history),**details)
    if reliability:
        p.write_json(destination/"semantic-supervision.json",semantic_history)
    p.write_json(destination/"fit.json",dict(history=history,max_gradient=max_gradient,seconds=time.perf_counter()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(), updates={k:float((v.detach()-initial[k]).norm())
                 for k,v in model.named_parameters()}))


def fit_unified(destination, seed, steps, seconds, checkpoint=None):
    """Fit one stage with fixed reference identities on real normal observations from the optimizer split."""
    if destination.exists() or steps < 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Use a fresh destination, nonnegative steps and positive finite seconds")
    reference = _load_reference()
    model = FunctionPreservingATG.from_reference(reference, seed=seed).eval()
    device = reference.input_mean.device
    completed = 0
    if checkpoint is not None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved.get("kind") != "function-preserving-atg" or saved.get("source_sha256") != APPEARANCE_SOURCE_SHA
                or saved.get("seed") != seed or steps == 0):
            raise ValueError("Resume requires a function-preserving checkpoint from this source and seed")
        restore_unified(model, saved["model"])
        completed = int(saved["steps"])
    destination.mkdir(parents=True)

    if steps == 0:
        save_unified(model, destination / "initial.pt", seed, 0)
        return
    host = p.FrozenHost()
    enrollment, _, fit = normal_fit_groups(p.normal_populations()[0])
    if completed == 0:
        unified_prior(model, reference, host, enrollment, seed)
    fit = dict(fit)
    starts = sorted(i for i in fit if i+1 in fit and i+2 in fit)
    if not starts:
        raise ValueError("No consecutive optimizer-frame triple for normal surface supervision")
    widths = (reference.score_quantiles[1:, 2] - reference.score_quantiles[1:, 0]).detach()
    if not torch.all(widths > 0):
        raise ValueError("Invalid source distance widths")
    # Only the active three scans and their current crop are retained. The host is frozen.
    # The historical objectives updated neither a measured block nor semantic modulation.
    model.shortlist.verifier.output.measured.requires_grad_(False)
    model.shortlist.verifier.relation.requires_grad_(False)
    parameters = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.SGD(parameters.values(), lr=1.e-3)
    initial = {k: v.detach().cpu().clone() for k, v in parameters.items()}
    tasks = ("reference", "physical", "appearance", "repeat")
    counts = {k: dict(proposals=0, accepted=0, observations=0, loss_sum=0.) for k in tasks}
    group_gradients, seen, last_window = {}, set(), None
    peak_drift = torch.zeros_like(widths)
    ordered_changes, membership_changes, checked = 0, 0, 0
    largest_score_shift = 0.
    optimizer_seconds = 0.
    started = time.perf_counter()
    for step in range(completed, completed+steps):
        window = step // len(tasks)
        # One measured crop shared across four objectives. A checkpoint resumes at the same crop.
        if last_window != window:
            rng = np.random.default_rng([seed, window])
            first = int(rng.choice(starts))
            frames = (first, first+1, first+2)
            seen.update(frames)
            records = []
            with torch.no_grad():
                for frame in frames:
                    raw = p.read_normal_record(fit[frame])
                    records.append((raw, p.adapted_observations(host, raw["xyzi"], raw["slots"])))
                raw, full = records[0]
                center = full.xyz[rng.choice(p.normal_queries(first, raw))]
                center = center @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]
                crops = [unified_crop(raw, full, center) for raw, full in records]
                left, right = unified_correspondences(frames, crops, records)
                obs, fine, inside = crops[0]
                rows = np.flatnonzero(inside)
                rows = np.sort(rng.choice(rows, size=min(128, len(rows)), replace=False))
                if len(rows) < 2:
                    raise ValueError("Normal crop lacks two eligible interior observations")
                fixed = {}
                fixed_score = reference.predict(obs, evidence=fixed)["score"]
                repeat_target = reference.predict(crops[1][0])["score"][right] if len(left) else None
                physical = physical_patches(obs, rows)
                measured = physical_targets(physical, physical.roll(1, 0))
                labels = torch.as_tensor(fine[rows], device=device)
                del records, raw, full, crops
            last_window = window
        torch.cuda.synchronize(device)
        before_update = time.perf_counter()
        evidence = {}
        prediction = model.predict(obs, evidence=evidence)
        with torch.no_grad():
            drift_before = unified_metric_drift(evidence, fixed, rows, widths)
        task = tasks[step % len(tasks)]
        if task == "reference":
            # Last column of each of the two surroundings blocks counts occupied neighboring cells.
            context = evidence["reference_context"][rows]
            available = (context[:, model.classes] > 0) | (context[:, -1] > 0)
            logits = model.context_logits(context, evidence["physical"][rows], evidence["range"][rows])
            terms = -logits.log_softmax(1).gather(1, fixed["reference_ids"][rows]).mean(1)[available]
        elif task == "physical":
            geom = evidence["geometry"][rows]
            d2 = (geom - geom.roll(1, 0)).square().sum(1)
            valid = measured.isfinite()
            terms = F.smooth_l1_loss(d2[valid], measured[valid], reduction="none")
        elif task == "appearance":
            mapped = labels >= 0
            a = F.normalize(evidence["appearance"][rows][mapped], dim=1)
            same = labels[mapped, None] == labels[mapped][None, :]
            eye = torch.eye(len(a), device=device, dtype=torch.bool)
            same = same & ~eye
            valid = same.any(1) & (~same & ~eye).any(1)
            logits = (a @ a.T) / .2
            terms = (logits.masked_fill(eye, -torch.inf)[valid].logsumexp(1)
                     - logits.masked_fill(~same, -torch.inf)[valid].logsumexp(1))
        else:
            # Distinct registered observations. The partner's fixed source score anchors its scale and level.
            terms = (F.smooth_l1_loss(prediction["score"][left], repeat_target, reduction="none")
                     if repeat_target is not None else prediction["score"].new_empty(0))
        report = counts[task]
        if terms.numel():
            loss = terms.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters.values(), 5., error_if_nonfinite=True)
            changed = {k: v.detach().clone() for k, v in parameters.items() if v.grad is not None}
            for name in changed:
                group = name.split(".")[0]
                norm = float(parameters[name].grad.detach().norm())
                group_gradients[group] = max(group_gradients.get(group, 0.), norm)
            optimizer.step()
            with torch.no_grad():
                proposed = {}
                proposed_score = model.predict(obs, evidence=proposed)["score"]
                drift = unified_metric_drift(proposed, fixed, rows, widths)
                # On this observed crop, respect 0.1 source IQR per role. When the current state
                # already exceeds that budget on a new crop, an update may not increase that error.
                accepted = bool(torch.isfinite(proposed_score).all() & torch.isfinite(drift).all()
                                & (drift <= drift_before.clamp_min(.1)).all())
                if not accepted:
                    for name, old in changed.items():
                        parameters[name].copy_(old)
                peak_drift = torch.maximum(peak_drift, drift if accepted else drift_before)
                retained = (proposed if accepted else evidence)["reference_ids"][rows]
                original = fixed["reference_ids"][rows]
                ordered_changes += int((retained != original).any(1).sum())
                membership_changes += int((retained.sort(1).values != original.sort(1).values).any(1).sum())
                checked += len(rows)
                score = proposed_score if accepted else prediction["score"]
                largest_score_shift = max(largest_score_shift, float((score[rows] - fixed_score[rows]).abs().max()))
            report["accepted"] += int(accepted)
            report["proposals"] += 1
            report["observations"] += len(terms)
            report["loss_sum"] += float(loss.detach())
        torch.cuda.synchronize(device)
        optimizer_seconds += time.perf_counter() - before_update
        if optimizer_seconds >= seconds:
            break
    updates = {}
    for name, value in parameters.items():
        group = name.split(".")[0]
        updates[group] = updates.get(group, 0.) + (value.detach().cpu()-initial[name]).double().square().sum().item()
    save_unified(model, destination / "model.pt", seed, step+1)
    p.write_json(destination / "fit.json", dict(seed=seed, steps=step+1, starting_step=completed,
                 source_sha256=APPEARANCE_SOURCE_SHA, tasks=counts, enrollment=[i for i, _ in enrollment],
                 optimizer_frames=sorted(seen), source_distance_rms_budget_iqr=.1,
                 reference_checks=checked, ordered_identity_changes=ordered_changes,
                 top_four_membership_changes=membership_changes, largest_observed_normal_score_shift=largest_score_shift,
                 observed_peak_rms_iqr=peak_drift.tolist(), maximum_clipped_parameter_grad=group_gradients,
                 group_update_l2={k: math.sqrt(v) for k, v in updates.items()},
                 crop_returns=2048, inner_returns=1024, primary_queries=128,
                 optimizer="SGD", learning_rate=.001, gradient_clip=5., optimizer_seconds=optimizer_seconds,
                 seconds=time.perf_counter()-started))


@torch.no_grad()
def full_compatibility_inputs(model, full, *, context):
    """Measure the complete source scan before gathering any crop slots.

    The independent native features give an ordered-retrieval oracle when the A/G and joint
    retrieval expansions are zero. Normal fit can update the post-retrieval verifier and shared
    representation, while these frozen expansions keep the enrolled reference coordinates fixed.
    """
    rows = np.arange(len(full.ids))
    inputs = native_measurements(full, rows)
    sample, encoded = NativeR3.encode_measurements(model, full, inputs)
    features = model.joint_features(encoded["appearance"], encoded["geometry"])
    surrounding = None
    if context:
        surrounding = torch.as_tensor(neighbor_design(sample, encoded, rows),
                                      dtype=full.logits.dtype, device=full.logits.device)
    return inputs, surrounding, features


def complete_observation_support(obs, full, full_support, tree, rows):
    """Require identical measured source cells and eight full-scan neighbor identities for each query."""
    if not len(rows):
        return np.zeros(0, dtype=bool)
    crop_rows = np.searchsorted(full.ids, obs.ids)
    if not np.array_equal(full.ids[crop_rows], obs.ids):
        raise ValueError("Crop and full-scan slots differ")
    source = measured_support(obs.xyz)
    # Compare all eight values; equal counts at both scales imply the full occupied cells
    # are present. Also verify the actual continuous values used by the verifier.
    complete = (source == full_support[crop_rows]).all(1)
    near = other_neighbors(obs.xyz, 32)[0][rows, :8]
    query_rows = crop_rows[rows]
    distances, indices = tree.query(full.xyz[query_rows], k=33, eps=0, workers=1)
    distances[indices == query_rows[:, None]] = np.inf
    order = np.argsort(distances, axis=1, kind="stable")[:, :8]
    nearest = np.take_along_axis(indices, order, axis=1)
    same_set = (np.sort(crop_rows[near], axis=1) == np.sort(nearest, axis=1)).all(1)
    return complete[rows] & complete[near].all(1) & same_set


@torch.no_grad()
def enroll_support(model, host, records, seed):
    """Enroll physical support in four selected templates, independently of supervised surfaces."""
    bank = model.shortlist.verifier.compatibility
    total = torch.zeros_like(bank.profiles, dtype=torch.float64, device="cpu")
    freq = torch.zeros(len(total), dtype=torch.float64)
    first, second = torch.zeros_like(total[0]), torch.zeros_like(total[0])
    count, eligible = 0, 0
    for frame, record in records:
        raw = p.read_normal_record(record)
        full = p.adapted_observations(host, raw["xyzi"], raw["slots"])
        rng = np.random.default_rng([seed, frame, 31])
        center = full.xyz[rng.choice(p.normal_queries(frame, raw))]
        obs, _, inside = unified_crop(raw, full, center @ raw["pose"][:3, :3].T + raw["pose"][:3, 3])
        _, _, features = full_compatibility_inputs(model, full, context=False)
        support = measured_support(full.xyz)
        rows = np.flatnonzero(inside)
        eligible += len(rows)
        rows = rows[complete_observation_support(obs, full, support, cKDTree(full.xyz), rows)]
        source = np.searchsorted(full.ids, obs.ids[rows])
        if not len(source):
            continue
        ids = model.joint_memory(features[source])[1].cpu().flatten()
        y = torch.from_numpy(support[source]).double()
        total.index_add_(0, ids, y.repeat_interleave(4, dim=0))
        freq += torch.bincount(ids, minlength=len(freq))
        first += y.sum(0)
        second += (y*y).sum(0)
        count += len(y)
    mean = first / count
    scale = (second / count - mean.square()).sqrt()
    if not (torch.isfinite(scale) & (scale > 0)).all():
        raise ValueError("Enrollment requires nonconstant measured support at both scales")
    # Eight pseudo-observations with the global mean shrink rare profiles and
    # make the zero-enrollment fallback exactly the unconditional mean.
    bank.profiles.copy_((total + 8*mean) / (freq[:, None] + 8))
    bank.scale.copy_(scale)
    return dict(returns=count, eligible=eligible, template_counts=freq.long().tolist(), pseudo_observations=8,
                measurement_scale=scale.tolist(), measurement_mean=mean.tolist())


@torch.no_grad()
def compatibility_crops(model, host, optimizer, seed):
    """Preselect optimizer and disjoint validation windows; only the source uses frozen host features."""
    from witness import witness_triples

    samples = [[], []]
    coverage = [dict(registered=0, complete=0), dict(registered=0, complete=0)]
    for split, frame in witness_triples(optimizer):
        frames = (frame, frame+1, frame+2)
        records = []
        for j in frames:
            raw = p.read_normal_record(optimizer[j])
            if j == frame:
                full = p.adapted_observations(host, raw["xyzi"], raw["slots"])
            else:
                full = raw_observations(raw)
            records.append((raw, full))
        future = measured_support(records[1][1].xyz)
        rng = np.random.default_rng([seed, frame, 1849])
        raw, full = records[0]
        support, tree = measured_support(full.xyz), cKDTree(full.xyz)
        inputs, context, features = full_compatibility_inputs(model, full, context=True)
        centers = full.xyz[rng.choice(p.normal_queries(frame, raw), 2, replace=False)]
        proposed, used = set(), set()
        for center in centers @ raw["pose"][:3, :3].T + raw["pose"][:3, 3]:
            crops = [unified_crop(r, f, center) for r, f in records]
            left, right = unified_correspondences(frames, crops, records)
            obs = crops[0][0]
            keep = np.array([int(slot) not in used for slot in obs.ids[left]], dtype=bool)
            left, right = left[keep], right[keep]
            if not len(left):
                continue
            proposed.update(obs.ids[left].tolist())
            same = complete_observation_support(obs, full, support, tree, left)
            left, right = left[same], right[same]
            coverage[split]["complete"] += len(left)
            if not len(left):
                continue
            used.update(obs.ids[left].tolist())
            target_slots = crops[1][0].ids[right]
            indices = np.searchsorted(records[1][1].ids, target_slots)
            if not np.array_equal(records[1][1].ids[indices], target_slots):
                raise ValueError("Registered target slots no longer match the second scan")
            source = np.searchsorted(full.ids, obs.ids)
            if not np.array_equal(full.ids[source], obs.ids):
                raise ValueError("Source inputs and observed crop slots differ")
            gathered = tuple(t[source] for t in inputs)
            ordered = model.joint_memory(features[source[left]])[1]
            samples[split].append((frame, obs, left, target_slots, torch.as_tensor(future[indices],
                device=obs.features.device), gathered, context[source], ordered))
        coverage[split]["registered"] += len(proposed)
    if any(not group for group in samples):
        raise ValueError("Missing training or validation correspondences")
    return samples, coverage


def matched_compatibility(model, sample, *, diagnostics=False, anchored=False):
    """Score the real deployed verifier and compare its four logits to a separate registered scan."""
    frame, obs, rows, target_slots, future, inputs, context, ordered = sample
    state = {}
    parts = {} if diagnostics else None
    model.predict_measurements(obs, inputs, reference_context=context, evidence=state, decomposition=parts)
    ids = state["reference_ids"][rows]
    if not torch.equal(ids, ordered):
        raise ValueError("Crop candidate identities differ from full-scan native retrieval")
    if not torch.equal(state["reference_context"][rows], context[rows]):
        raise ValueError("Verifier context differs from the complete source observation")
    if not torch.equal(state["physical"][rows], inputs[0][rows, -8:]):
        raise ValueError("Physical moments differ from the complete source observation")
    bank = model.shortlist.verifier.compatibility
    target = bank.agreement(future, ids)
    pair = state["compatibility"]
    logits = pair["anchored_logits" if anchored else "logits"][rows]
    if not diagnostics:
        return logits, target
    data = {k: v[rows].detach().cpu().numpy() for k, v in pair.items()}
    return dict(**data, frame=np.full(len(rows), frame, np.int32), slot=obs.ids[rows], second_slot=target_slots,
                ids=ids.cpu().numpy(),
                calibrated=parts["local_terms"][rows, 2].cpu().numpy(), target=target.cpu().numpy(),
                future=future.cpu().numpy(), context=state["reference_context"][rows].cpu().numpy())


@torch.no_grad()
def compatibility_summary(model, groups, archive=None, identity=None, *, anchored=False):
    all_rows, metrics = [], []
    snapshots = []
    for split, group in enumerate(groups):
        examples = [matched_compatibility(model, row, diagnostics=True) for row in group]
        data = {k: np.concatenate([x[k] for x in examples]) for k in examples[0]}
        ids = np.stack((data["frame"], data["slot"]), 1)
        if len(np.unique(ids, axis=0)) != len(ids):
            raise ValueError("Repeated evaluation center")
        fixed = tuple(data[k] for k in ("frame", "slot", "second_slot", "ids", "future", "target"))
        if identity is not None and any(not np.array_equal(a, b) for a, b in zip(fixed, identity[split])):
            raise ValueError("Initial and trained registered identities, candidate ordering or physical targets changed")
        snapshots.append(fixed)
        target = torch.from_numpy(data["target"]).double()
        logits = torch.from_numpy(data["anchored_logits" if anchored else "logits"]).double()
        comparisons = {}
        for name in ("logits", "anchored_logits", "physical_prior"):
            values = torch.from_numpy(data[name]).double()
            if name == "physical_prior":
                values = torch.logit(values, eps=1.e-12)
            comparisons[name] = dict(bce=float(F.binary_cross_entropy_with_logits(values, target)),
                                     brier=float((values.sigmoid() - target).square().mean()))
        q = logits.sigmoid()
        verifier = data["calibrated"]
        loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none").mean(1).numpy()
        metrics.append(dict(centers=len(q), crops=len(group), frames=np.unique(data["frame"]).tolist(),
                            bce=float(loss.mean()), brier=float((q-target).square().mean()),
                            predictions=comparisons, mean_abs_correction=float(np.abs(data["correction"]).mean()),
                            mean_q=float(q.mean()), std_q=float(q.std(correction=0)),
                            mean_within_set_std_q=float(q.std(1, correction=0).mean()),
                            target_mean=float(target.mean()), target_std=float(target.std(correction=0)),
                            target_within_set_std=float(target.std(1, correction=0).mean()),
                            unique_template_ids=int(np.unique(data["ids"]).size),
                            positive_calibrated_verifier_fraction=float((verifier > 0).mean()),
                            saturated_calibrated_verifier_fraction=float((verifier >= 1).mean()),
                            frame_bce={int(f): float(loss[data["frame"] == f].mean()) for f in np.unique(data["frame"])}))
        if archive is not None:
            all_rows.append(dict(**data, split=np.full(len(ids), split, np.int8)))
    if archive is not None:
        with archive.open("xb") as stream:
            np.savez_compressed(stream, **{k: np.concatenate([d[k] for d in all_rows]) for k in all_rows[0]})
    return dict(fit=metrics[0], validation=metrics[1]), snapshots


def fit_compatibility(destination, seed, steps, seconds, checkpoint, *, export_pairs=False, anchored=False):
    """Train the existing verifier's deployed per-template logits against measured future surface support."""
    if steps == 0:
        return fit_unified(destination, seed, steps, seconds, checkpoint)
    if destination.exists() or steps < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Use a fresh destination and positive step and time budgets")
    if checkpoint is None:
        reference = _load_reference()
        model = FunctionPreservingATG.from_reference(reference, seed=seed).eval()
        starting_steps, starting_digest = 0, APPEARANCE_SOURCE_SHA
        del reference
    else:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved.get("source_sha256") != APPEARANCE_SOURCE_SHA or saved.get("seed") != seed
                or saved.get("steps") != 0):
            raise ValueError("Compatibility fit requires a zero-update checkpoint from the declared source and seed")
        model = load_model(checkpoint, init_seed=seed).eval()
        starting_steps, starting_digest = int(saved["steps"]), p.digest(checkpoint)
        del saved
    if any(torch.count_nonzero(v) for v in model.expansion.parameters()):
        raise ValueError("Independent retrieval expansions must retain their zero-update coordinates")
    destination.mkdir(parents=True)
    started = time.perf_counter()
    host = p.FrozenHost()
    enroll, _, fit = normal_fit_groups(p.normal_populations()[0])
    enrollment = enroll_support(model, host, enroll, seed)
    groups, coverage = compatibility_crops(model, host, dict(fit), seed)
    before, identity = compatibility_summary(model, groups, destination / "pairs.npz" if export_pairs else None,
                                             anchored=anchored)
    # Preserve retrieval geometry, marginal distances, regional calibration and
    # original verifier readout. The encoder and actual post-retrieval query and keys
    # can learn through the same live response used by that readout at deployment.
    prefixes = ("hierarchy.", "interaction.", "edge_attention.", "role", "template_identity", "template_pool", "bank_projection.",
                "blind_", "query_delta.", "key_delta.", "shortlist.verifier.match.", "shortlist.verifier.output.")
    params = {k: v for k, v in model.named_parameters() if k.startswith(prefixes)}
    for name, v in model.named_parameters():
        v.requires_grad_(name in params)
    physical = model.shortlist.verifier.output.measured
    remaining = [v for v in params.values() if v is not physical]
    opt = torch.optim.Adam([dict(params=[physical], lr=.002), dict(params=remaining, lr=.0001)])
    initial = {k: v.detach().clone() for k,v in params.items()}
    rng = np.random.default_rng([seed, 1850])
    steps_done = 0
    observations = 0
    losses, gradient = [], {}
    train_start = time.perf_counter()
    while steps_done < steps and time.perf_counter()-train_start < seconds:
        for i in rng.permutation(len(groups[0])):
            logits, target = matched_compatibility(model, groups[0][i], anchored=anchored)
            loss = F.binary_cross_entropy_with_logits(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if physical.grad is not None:
                physical.grad[1].zero_()
            nn.utils.clip_grad_norm_(params.values(), 5., error_if_nonfinite=True)
            for name, v in params.items():
                if v.grad is not None:
                    group = name.rsplit(".", 1)[0] if name.startswith("shortlist.") else name.split(".")[0]
                    gradient[group] = max(gradient.get(group, 0.), float(v.grad.norm()))
            opt.step()
            losses.append(float(loss.detach()))
            steps_done += 1
            observations += len(target)
            if steps_done >= steps or time.perf_counter()-train_start >= seconds:
                break
    elapsed = time.perf_counter()-train_start
    updates = {}
    for name, v in params.items():
        group = name.rsplit(".", 1)[0] if name.startswith("shortlist.") else name.split(".")[0]
        updates[group] = updates.get(group, 0.) + float((v.detach() - initial[name]).double().square().sum())
    after, _ = compatibility_summary(model, groups, identity=identity, anchored=anchored)
    objective_name = "anchored-compatibility" if anchored else "normal-compatibility"
    save_unified(model, destination / "model.pt", seed, starting_steps + steps_done, objective=objective_name)
    p.write_json(destination / "fit.json", dict(objective=objective_name, seed=seed, steps=steps_done,
        starting_sha256=starting_digest,
        optimizer_seconds=elapsed, elapsed_seconds=time.perf_counter()-started, observations=observations,
        enrollment_frames=[f for f, _ in enroll], enrollment=enrollment, full_cell_coverage=dict(fit=coverage[0], validation=coverage[1]),
        identical_centers_ordered_templates_and_targets=True, full_scan_native_retrieval_and_context_verified=True,
        before=before, after=after,
        train_bce=losses, group_update_l2={k: math.sqrt(v) for k,v in updates.items()}, max_clipped_gradient=gradient,
        # Those objectives depend only on the absolute physical row.
        parameter_count=sum(v.numel() for v in params.values()) - physical[1].numel(),
        physical_coefficients=physical[0].detach().cpu().tolist(),
        optimizer="Adam", coefficient_learning_rate=.002, backbone_learning_rate=.0001, gradient_clip=5.))


@torch.inference_mode()
def predict_scan(model, scan, output, native_output):
    p.check_inference_path(scan)
    points = np.frombuffer(scan.read_bytes(), dtype="<f4").reshape(-1, 4)
    if not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected finite, nonempty XYZI data")
    ids = np.flatnonzero(np.any(points[:, :3] != 0, axis=1))
    scores = np.zeros(len(points), "<f4")
    logits = np.empty((0, model.classes), np.float32)
    if len(ids):
        observations = p.adapted_observations(p.FrozenHost(), points[ids], ids)
        result = model.predict(observations)
        scores[ids] = result["score"].cpu().numpy()
        logits = result["logits"].cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite prediction")
    if native_output and (native_output.exists() or native_output.resolve() == output.resolve()):
        raise FileExistsError(native_output)
    with output.open("xb") as stream:
        scores.tofile(stream)
    if native_output:
        with native_output.open("xb") as stream:
            np.savez(
                stream,
                slots=ids,
                slot_count=len(points),
                logits=logits,
                semantic=logits.argmax(1),
                score=scores[ids],
            )


def _witness_mlp(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, outputs))


class WitnessPool(nn.Module):
    """All keys and values use observed neighbors and their position relative to the query."""
    def __init__(self, center_dim, edge_dim, width):
        super().__init__()
        self.center = _witness_mlp(center_dim, width, width)
        self.edge = nn.Sequential(nn.Linear(edge_dim, 2 * width), nn.SiLU(),
                                  nn.Linear(2 * width, 2 * width))

    def encode(self, x, edges):
        key, value = self.edge(edges).chunk(2, dim=-1)
        return self.center(x), key, value

    @staticmethod
    def weights(query, key, valid):
        logits = query @ key.transpose(1, 2) / math.sqrt(key.shape[-1])
        # Empty neighborhoods have zero evidence for every mode.
        return logits.masked_fill(~valid[:, None], torch.finfo(logits.dtype).min).softmax(-1) * valid[:, None]


class WitnessPatternHead(nn.Module):
    """An unrestricted categorical distribution over 16 joint witness outcomes."""
    def __init__(self, center_dim, edge_dim, width):
        super().__init__()
        self.pool = WitnessPool(center_dim, edge_dim, width)
        self.readout = _witness_mlp(2 * width + 1, width, 16)

    def forward(self, center, edges, valid):
        h, key, value = self.pool.encode(center, edges)
        weights = self.pool.weights(h[:, None], key, valid)
        count = valid.sum(1, keepdim=True).to(h).log1p()
        return self.readout(torch.cat((h, (weights @ value).squeeze(1), count), -1))


class WitnessPredictor(nn.Module):
    """Templates are latent predictive components. Their parameters do not identify physical surfaces."""
    def __init__(self, kind, appearance_dim, geometry_dim, edge_dim, width, modes=4):
        super().__init__()
        self.kind = kind
        self.appearance_dim = appearance_dim
        self.geometry_dim = geometry_dim
        self.register_buffer("patterns", ((torch.arange(16)[:, None] >> torch.arange(4)) & 1).float())
        center_dim = appearance_dim + geometry_dim
        if kind == "center":
            self.center = nn.Sequential(nn.Linear(center_dim, width), nn.SiLU(),
                                        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 16))
        elif kind == "additive":
            position_dim = edge_dim - center_dim
            self.appearance = WitnessPatternHead(appearance_dim, appearance_dim + position_dim, width)
            self.geometry = WitnessPatternHead(geometry_dim, geometry_dim + position_dim, width)
        elif kind == "joint":
            self.joint = WitnessPatternHead(center_dim, edge_dim, width)
        elif kind in ("template_shared", "template_routed"):
            self.pool = WitnessPool(center_dim, edge_dim, width)
            self.templates = nn.Parameter(torch.randn(modes, width) / math.sqrt(width))
            self.gate = nn.Linear(width, modes)
            self.readout = _witness_mlp(3 * width + 1, width, 4)
        else:
            raise ValueError(f"Unrecognized witness model {kind!r}")

    def zero_residual(self):
        """Initialize physical-baseline corrections without perturbing the latent representations."""
        if self.kind == "joint":
            head = self.joint.readout[-1]
        elif self.kind in ("template_shared", "template_routed"):
            head = self.readout[-1]
        else:
            raise ValueError("Residual comparison requires a joint or template model")
        nn.init.zeros_(head.weight)
        nn.init.zeros_(head.bias)

    def forward(self, a, g, edges, valid, y, mask, swap=False, *, base_logits=None):
        x = torch.cat((a, g), -1)
        if self.kind in ("template_shared", "template_routed"):
            h, key, value = self.pool.encode(x, edges)
            log_gate = self.gate(h).log_softmax(-1)
            gates = log_gate.exp()
            templates = self.templates.expand(len(h), -1, -1)
            query = h[:, None] + templates
            if self.kind == "template_shared":
                # Only the neighbor query is shared. Both variants consume identical
                # template identities, gate weights, values, masks and target-free features.
                query = (query * gates[:, :, None]).sum(1, keepdim=True)
            weights = self.pool.weights(query, key, valid).expand(-1, templates.shape[1], -1)
            if swap:
                weights = weights.roll(1, dims=1)
            count = valid.sum(1).to(h).log1p()[:, None, None].expand(-1, templates.shape[1], -1)
            block = torch.cat((h[:, None].expand_as(templates), weights @ value, templates, count), -1)
            logits = self.readout(block)
            if base_logits is not None:
                logits = logits + base_logits[:, None, :]
            terms = -F.binary_cross_entropy_with_logits(logits, y[:, None].expand_as(logits), reduction="none")
            # Marginalize missing sectors within each component, then marginalize
            # the single shared surface identity once for the complete observation.
            log_joint = log_gate + (terms * mask[:, None]).sum(-1)
            return (-log_joint.logsumexp(1), (gates[:, :, None] * logits.sigmoid()).sum(1),
                    gates, log_joint.softmax(1), weights)
        if self.kind == "center":
            logits = self.center(x)
        elif self.kind == "joint":
            logits = self.joint(x, edges, valid)
        else:
            boundary = self.appearance_dim
            position = edges[:, :, boundary + self.geometry_dim:]
            a_edges = torch.cat((edges[:, :, :boundary], position), -1)
            g_edges = edges[:, :, boundary:]
            logits = self.appearance(a, a_edges, valid) + self.geometry(g, g_edges, valid)
        if base_logits is not None:
            # The independent Bernoulli pattern log probability equals this energy
            # minus a query-wise constant. log_softmax normalizes the corrected joint.
            logits = logits + base_logits @ self.patterns.T
        log_prob = logits.log_softmax(-1)
        consistent = ((self.patterns[None] == y[:, None]) | ~mask[:, None]).all(-1)
        nll = -log_prob.masked_fill(~consistent, -torch.inf).logsumexp(-1)
        return nll, log_prob.exp() @ self.patterns, None, None, None


def _witness_matched_widths(dims, kinds, template_width):
    def size(kind, width):
        return sum(p.numel() for p in WitnessPredictor(kind, *dims, width).parameters())
    target = size("template_routed", template_width)
    out = {}
    for kind in kinds:
        if kind.startswith("template"):
            width = template_width
        else:
            low, high = 1, template_width
            while size(kind, high) < target:
                high *= 2
            while high - low > 1:
                middle = (high + low) // 2
                if size(kind, middle) < target:
                    low = middle
                else:
                    high = middle
            width = min((low, high), key=lambda w: abs(size(kind, w) - target))
        out[kind] = dict(width=width, parameters=size(kind, width))
    return out


def fit_witness_residual(data, fit, test, frames, base_logits, near_boundary, destination, *,
                         seeds=(206, 207, 208), exposures=(240, 960), batch=128, num_threads=2):
    """Fit paired residuals above the fixed first-scan persistence probability on the same centers."""

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    base = torch.as_tensor(base_logits, dtype=torch.float32)
    boundary = torch.as_tensor(near_boundary, dtype=torch.bool)
    if base.shape != data[-1].shape or boundary.shape != base.shape or not base.isfinite().all():
        raise ValueError("Physical logits and first-scan boundary flags must align with all four target sectors")
    if (len(exposures) != 2 or not 0 < exposures[0] < exposures[1] or not len(fit) or not len(test)
            or not data[-1][fit].any(1).all() or not data[-1][test].any()
            or np.intersect1d(frames[fit], frames[test]).size):
        raise ValueError("Residual fit requires measured outcomes, disjoint frames and increasing exposures")
    kinds = ("joint", "template_shared", "template_routed")
    dims = tuple(x.shape[-1] for x in data[:3])
    frame_ids, inverse = np.unique(frames[test], return_inverse=True)
    report = dict(frame_ids=frame_ids.tolist(), frame_columns=["queries", "sectors", "nll_sum", "brier_sum",
                  "boundary_sectors", "boundary_brier_sum"], fit_queries=len(fit), test_queries=len(test),
                  batch=batch, exposures=list(exposures), seeds=list(seeds), threads=num_threads,
                  optimizer="AdamW", lr=.002, weight_decay=.0001, runs=[])

    @torch.inference_mode()
    def evaluate(model=None, *, swap=False, verify=False, anchored=True):
        totals = np.zeros((len(frame_ids), 6))
        error = np.zeros(2)
        for start in range(0, len(test), 512):
            ix = test[start:start + 512]
            inputs = [x[ix] for x in data]
            y, mask = inputs[-2:]
            b = base[ix].double()
            nll = (F.binary_cross_entropy_with_logits(b, y.double(), reduction="none") * mask).sum(1)
            prob = b.sigmoid()
            if model is not None:
                fitted_nll, fitted_prob = model(*inputs, base_logits=base[ix] if anchored else None, swap=swap)[:2]
                if verify:
                    error = np.maximum(error, [(fitted_prob - prob).abs().max().item(), (fitted_nll - nll).abs().max().item()])
                nll, prob = fitted_nll.double(), fitted_prob.double()
            subset = mask & boundary[ix]
            brier = (prob - y).square()
            values = torch.stack((torch.ones_like(nll), mask.sum(1), nll * mask.any(1),
                                  (brier * mask).sum(1), subset.sum(1), (brier * subset).sum(1)), 1)
            np.add.at(totals, inverse[start:start + len(ix)], values.numpy())
        if verify and (error[0] > 2.e-6 or error[1] > 2.e-5):
            raise ValueError(f"Initial physical-baseline predictions diverged: {error.tolist()}")
        _, sectors, nll, brier, ambiguous, conditional = totals.sum(0)
        result = dict(nll=nll / sectors, brier=brier / sectors, sectors=int(sectors),
                      boundary_brier=conditional / ambiguous if ambiguous else None,
                      boundary_sectors=int(ambiguous), frame_totals=totals.tolist())
        if verify:
            result["max_absolute_initial_error"] = dict(prob=error[0], joint_nll=error[1])
        return result

    threads = torch.get_num_threads()
    started = time.perf_counter()
    torch.set_num_threads(num_threads)
    try:
        with torch.random.fork_rng(devices=[]):
            specs = report["specs"] = _witness_matched_widths(dims, kinds, 24)
            report["physical"] = evaluate()
            for seed in seeds:
                rng = np.random.default_rng(seed)
                count = exposures[-1] * batch
                order = np.concatenate([rng.permutation(fit) for _ in range(math.ceil(count / len(fit)))])[:count]
                run = dict(seed=seed, distinct_fit_queries=len(np.unique(order)), training_sectors=int(data[-1][order].sum()), models={})
                for name in (*kinds, "joint_unanchored"):
                    anchored = name != "joint_unanchored"
                    kind = name if anchored else "joint"
                    torch.random.default_generator.manual_seed(seed)
                    model = WitnessPredictor(kind, *dims, specs[kind]["width"])
                    record = run["models"][name] = {}
                    if anchored:
                        model.zero_residual()
                        record["initial"] = evaluate(model, verify=True)["max_absolute_initial_error"]
                    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
                    for step, ix in enumerate(order.reshape(-1, batch), 1):
                        inputs = [x[ix] for x in data]
                        optimizer.zero_grad(set_to_none=True)
                        loss = model(*inputs, base_logits=base[ix] if anchored else None)[0].sum() / inputs[-1].sum()
                        loss.backward()
                        optimizer.step()
                        if step in exposures:
                            record[str(step)] = evaluate(model, anchored=anchored)
                            if kind == "template_routed":
                                run["models"].setdefault("template_routed_swap", {})[str(step)] = evaluate(model, swap=True)
                report["runs"].append(run)
    finally:
        torch.set_num_threads(threads)
    report["seconds"] = time.perf_counter() - started
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    with destination.open("x", encoding="utf-8") as output:
        output.write(serialized)
    return report


def run_witness_models(dataset_path, result_path, *, seeds=(206, 207, 208), steps=960, batch=128,
                       template_width=24, num_threads=2, short_steps=None):
    """Fit three paired CPU replicates and save compact outcomes. All model choices precede evaluation."""
    if not seeds or len(set(seeds)) != len(seeds) or min(steps, batch, template_width, num_threads) < 1:
        raise ValueError("Witness model seeds must be distinct, and budgets must be positive")
    short_steps = min(240, steps // 4) if short_steps is None else short_steps
    if not 0 <= short_steps < steps:
        raise ValueError("The short fit must precede the primary fit")
    if Path(result_path).exists():
        raise FileExistsError(f"Witness model output already exists: {result_path}")
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        with torch.random.fork_rng(devices=[]):
            return _fit_witness_models(dataset_path, result_path, seeds, steps, batch, template_width, short_steps)
    finally:
        torch.set_num_threads(previous_threads)


def _fit_witness_models(dataset_path, result_path, seeds, steps, batch, template_width, short_steps):
    import witness

    start = time.perf_counter()
    data, fit, test, frames = witness.model_inputs(dataset_path)
    dims = (data[0].shape[-1], data[1].shape[-1], data[2].shape[-1])
    kinds = ("center", "additive", "joint", "template_shared", "template_routed")
    specs = _witness_matched_widths(dims, kinds, template_width)
    sparse_cut = data[3].shape[1] // 2
    result = dict(objective="masked joint log likelihood per measured sector (natural logarithms)",
                  frame_columns=["queries", "witnessed_queries", "sectors", "nll_sum", "brier_sum",
                                 "entropy_sum", "predicted_positive_sum", "positive_sum", "mean_marginal_entropy_sum"],
                  frame_ids=np.unique(frames[test]).tolist(), specs=specs, seeds=list(seeds),
                  fit_queries=len(fit), test_queries=len(test), sparse_neighbor_cutoff=sparse_cut,
                  steps=steps, short_steps=short_steps, batch=batch, neighbor_slots=data[3].shape[1], optimizer="AdamW", lr=.002, weight_decay=.0001,
                  template_count=4, template_width=template_width, num_threads=torch.get_num_threads(), runs=[])
    for seed in seeds:
        rng = np.random.default_rng(seed)
        exposure = steps * batch
        batches = np.concatenate([rng.permutation(fit) for _ in range(math.ceil(exposure / len(fit)))])[:exposure].reshape(steps, batch)
        row = dict(seed=seed, distinct_fit_queries=len(np.unique(batches)),
                   total_training_sectors=int(data[-1].sum(1)[batches.flatten()].sum()), models={})
        for kind in kinds:
            torch.random.default_generator.manual_seed(seed)
            model = WitnessPredictor(kind, *dims, specs[kind]["width"])
            optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
            model.train()
            fit_start = time.perf_counter()
            training_window = min(30, steps)
            first_nll = last_nll = 0.
            first_bits = last_bits = 0
            screen_seconds = 0.
            short_metrics = None
            for step, ix in enumerate(batches, start=1):
                inputs = [x[ix] for x in data]
                nll = model(*inputs)[0]
                loss = nll.sum() / inputs[-1].sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step <= training_window or step > steps - training_window:
                    raw_nll, observed_bits = float(nll.detach().sum()), int(inputs[-1].sum())
                    if step <= training_window:
                        first_nll += raw_nll
                        first_bits += observed_bits
                    if step > steps - training_window:
                        last_nll += raw_nll
                        last_bits += observed_bits
                if step == short_steps:
                    screen_start = time.perf_counter()
                    model.eval()
                    early = witness.predict_rows(model, data, test)
                    measured = data[-1][test].numpy()
                    n_measured = int(measured.sum())
                    early_nll = early["nll"][measured.any(1)].sum()
                    early_brier = (((early["prob"].astype(np.float64) - data[-2][test].numpy()) ** 2) * measured).sum()
                    short_metrics = dict(steps=step, nll=float(early_nll / n_measured),
                                         brier=float(early_brier / n_measured), measured_sectors=n_measured)
                    model.train()
                    screen_seconds = time.perf_counter() - screen_start
            fit_seconds = time.perf_counter() - fit_start - screen_seconds
            model.eval()
            held = witness.predict_rows(model, data, test)
            if kind == "center":
                train_p = witness.predict_rows(model, data, fit)["prob"]
                cutoff = float(np.quantile(witness.marginal_entropy(train_p).mean(1), .75))
                ambiguous = witness.marginal_entropy(held["prob"]).mean(1) >= cutoff
                row["fit_center_entropy_q75"] = cutoff
            record = witness.prediction_summary(held, data, test, frames, sparse_cut, ambiguous)
            if kind != "center":
                record["context_availability"] = witness.context_availability(model, data, test)
            record.update(fit_seconds=fit_seconds, short_evaluation_seconds=screen_seconds, short_evaluation=short_metrics,
                          training_window_steps=training_window, first_window_fit_nll=first_nll / first_bits,
                          last_window_fit_nll=last_nll / last_bits)
            row["models"][kind] = record
            if kind == "template_routed":
                swapped = witness.predict_rows(model, data, test, swap=True)
                row["models"]["template_routed_swap"] = witness.prediction_summary(swapped, data, test, frames, sparse_cut, ambiguous)
        result["runs"].append(row)
    with np.load(dataset_path, allow_pickle=False) as source:
        result["physical_controls"] = witness.witness_controls({k: source[k] for k in source.files})
    result["seconds"] = time.perf_counter() - start
    destination = Path(result_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with destination.open("x", encoding="utf-8") as output:
        output.write(serialized)
    return result


def fit_tail_semantic_control(design, target):
    """Fit shared slopes for absolute class agreement and an observed normal-class mixture."""
    from scipy.optimize import minimize
    from scipy.special import expit

    # Each template proposes a class distribution learned on separate enrollment
    # frames. The measured class selects that distribution's probability target.
    # Normalizing the four sigmoid supports gives mixture weights for the actual class.
    n, k, dim = design.shape
    x = design.reshape(-1, dim).astype(np.float64)
    t = target.astype(np.float64)
    def objective(theta):
        z = (x @ theta).reshape(n, k)
        q = expit(z).clip(1.e-15, 1-1.e-15)
        supported = (q*t).sum(1, keepdims=True)
        total = q.sum(1, keepdims=True)
        absolute = (np.logaddexp(0., z) - t*z).mean()
        mixture = -np.log(supported/total).mean()
        delta = (q-t)/k + q*(1-q)*(1/total - t/supported)
        gradient = x.T @ delta.reshape(-1)/n
        gradient[1:] += .002*theta[1:]
        return absolute + mixture + .001 * (theta[1:] @ theta[1:]), gradient
    result = minimize(objective, np.zeros(dim), jac=True, method="L-BFGS-B",
                      options=dict(maxiter=200, ftol=1.e-12, gtol=1.e-7))
    if not result.success:
        raise ValueError(f"Semantic control optimization failed: {result.message}")
    return result.x


class ProfileControl(nn.Module):
    """Predict each production target with or without the retrieved key, at equal capacity."""
    def __init__(self, inputs, key_size):
        super().__init__()
        self.observed = nn.Linear(inputs, key_size)
        self.response = nn.Sequential(nn.SiLU(), nn.Linear(key_size, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, obs, keys, keyed):
        h = self.observed(obs)
        return self.response(h + keys if keyed else h).squeeze(-1)


def fit_profile_control(obs, keys, target, batches, seed, *, keyed):
    torch.manual_seed(seed)
    model = ProfileControl(obs.shape[-1], keys.shape[-1])
    nn.init.zeros_(model.response[-1].weight)
    nn.init.zeros_(model.response[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for rows in batches:
        pred = model(obs[rows], keys[rows], keyed)
        loss = F.binary_cross_entropy_with_logits(pred, target[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


class WitnessVerifier(nn.Module):
    """Read the same four metric distances, aggregate learned response vectors, predict actual target data."""
    def __init__(self, input_size, key_size, classes, keyed, physical):
        super().__init__()
        self.keyed, self.physical = keyed, physical
        self.query = nn.Linear(input_size, key_size)
        self.metric = nn.Linear(1, key_size)
        self.response = nn.Sequential(nn.SiLU(), nn.Linear(key_size, 32), nn.SiLU())
        self.attention = nn.Linear(32, 1)
        self.read = nn.Sequential(nn.Linear(key_size + 64, 32), nn.SiLU())
        self.out = nn.Linear(32, 12 + classes)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, obs, distance, keys, moments, base, semantic):
        q = self.query(obs)
        pair = q[:, None] + self.metric(distance.unsqueeze(-1))
        u = self.response(pair + keys if self.keyed else pair)
        weights = self.attention(u).softmax(1)
        h = self.read(torch.cat((q, u.mean(1), (weights*u).sum(1)), 1))
        out = self.out(h)
        # The generic model can read the same two physical moments in obs; its basis is learned.
        basis = moments if self.physical else h[:, :8].reshape(-1, 4, 2)
        sector = base + out[:, :4] + (out[:, 4:12].reshape(-1, 4, 2) * basis).sum(-1)
        return sector, semantic + out[:, 12:]


def fit_witness_verifier(data, batches, seed, *, keyed, physical):
    """Fit a common response network to measured geometry and mapped normal categories."""
    torch.manual_seed(seed)
    model = WitnessVerifier(data[0].shape[1], data[2].shape[-1], data[5].shape[1], keyed, physical)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    for rows in batches:
        sector, semantic = model(*(v[rows] for v in data[:6]))
        y, mask, label = (v[rows] for v in data[6:])
        loss = F.binary_cross_entropy_with_logits(sector[mask], y[mask])
        if (label >= 0).any():
            loss = loss + F.cross_entropy(semantic, label, ignore_index=-1)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval()


class SectorPredictor(nn.Module):
    """Cumulative first-scan features with an unrestricted distribution on all sixteen sector patterns."""
    def __init__(self, stage, center_dim, edge_dim, width):
        super().__init__()
        self.stage = stage
        self.register_buffer("patterns", ((torch.arange(16)[:, None] >> torch.arange(4)) & 1).float())
        self.center = _witness_mlp(center_dim, width, width)
        readout_dim = center_dim + width
        if stage >= 2:
            self.edge = _witness_mlp(edge_dim, width, 2 * width)
            readout_dim += width
        if stage >= 4:
            self.templates = nn.Parameter(torch.randn(4, width) / math.sqrt(width))
            self.gate = nn.Linear(width, 4)
            readout_dim += width
        self.readout = _witness_mlp(readout_dim, width, 16)
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, center, edges, valid, base, *, swap=False):
        # Raw count indicators and, from M1 onward, ordered continuous measurements
        # have a direct route to the readout at every stage.
        h = self.center(center)
        state = torch.cat((center, h), 1)
        if self.stage < 2:
            return (self.readout(state) + base @ self.patterns.T).log_softmax(-1)
        key, value = self.edge(edges).chunk(2, dim=-1)
        query = h[:, None]
        if self.stage >= 4:
            gate = self.gate(h).log_softmax(1)
            template = self.templates.expand(len(h), -1, -1)
            query = query + template
            if self.stage == 4:
                query = (gate.exp()[:, :, None] * query).sum(1, keepdim=True)
        weights = WitnessPool.weights(query, key, valid)
        if self.stage >= 4:
            weights = weights.expand(-1, 4, -1)
            if swap:
                weights = weights.roll(1, 1)
            features = torch.cat((state[:, None].expand(-1, 4, -1), weights @ value, template), -1)
            modes = (self.readout(features) + (base @ self.patterns.T)[:, None]).log_softmax(-1)
            return (gate[:, :, None] + modes).logsumexp(1)
        features = torch.cat((state, (weights @ value).squeeze(1)), -1)
        return (self.readout(features) + base @ self.patterns.T).log_softmax(-1)


def _sector_inputs(arrays):
    import witness

    normalized, fit, test, frames = witness.model_inputs(arrays)
    a, g, edges, valid, y, mask = normalized
    raw = witness.sector_features(arrays)
    n, k = raw["n"], raw["k"]
    fit_mask = np.zeros(len(n), bool)
    fit_mask[fit] = True
    cells = n * (n + 1) // 2 + k
    count, unseen, frequency, fallback = witness.count_probabilities(n, k, y.numpy().astype(bool), mask.numpy(), fit_mask)
    state, boundary = witness._witness_neighbor_state(n, k)
    coarse, _ = witness._witness_event_rates(fit_mask, y.numpy().astype(bool), mask.numpy(), state, 3)

    counts = torch.cat((F.one_hot(torch.from_numpy(cells), 15).flatten(1).float(),
                        torch.from_numpy(np.column_stack((n, k))).float() / 4), 1)
    rank = np.arange(4) < n[:, :, None]
    distance = raw["distance"]
    d_fit = distance[fit][rank[fit]]
    scale = d_fit.std(dtype=np.float64) if len(d_fit) else 0.
    mean = d_fit.mean(dtype=np.float64) if len(d_fit) else 0.
    measured = np.where(rank, (distance - mean) / (scale if scale > 1.e-6 else 1.), 0.).astype(np.float32)
    continuous = torch.cat((counts, torch.from_numpy(measured).flatten(1), torch.from_numpy(rank).flatten(1),
                            torch.from_numpy(raw["source_sufficient"])), 1)
    geometry = torch.cat((continuous, g), 1)
    joint = torch.cat((geometry, a), 1)
    sector = torch.eye(4).repeat_interleave(4, dim=0).expand(len(n), -1, -1)
    physical_edge = torch.cat((edges[:, :, a.shape[1]:], sector), -1)
    joint_edge = torch.cat((physical_edge, edges[:, :, :a.shape[1]]), -1)
    designs = [(counts, None), (continuous, None), (geometry, physical_edge)] + [(joint, joint_edge)] * 3
    base = torch.from_numpy((np.log(count) - np.log1p(-count)).astype(np.float32))
    info = dict(count_probability=frequency.tolist(), unseen_fallback=fallback.tolist(),
                held_unseen_sectors=int((unseen[test] & mask[test].numpy()).sum()))
    return designs, valid, y, mask, base, fit, test, frames, cells, boundary, count, coarse, info, n, k


def _sector_model_sizes(designs, template_width):
    def parameters(stage, width):
        center, edge = designs[stage]
        model = SectorPredictor(stage, center.shape[1], edge.shape[-1] if edge is not None else 0, width)
        return sum(p.numel() for p in model.parameters())
    target = parameters(5, template_width)
    specs = []
    for stage in range(6):
        lo, hi = 1, template_width
        while parameters(stage, hi) < target:
            hi *= 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if parameters(stage, mid) < target:
                lo = mid
            else:
                hi = mid
        width = min((lo, hi), key=lambda w: abs(parameters(stage, w) - target))
        specs.append(dict(width=width, parameters=parameters(stage, width)))
    return specs


def _sector_nll(log_prob, consistent):
    return -log_prob.masked_fill(~consistent, -torch.inf).logsumexp(1)


def _sector_summary(prob, nll, y, mask, cell, frame_group, boundary):
    """Marginal Brier = within-cell centered Brier + squared error of cell means, weighted by measured sectors."""
    boundary = boundary & mask
    sq_error = (prob - y) ** 2
    values = np.column_stack((np.ones(len(y)), mask.sum(1), nll * mask.any(1),
                              (sq_error * mask).sum(1), boundary.sum(1), (sq_error * boundary).sum(1)))
    by_frame = np.zeros((frame_group.max() + 1, 6))
    np.add.at(by_frame, frame_group, values)
    selected = cell[mask]
    frequency = np.bincount(selected, minlength=60)
    prob_sum = np.bincount(selected, weights=prob[mask], minlength=60)
    positive = np.bincount(selected, weights=y[mask], minlength=60)
    brier_sum = np.bincount(selected, weights=sq_error[mask], minlength=60)
    calibration = (prob_sum - positive) ** 2 / frequency.clip(min=1)
    within = brier_sum - calibration
    _, sectors, nll_sum, bs, nb, boundary_sum = by_frame.sum(0)
    return dict(nll=nll_sum / sectors, brier=bs / sectors, boundary_brier=boundary_sum / nb if nb else None,
                within_brier=within.sum() / sectors, cell_mean_bias_squared=calibration.sum() / sectors,
                frame_totals=by_frame.tolist(),
                cell_totals=np.column_stack((frequency, positive, prob_sum, brier_sum, within, calibration)).tolist())


def fit_witness_ladder(arrays, destination, *, seeds=(206, 207, 208), exposures=(240, 960), batch=128,
                       num_threads=2, template_width=24):
    """Fit M0–M5 on one paired sequence of updates. The first exposure is the primary comparison."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    if len(exposures) != 2 or not 0 < exposures[0] < exposures[1] or min(batch, num_threads, template_width) < 1:
        raise ValueError("The witness ladder needs increasing exposures and positive training budgets")
    start = time.perf_counter()
    threads = torch.get_num_threads()
    torch.set_num_threads(num_threads)
    try:
        with torch.random.fork_rng(devices=[]):
            results = _fit_sector_models(arrays, seeds, exposures, batch, template_width)
    finally:
        torch.set_num_threads(threads)
    results["seconds"] = time.perf_counter() - start
    results["num_threads"] = num_threads
    destination.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(results, allow_nan=False, separators=(",", ":")) + "\n"
    with destination.open("x", encoding="utf-8") as handle:
        handle.write(serialized)
    return results


def _fit_sector_models(arrays, seeds, exposures, batch, template_width):
    import witness

    designs, valid, y, mask, base, fit, test, frames, states, boundary, count, coarse, info, n, k = _sector_inputs(arrays)
    frame_ids, frame_group = np.unique(arrays.get("second_frame", frames)[test], return_inverse=True)
    cells = 4 * states[test] + np.arange(4)
    held_y, held_mask = y[test].double().numpy(), mask[test].numpy()
    query, donor = witness.matched_sector_donors(arrays, test, n, k)
    if (not np.array_equal(np.sort(query), np.sort(donor)) or len(np.unique(query)) != len(query)
            or not np.array_equal(states[test[query]], states[test[donor]])):
        raise ValueError("Donors must permute matched held centers within their four count cells")
    patterns = ((torch.arange(16)[:, None] >> torch.arange(4)) & 1).float()
    consistent = ((patterns == y[:, None]) | ~mask[:, None]).all(2)
    specs = _sector_model_sizes(designs, template_width)
    def summarize(prob, nll):
        return _sector_summary(prob, nll, held_y, held_mask, cells, frame_group, boundary[test])
    def independent(prob):
        held = prob[test]
        expected_nll = (-np.where(held_y, np.log(held), np.log1p(-held)) * held_mask).sum(1)
        return summarize(held, expected_nll), expected_nll
    physical, baseline_nll = independent(count)
    methods = ["M0", "M1", "M2", "M3", "M4", "M5"]
    result = dict(specs=dict(zip(methods, specs)), primary=exposures[0], sensitivity=exposures[1],
                  batch=batch, seeds=list(seeds), optimizer="AdamW", lr=.002, weight_decay=.0001,
                  train_queries=len(fit), held_queries=len(test), held_sectors=int(held_mask.sum()),
                  boundary_sectors=int((held_mask & boundary[test]).sum()), frames=frame_ids.tolist(),
                  frame_columns=["queries", "sectors", "joint_nll_sum", "brier_sum", "boundary_sectors", "boundary_brier_sum"],
                  cell_index="4 * (n * (n + 1) / 2 + k) + quadrant (0..3)",
                  cell_columns=["sectors", "positives", "prob_sum", "brier_sum", "within_sum", "squared_mean_bias_sum"],
                  fit_count_table=info, count_control=physical, coarse_control=independent(coarse)[0], runs=[],
                  source_frames=np.unique(frames[test]).tolist(),
                  donor_match=dict(rows=len(query), total_rows=len(test), sectors=int(held_mask[query].sum()),
                                   total_sectors=int(held_mask.sum()), exposure=exposures[0]),
                  difference_frame_columns=["joint_nll_sum", "brier_sum", "boundary_brier_sum"],
                  difference_cell_columns=["brier_sum", "within_sum", "squared_mean_bias_sum"])
    for seed in seeds:
        generator = np.random.default_rng(seed)
        exposure = exposures[-1] * batch
        order = np.concatenate([generator.permutation(fit) for _ in range(math.ceil(exposure / len(fit)))])[:exposure]
        run = dict(seed=seed, distinct_fit_queries=len(np.unique(order)), training_sectors=int(mask[order].sum()), models={})
        for stage, name in enumerate(methods):
            center, edges = designs[stage]
            torch.random.default_generator.manual_seed(seed)
            model = SectorPredictor(stage, center.shape[1], edges.shape[-1] if edges is not None else 0, specs[stage]["width"])
            def forward(ix, swap=False):
                return model(center[ix], edges[ix] if edges is not None else None, valid[ix], base[ix], swap=swap)
            @torch.inference_mode()
            def held_prediction(swap=False, input_rows=test, target_rows=test):
                pred, nll = [], []
                for i in range(0, len(input_rows), 512):
                    ix = input_rows[i:i + 512]
                    logp = forward(ix, swap)
                    pred.append((logp.exp() @ patterns).double().numpy())
                    nll.append(_sector_nll(logp, consistent[target_rows[i:i + 512]]).double().numpy())
                return np.concatenate(pred), np.concatenate(nll)
            initial_prob, initial_nll = held_prediction()
            error = dict(prob=float(np.max(np.abs(initial_prob - count[test]))),
                         nll=float(np.max(np.abs(initial_nll - baseline_nll))))
            if error["prob"] > 2.e-6 or error["nll"] > 2.e-5:
                raise ValueError(f"{name} initial predictive distribution differs from physical reference: {error}")
            record = run["models"][name] = {"initial_max_error": error}
            optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.0001)
            for step, ix in enumerate(order.reshape(-1, batch), 1):
                optim.zero_grad(set_to_none=True)
                loss = _sector_nll(forward(ix), consistent[ix]).sum() / mask[ix].sum()
                loss.backward()
                optim.step()
                if step in exposures:
                    prob, nll = held_prediction()
                    record[str(step)] = summarize(prob, nll)
                    if step == exposures[0] and stage in (1, 5) and len(query):
                        # Targets and their missingness stay at the recipient. Donors
                        # replace all features beyond the identical source-count vector.
                        dq, dn = held_prediction(input_rows=test[donor], target_rows=test[query])
                        observed = held_mask[query]
                        measured = observed.any(1)
                        matched = dict(original_nll=nll[query][measured].sum() / observed.sum(), donor_nll=dn[measured].sum() / observed.sum(),
                                       original_brier=np.square(prob[query] - held_y[query])[observed].mean(),
                                       donor_brier=np.square(dq - held_y[query])[observed].mean())
                        matched["donor_minus_original_nll"] = matched["donor_nll"] - matched["original_nll"]
                        matched["donor_minus_original_brier"] = matched["donor_brier"] - matched["original_brier"]
                        record[str(step)]["conditional_donor"] = matched
                    if stage == 5:
                        run["models"].setdefault("M5_swap", {})[str(step)] = summarize(*held_prediction(swap=True))
        run["differences"] = {}
        for step in map(str, exposures):
            prev = physical
            differences = run["differences"][step] = {}
            for name in (*methods, "M5_swap"):
                curr = run["models"][name][step]
                f = np.subtract(curr["frame_totals"], prev["frame_totals"])
                c = np.subtract(curr["cell_totals"], prev["cell_totals"])
                differences[name] = dict(nll=curr["nll"] - prev["nll"], brier=curr["brier"] - prev["brier"],
                                         frame_sums=f[:, [2, 3, 5]].tolist(), cell_sums=c[:, 3:].tolist())
                prev = curr
        result["runs"].append(run)
    result["physical_margin_control"] = witness.distance_margin_control(arrays)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser(
        "train", help="Fit a detector on real STU inliers"
    )
    train.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/candidate")
    train.add_argument("--method", choices=("unified",), default="unified", help=argparse.SUPPRESS)
    train.add_argument("--steps", type=int, help="Use 0 to export the initialization; default 80 for relation, 65536 otherwise")
    train.add_argument("--seconds", type=float, default=1800)
    train.add_argument("--checkpoint", type=Path, help="Continue from a unified initial.pt or model.pt")
    train.add_argument("--seed", type=int, default=SEED)
    train.add_argument("--objective", choices=("semantic-law", "semantic-point", "ray-support", "registered", "registered-joint", "patch-joint", "metric", "gap-metric", "norm-metric", "bounded-metric", "semantic-reliability", "region-reliability", "explain", "normal-field", "pooled", "joint", "relation", "compatibility", "anchored-compatibility", "inherited"),
                       help="Fit physical compatibility by default; continue older trained checkpoints with their inherited objective")
    train.add_argument("--unconditional-joint-support",action="store_true",
                       help="Use the whole normal bank for absolute support with registered explanation selection")
    train.add_argument("--field-optimizer", choices=("sgd", "adam"),
                       help="Optimizer for independent joint fitting; resume the stored optimizer by default")
    train.add_argument("--peer-mark",choices=("physical","joint"),
                       help="Supervise the independent field score with a full-scan peer mixture cost")
    train.add_argument("--direct-summaries",action="store_true",help="Train direct A/G summary tokens with live joint template keys")
    train.add_argument("--compact-native",action="store_true",help="Initialize the 48-coordinate A map by native cosine energy on the pooled enrollment")
    train.add_argument("--pooled-medoids",action="store_true",help="Enroll shared representative normal identities and pooled member profiles")
    train.add_argument("--appearance-kernel", action="store_true",
                       help="Learn the appearance coordinate from normal cross-frame pairs before enrollment")
    train.add_argument("--export-pairs", action="store_true", help="Export aligned verifier inputs for fitted controls")
    train.add_argument("--cohort", type=Path, default=p.ROOT/"assets/runs/normal-tail/cohort.npz",
                       help="Full-scan normal relation observations for the relation objective")
    train.add_argument("--sampling", choices=("ordinary","mixed"),
                       help="Pure probability sample or half probability/half difficult normal queries for relation training")
    train.add_argument("--relation-mode", choices=(*RESPONSE_MODES, INTRINSIC),
                       help="Constrain common response, centered contrast or both template routing distributions")
    train.add_argument("--draw-seed", type=int, help="Relation minibatch stream, independent of the checkpoint seed")
    score = commands.add_parser("evaluate", help="Evaluate on fixed Dev-192 with sampled normal calibration")
    score.add_argument("destination", nargs="?", type=Path, default=p.ROOT / "assets/runs/evaluation")
    score.add_argument("--parent", type=Path, help="Completed parent evaluation for paired comparisons")
    predict = commands.add_parser("predict", help="Write little-endian float32 scores in original slot order")
    predict.add_argument("scan", type=Path)
    predict.add_argument("output", type=Path)
    predict.add_argument("--native-output", type=Path)
    for command in (score, predict):
        command.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    study = commands.add_parser("witness", help="Compare normal surface predictors on held-out revisits")
    study.add_argument("destination", type=Path, help="Fresh directory for observations and predictive results")
    study.add_argument("--observations", type=Path, help="Reuse an explicitly supplied witness observation archive")
    comparison = study.add_mutually_exclusive_group()
    comparison.add_argument("--ladder-from", type=Path, help="Compare cumulative sector models on confirmation frames using the original fit rows")
    comparison.add_argument("--residual-from", type=Path, help="Fit corrections to measured geometry using the original study's fit rows")
    args = parser.parse_args()
    p.configure_runtime()
    if args.command == "witness":
        import witness

        args.destination.mkdir(parents=True, exist_ok=False)
        observations = args.observations
        if observations is None:
            observations = args.destination / "observations.npz"
            witness.collect_witness_observations(observations, fresh_holdout=args.residual_from is not None,
                                                 confirmation=args.ladder_from is not None)
        output = args.destination / "result.json"
        if args.ladder_from is not None:
            fit_witness_ladder(witness.confirmation_inputs(args.ladder_from, observations), output)
        elif args.residual_from is None:
            run_witness_models(observations, output)
        else:
            inputs = witness.residual_inputs(args.residual_from, observations)
            fit_witness_residual(*inputs, output)
            counts = witness.count_persistence(args.residual_from, observations)
            with (args.destination / "counts.json").open("x", encoding="utf-8") as stream:
                json.dump(counts, stream, indent=2, allow_nan=False)
                stream.write("\n")
    elif args.command == "train":
        objective = args.objective
        if args.relation_mode is not None or args.draw_seed is not None:
            if objective not in (None, "relation"):
                parser.error("--relation-mode and --draw-seed apply to --objective relation")
            objective = "relation"
        if objective is None and args.checkpoint is not None:
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            if saved.get("objective") in (*FIELD_OBJECTIVES,"registered","ray-support","semantic-law","semantic-point"):
                objective = saved["objective"]
            elif saved.get("objective") in ("normal-relation", "relation-initial"):
                objective = "relation"
            elif saved.get("steps", 0) > 0 and saved.get("objective") not in ("normal-compatibility", "anchored-compatibility"):
                objective = "inherited"
            del saved
        if args.compact_native:
            args.pooled_medoids = True
        if args.pooled_medoids:
            if args.checkpoint is not None or objective not in (None,"normal-field"):
                parser.error("--pooled-medoids requires fresh normal-field enrollment")
            objective = "normal-field"
        if args.appearance_kernel:
            if args.checkpoint is not None or objective not in (None,"normal-field"):
                parser.error("--appearance-kernel requires fresh normal-field enrollment")
            objective = "normal-field"
        if args.unconditional_joint_support and objective!="registered":
            parser.error("--unconditional-joint-support requires a registered selector")
        if args.peer_mark is not None and objective!="normal-field":
            parser.error("--peer-mark requires normal-field training")
        if args.field_optimizer is not None and objective not in ("normal-field","registered-joint","patch-joint"):
            parser.error("--field-optimizer requires independent or registered joint fitting")
        if args.direct_summaries and objective not in FIELD_OBJECTIVES:
            parser.error("--direct-summaries requires a field training objective")
        if args.steps is None:
            args.steps = 3072 if objective=="ray-support" else 512 if objective in ("registered","semantic-law","semantic-point") else 48 if objective in FIELD_OBJECTIVES else (80 if objective == "relation" else 65536)
        if objective in FIELD_OBJECTIVES:
            parent = args.checkpoint or (None if objective=="normal-field" else DEFAULT_CHECKPOINT if objective in ("bounded-metric","semantic-reliability","region-reliability") else p.ROOT/"assets/runs/intrinsic-migrated/initial.pt")
            fit_joint(args.destination,parent,args.steps,args.seed,objective,args.seconds,appearance_kernel=args.appearance_kernel,
                      field_optimizer=args.field_optimizer,pooled_medoids=args.pooled_medoids,compact_native=args.compact_native,peer_mark=args.peer_mark,direct_summaries=args.direct_summaries)
        elif objective in ("semantic-law","semantic-point"):
            fit_semantic_law(args.destination,args.checkpoint or DEFAULT_CHECKPOINT,args.steps,args.seed,args.seconds,
                             point=objective=="semantic-point")
        elif objective == "ray-support":
            fit_ray_field(args.destination,args.checkpoint or DEFAULT_CHECKPOINT,args.steps,args.seed,args.seconds)
        elif objective == "registered":
            fit_registered(args.destination,args.checkpoint or DEFAULT_CHECKPOINT,args.steps,args.seconds,args.seed,
                           unconditional_support=args.unconditional_joint_support)
        elif objective == "relation":
            checkpoint = args.checkpoint or p.ROOT/"assets/runs/compatibility-anchored/model.pt"
            fit_relation(args.destination, checkpoint, args.cohort, args.steps, args.seed, args.sampling,
                         args.seconds, args.relation_mode, args.draw_seed)
        elif objective in (None, "compatibility", "anchored-compatibility"):
            fit_compatibility(args.destination, args.seed, args.steps, args.seconds, args.checkpoint,
                              export_pairs=args.export_pairs, anchored=objective == "anchored-compatibility")
        else:
            fit_unified(args.destination, args.seed, args.steps, args.seconds, args.checkpoint)
    elif args.command == "evaluate":
        p.evaluate(load_model(args.checkpoint), args.checkpoint, args.destination, args.parent)
    else:
        predict_scan(load_model(args.checkpoint), args.scan, args.output, args.native_output)
