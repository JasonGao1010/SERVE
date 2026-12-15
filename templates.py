"""Categorical and directional observations of real normal references in FP64."""

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.sparse import csr_matrix
from scipy.special import gammaln, ive


def normalize(x):
    return x / x.sum(-1, keepdims=True)


def shrink(count):
    """Estimate a common Dirichlet concentration by the marginal likelihood.

    The penultimate axis holds the row, the last the observed identity. For
    the shape table, each physical range band has its own marginal prior.
    Fractional counts represent the expected draws from a uniform shortlist.
    """
    prior = normalize(count.sum(-2, keepdims=True) + 1)
    total = count.sum(-1)

    def objective(log_alpha):
        alpha = np.exp(log_alpha)
        base = alpha * prior
        normalizer = (gammaln(alpha) - gammaln(alpha + total)).sum()
        terms = (gammaln(base + count) - gammaln(base)).sum()
        return -(normalizer + terms)

    fit = minimize_scalar(objective, bounds=(-3, np.log(total.sum())), method="bounded")
    if not fit.success or not np.isfinite(fit.fun):
        raise ValueError("Unable to estimate normal table shrinkage")
    concentration = float(np.exp(fit.x))
    return normalize(count + concentration * prior), concentration


def estimate(observations, size, codes, *, transition=False):
    """Accumulate the three emission laws. Every center has unit weight."""
    refs = observations["reference_ids"]
    band = observations["band"]
    local = observations["local"]
    table, concentration = {}, {}
    variables = ["a", "g"]
    if transition:
        variables.append("j")
    for name in variables:
        count = np.zeros((size, size), dtype=np.int64)
        ids = observations[f"{name}_ids"]
        for start in range(0, len(ids), 65536):
            s = slice(start, start + 65536)
            cells = refs[s, :, None] * size + ids[s, None, :]
            count += np.bincount(cells.ravel(), minlength=size * size).reshape(
                size, size
            )
        if count.sum() != 16 * len(refs):
            raise ValueError("Changed reference pair sample size")
        table[name], concentration[name] = shrink(count / 16)
    entries = (band[:, None] * size + refs) * codes + local[:, None]
    shape = np.bincount(entries.ravel(), minlength=4 * size * codes).reshape(
        4, size, codes
    )
    if shape.sum() != 4 * len(refs):
        raise ValueError("Changed local observation count")
    table["local"], concentration["local"] = shrink(shape / 4)
    return table, concentration


def directions(x):
    lengths = np.linalg.norm(x, axis=1)
    np.testing.assert_allclose(lengths, 1, atol=2e-6, rtol=0)
    return x / lengths[:, None]


def concentration(d, projection):
    """Match the mean cosine. The boundary at zero gives the uniform sphere."""
    if projection <= 0:
        return 0.0
    if not projection < 1:
        raise ValueError("A point mass has no finite concentration")

    def residual(x):
        if not x:
            return -projection
        return ive(d / 2, x) / ive(d / 2 - 1, x) - projection

    k = brentq(residual, 0, d / (1 - projection))
    if not np.isfinite(k) or abs(residual(k)) > 1e-11:
        raise ArithmeticError("Invalid mean resultant")
    return k


def log_peak(d, k):
    """Log density at the pole, including the normalizer for every row."""
    c = np.full_like(
        k, gammaln(d / 2) - np.log(2) - d / 2 * np.log(np.pi), dtype=np.float64
    )
    v = k[k > 0]
    c[k > 0] = (
        (d / 2 - 1) * np.log(v) - d / 2 * np.log(2 * np.pi) - np.log(ive(d / 2 - 1, v))
    )
    if not np.isfinite(c).all():
        raise ArithmeticError("Nonfinite density")
    return c


def fit_directions(feature, rows, ids):
    """The assignment fixes physical row IDs. A unit of mass is split among four."""
    n, m = len(feature), len(rows)
    w = csr_matrix(
        (np.full(ids.size, 1 / 4), (ids.ravel(), np.arange(n).repeat(4))), shape=(m, n)
    )
    count = np.asarray(w.sum(1)).ravel()
    result = {}
    for name, cols in (("A", slice(0, 48)), ("G", slice(48, 112))):
        x = directions(feature[:, cols].astype(float))
        a = directions(rows[:, cols].astype(float))
        d = x.shape[1]
        s = w @ x
        r = (s * a).sum() / n
        # Shrink by one observation whose mean cosine is that of the full sample.
        mean = (s + r * a) / (count[:, None] + 1)
        length = np.linalg.norm(mean, axis=1)
        directions_and_projections = {
            "pooled": (a, np.full(m, r)),
            "spread": (a, (mean * a).sum(1)),
            "learned": (mean / length[:, None], length),
        }
        for scheme, (mu, projection) in directions_and_projections.items():
            k = np.array([concentration(d, u) for u in projection])
            result.setdefault(scheme, {})[name] = (mu, k, log_peak(d, k))
    return result
