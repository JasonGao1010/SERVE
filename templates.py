"""Categorical observations of real normal references, in double precision."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import gammaln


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
