"""Same draws as evaluate.interval, shared across contrasts with one query per source."""
import numpy as np
from recheck import require


def intervals(columns, sources, seed=0, draws=10000):
    values = np.column_stack(columns).astype(np.float64)
    n, p = values.shape
    require(len(sources)==len(set(sources))==n and n>1,"Expected a single query per source")
    require(np.isfinite(values).all(),"Nonfinite contrast")
    rng = np.random.default_rng(seed)
    sample = np.empty((draws,p))
    for i in range(0,draws,100):
        batch = min(100,draws-i)
        ix = rng.integers(0,n,size=(batch,n))
        ix += n*np.arange(batch)[:,None]
        counts = np.bincount(ix.ravel(),minlength=batch*n).reshape(batch,n)
        sample[i:i+batch] = counts.astype(float)@values/n
    return np.quantile(sample,[.025,.975],axis=0).T
