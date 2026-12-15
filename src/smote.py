import numpy as np


def _nearest_neighbors(samples, i, k):
    dists = np.sum((samples - samples[i]) ** 2, axis=1)
    dists[i] = np.inf
    return np.argpartition(dists, k - 1)[:k]


def _populate(samples, i, nn_array, n_samples, rng, per_attr_gap):
    num_attrs = samples.shape[1]
    out = np.empty((n_samples, num_attrs), dtype=float)
    k = len(nn_array)

    for idx in range(n_samples):
        nn = rng.integers(0, k)
        dif = samples[nn_array[nn]] - samples[i]
        # Paper text uses one gap per sample; pseudocode line 21 draws one per attribute
        gap = rng.random(num_attrs) if per_attr_gap else rng.random()
        out[idx] = samples[i] + gap * dif

    return out


def smote(X_min, N=100, k=5, random_state=None, per_attr_gap=False):
    """
    Generate synthetic minority samples using SMOTE (Chawla et al., 2002).

    X_min: 2D array of minority class samples with shape (T, num_attrs)
    N: amount of SMOTE in percent (< 100, or a multiple of 100)
    k: number of nearest neighbors
    """
    samples = np.asarray(X_min, dtype=float)
    if samples.ndim != 2 or len(samples) == 0:
        raise ValueError("X_min must be a non-empty 2D array")
    if not np.all(np.isfinite(samples)):
        raise ValueError("X_min contains NaN or infinite values")

    T, num_attrs = samples.shape
    if N <= 0:
        raise ValueError("N must be positive")
    if N >= 100 and N % 100 != 0:
        raise ValueError("N must be a multiple of 100 when N >= 100")
    if k < 1 or k >= T:
        raise ValueError(f"k must be between 1 and {T - 1}")

    rng = np.random.default_rng(random_state)

    if N < 100:
        t_sub = int((N / 100) * T)
        if t_sub == 0:
            raise ValueError("N is too small for this dataset size")
        indices = rng.permutation(T)[:t_sub]
        N = 100
    else:
        indices = np.arange(T)

    n_per_sample = int(N / 100)
    synthetic = np.empty((len(indices) * n_per_sample, num_attrs), dtype=float)
    new_index = 0

    for i in indices:
        nn_array = _nearest_neighbors(samples, i, k)
        batch = _populate(samples, i, nn_array, n_per_sample, rng, per_attr_gap)
        synthetic[new_index : new_index + n_per_sample] = batch
        new_index += n_per_sample

    return synthetic


def smote_resample(
    X, y, minority_class=None, N=100, k=5, random_state=None, per_attr_gap=False
):
    """Oversample the minority class in (X, y) and return the combined dataset."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples")

    if minority_class is None:
        classes, counts = np.unique(y, return_counts=True)
        minority_class = classes[np.argmin(counts)]

    X_min = X[y == minority_class]
    if len(X_min) == 0:
        raise ValueError(f"Class {minority_class} not found in y")

    X_syn = smote(X_min, N=N, k=k, random_state=random_state, per_attr_gap=per_attr_gap)
    y_syn = np.full(len(X_syn), minority_class, dtype=y.dtype)

    return np.vstack([X, X_syn]), np.concatenate([y, y_syn])
