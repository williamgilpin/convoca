from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike


def fixed_aspect_ratio(ratio: float) -> None:
    '''
    Set a fixed aspect ratio on matplotlib plots
    regardless of axis units
    '''
    import matplotlib.pyplot as plt

    ax = plt.gca()
    xvals, yvals = ax.get_xlim(), ax.get_ylim()

    xrange = xvals[1] - xvals[0]
    yrange = yvals[1] - yvals[0]
    ax.set_aspect(ratio * (xrange / yrange), adjustable='box')


def better_savefig(
    name: str | Path,
    dpi: int = 72,
    pad: float = 0.0,
    remove_border: bool = True,
) -> None:
    '''
    This function is for saving images without a bounding box and at the proper resolution
        The tiff files produced are huge because compression is not supported py matplotlib


    name : str
        The string containing the name of the desired save file and its resolution

    dpi : int
        The desired dots per linear inch

    pad : float
        Add a tiny amount of whitespace if necessary

    remove_border : bool
        Whether to remove axes and padding (for example, for images)

    '''
    import matplotlib.pyplot as plt

    if remove_border:
        ax = plt.gca()
        ax.set_axis_off()
        plt.subplots_adjust(
            top=1 + pad,
            bottom=0 + pad,
            right=1 + pad,
            left=0 + pad,
            hspace=0,
            wspace=0,
        )
        plt.margins(0, 0)
        ax.xaxis.set_major_locator(plt.NullLocator())
        ax.yaxis.set_major_locator(plt.NullLocator())

    plt.savefig(name, bbox_inches='tight', pad_inches=0, dpi=dpi)


def cmap1D(all_col: Sequence[Sequence[float]], N: int) -> list[tuple[float, ...]]:
    '''Generate a continuous colormap between two values

    Parameters
    ----------

    all_col : list of 3-tuples
        The colors to linearly interpolate

    N : int
        The number of values to interpolate

    Returns
    -------

    col_list : list of tuples
        An ordered list of colors for the colormap

    '''

    n_col = len(all_col)
    if n_col < 2:
        raise ValueError("all_col must contain at least two colors")

    scaled = [np.asarray(col, dtype=float) / 255.0 for col in all_col]

    all_vr: list[np.ndarray] = []
    runlens = [len(chunk) for chunk in np.array_split(range(N), n_col - 1)]
    for col1, col2, runlen in zip(scaled[:-1], scaled[1:], runlens):
        vr = [np.linspace(col1[ii], col2[ii], runlen) for ii in range(3)]
        all_vr.extend(np.asarray(vr).T)
    return [tuple(float(v) for v in row) for row in all_vr]


def tup2str(tup: Iterable[object], delim: str = '') -> str:
    '''Convert a tuple to an ordered string'''
    return delim.join(str(item) for item in tup)


def get_slope(vec: ArrayLike) -> tuple[float, float]:
    vec_arr = np.asarray(vec, dtype=float)
    m, b = np.polyfit(np.arange(len(vec_arr)), vec_arr, 1)
    return (float(m), float(b))


def bin2int(arr: ArrayLike, axis: int = 0) -> np.ndarray | int:
    """
    Convert a binary array to an integer along the
    specified axis

    Dev: this overflows when the size of the numbers is greater
    than 64 bits
    """
    bits = np.asarray(arr, dtype=np.uint64)
    shape = [1] * bits.ndim
    shape[axis] = bits.shape[axis]
    pow2 = (np.uint64(1) << np.arange(bits.shape[axis], dtype=np.uint64)).reshape(shape)
    out = np.sum(bits * pow2, axis=axis)
    return int(out) if out.ndim == 0 else out.astype(int)


def all_combinations(m: int, d: int = 9) -> np.ndarray:
    '''
    Make an array of all d dimensional inputs
    consisting of m possible values
    '''

    sq = int(np.sqrt(d))
    if sq * sq != d:
        raise ValueError(f"d must be a perfect square, got {d}")
    all_combos = np.array(list(product(range(m), repeat=d)), dtype=np.int64)
    return all_combos.reshape(-1, sq, sq)


def relu(arr0: ArrayLike) -> np.ndarray:
    arr = np.array(arr0, copy=True)
    return np.maximum(arr, 0, out=arr)


def normalize_hist(hist_dict0: Mapping[object, float]) -> dict[object, float]:
    '''
    Given a histogram in dictionary form consisting
    of 'key' : count, generate a new histogram normalized
    by the count totals
    '''

    sum_vals = float(np.sum(list(hist_dict0.values())))
    if sum_vals == 0.0:
        return {k: 0.0 for k in hist_dict0}
    return {k: float(v) / sum_vals for k, v in hist_dict0.items()}


def shannon_entropy(pi_set0: ArrayLike) -> float:
    '''
    Given a set of probabilities, compute the Shannon
    entropy, dropping any zeros
    '''
    pi_set = np.asarray(pi_set0, dtype=float)
    pi_set_nonzero = pi_set[pi_set > 0]
    if pi_set_nonzero.size == 0:
        return 0.0
    hi = pi_set_nonzero.dot(np.log2(pi_set_nonzero))
    return float(-np.sum(hi))


def layer_entropy(arr: ArrayLike) -> np.ndarray:
    '''
    Find entropy an array assuming that the last
    axis are binary features, and the earlier axes
    index samples

    Interpretation: Finds the average firing rate of
    each neuron across all training examples.
    Assumes on/off firing rate

    '''

    arr_np = np.asarray(arr, dtype=float)
    num_feats = arr_np.shape[-1]
    arr_flat = np.reshape(arr_np, (-1, num_feats))
    pf = np.clip(np.mean(arr_flat, axis=0), 0.0, 1.0)
    ent_vals = [shannon_entropy([pf_val, 1.0 - pf_val]) for pf_val in pf]
    return np.array(ent_vals, dtype=float)


def find_dead(arr: ArrayLike, axis: int = -1) -> list[int]:
    '''
    Given an array, count the number of axes where
    all samples evaluated to the same value

    Inputs:
    arra : np.array
        an array of shape (n_samples, n_features)

    Returns:
    where_dead : list
        The axes of the dead neurons
    '''
    arr_np = np.asarray(arr)
    where_dead: list[int] = []
    for ax_ind in range(arr_np.shape[axis]):
        vals = np.take(arr_np, ax_ind, axis=axis)
        val_med = np.median(vals)
        if np.allclose(vals, val_med):
            where_dead.append(ax_ind)
    return where_dead
