from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike
import torch
import torch.nn as nn
import torch.nn.functional as F

from convoca.utils import all_combinations, layer_entropy, shannon_entropy

DeviceLike = torch.device | str | None


def get_device(device: DeviceLike = None) -> torch.device:
    """Select an execution device, preferring CUDA, then MPS, then CPU."""
    if device is not None and str(device) != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_table_walk(
    nbins: int,
    known_rule: ArrayLike | None = None,
    rng: np.random.Generator | int | None = None,
) -> np.ndarray:
    '''
    Walk across a table of CA rules, changing one
    index at a time. When a specific rules is given, incorporate it into the walk

    nbins : the number of rules, and entries

    known_rule : np.array, a known rule to include (consisting of ones and zeros)
    '''

    gen = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
    all_rules = np.zeros((nbins, nbins), dtype=float)

    if known_rule is None or (isinstance(known_rule, str) and len(known_rule) == 0):
        selection_order = gen.permutation(nbins)
        for ind in range(nbins):
            all_rules[ind:, selection_order[ind]] = 1.0
        return all_rules

    rule_arr = np.asarray(known_rule)
    if rule_arr.size == 0:
        selection_order = gen.permutation(nbins)
        for ind in range(nbins):
            all_rules[ind:, selection_order[ind]] = 1.0
        return all_rules

    where_on = np.flatnonzero(rule_arr == 1)
    where_off = np.flatnonzero(rule_arr != 1)
    num_on = len(where_on)
    if num_on + len(where_off) != nbins:
        raise ValueError(f"known_rule length {rule_arr.size} does not match nbins={nbins}")

    order_on = gen.permutation(where_on)
    for ind, col in enumerate(order_on):
        all_rules[ind:, col] = 1.0

    order_off = gen.permutation(where_off)
    for ind, col in enumerate(order_off):
        all_rules[num_on + ind :, col] = 1.0

    return all_rules


def get_network_entropies(
    feature_map: Sequence[torch.Tensor | ArrayLike],
) -> tuple[float, list[float], list[np.ndarray]]:
    '''
    Given a list of directories containing fully-trained models, find the
    entropy of single-neuron firings, layer firings, and layer group firings
    in order to assess independence

    feature_map : list of arrays or tensors
        A list of firing patterns with features on the last axis
    '''
    arrays = [
        layer.detach().cpu().numpy() if isinstance(layer, torch.Tensor) else np.asarray(layer)
        for layer in feature_map
    ]

    neuron_ent = [layer_entropy(thing) for thing in arrays]

    all_layer_ents: list[float] = []
    all_patterns: list[np.ndarray] = []

    for layer in arrays:
        flat_out = np.reshape(layer, (-1, layer.shape[-1])).astype(int)
        all_patterns.append(flat_out)
        _, counts = np.unique(flat_out, axis=0, return_counts=True)
        all_layer_ents.append(shannon_entropy(counts / np.sum(counts)))

    whole_pattern = np.hstack(all_patterns)
    _, counts = np.unique(whole_pattern, axis=0, return_counts=True)
    whole_ent = shannon_entropy(counts / np.sum(counts))

    return (whole_ent, all_layer_ents, neuron_ent)


def periodic_padding(
    image: torch.Tensor | ArrayLike,
    padding: int | tuple[int, int] = 1,
) -> torch.Tensor:
    '''
    Create a periodic padding (wrap) around an image stack, to emulate periodic boundary conditions.

    Supports 2D (H, W), 3D (B, H, W), and 4D (B, C, H, W) tensors; padding occurs along the last two axes.
    '''
    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image)

    if image.ndim < 2:
        raise ValueError(f"Input data shape not understood: {tuple(image.shape)}")

    pad_h, pad_w = (padding, padding) if isinstance(padding, int) else padding
    if pad_h == 0 and pad_w == 0:
        return image

    if (
        image.ndim in (3, 4)
        and image.device.type != "mps"
        and pad_h <= image.shape[-2]
        and pad_w <= image.shape[-1]
    ):
        return F.pad(image, (pad_w, pad_w, pad_h, pad_h), mode="circular")

    if pad_h > 0:
        upper_pad = image[..., -pad_h:, :]
        lower_pad = image[..., :pad_h, :]
        image = torch.cat([upper_pad, image, lower_pad], dim=-2)

    if pad_w > 0:
        left_pad = image[..., :, -pad_w:]
        right_pad = image[..., :, :pad_w]
        image = torch.cat([left_pad, image, right_pad], dim=-1)

    return image


def conv_cast(
    arr: torch.Tensor | ArrayLike,
    cast_type: torch.dtype = torch.float32,
    device: DeviceLike = None,
) -> torch.Tensor:
    out = torch.as_tensor(arr, dtype=cast_type)
    if device is not None:
        out = out.to(get_device(device))
    return out


def arr2torch(
    arr: torch.Tensor | ArrayLike,
    requires_grad: bool = False,
    device: DeviceLike = None,
) -> torch.Tensor:
    '''Given np.array, convert to a float32 torch.Tensor'''
    target = get_device(device) if device is not None else None
    out = torch.as_tensor(arr, dtype=torch.float32, device=target)
    if requires_grad:
        out = out.clone().detach().requires_grad_(True)
    return out


def _prepare_ca_input(
    image_stack: torch.Tensor | ArrayLike,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, int]:
    if isinstance(image_stack, torch.Tensor):
        x = image_stack
        if x.dtype != dtype or (device is not None and x.device != device):
            x = x.to(device=device, dtype=dtype)
    else:
        x = torch.as_tensor(image_stack, dtype=dtype, device=device)
    orig_ndim = x.ndim
    if orig_ndim == 2:
        x = x.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 3:
        x = x.unsqueeze(1)
    elif orig_ndim != 4:
        raise ValueError(f"Expected 2D, 3D, or 4D input, got shape {tuple(x.shape)}")
    return x, orig_ndim


def _restore_ca_output(out: torch.Tensor, orig_ndim: int) -> torch.Tensor:
    if orig_ndim == 2:
        return out[0, 0]
    if orig_ndim == 3:
        return out[:, 0]
    return out


@lru_cache(maxsize=4)
def _standard_pattern_filters(neighborhood: str) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    if neighborhood.lower() not in ("von neumann", "moore"):
        raise NotImplementedError(f"Specified neighborhood type not implemented: {neighborhood}")
    all_filters = all_combinations(2, d=9).astype(np.float32)
    all_biases = 1.0 - np.sum(all_filters, axis=(1, 2))
    all_filters[all_filters == 0] -= float(np.prod(all_filters.shape[1:]))
    kernel = torch.from_numpy(all_filters).unsqueeze(1)
    biases = torch.from_numpy(all_biases.astype(np.float32))
    return kernel, biases, (1, 1)


def _build_pattern_filters(
    neighborhood: str = "von neumann",
    words: ArrayLike | None = None,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    if words is not None:
        all_filters = np.asarray(words, dtype=np.float32).copy()
        if all_filters.size > 0:
            if all_filters.ndim != 3:
                raise ValueError(f"Expected words with shape (M, kH, kW), got {all_filters.shape}")
            pad_size = (all_filters.shape[1] // 2, all_filters.shape[2] // 2)
            all_biases = 1.0 - np.sum(all_filters, axis=(1, 2))
            all_filters[all_filters == 0] -= float(np.prod(all_filters.shape[1:]))
            kernel = torch.from_numpy(all_filters).unsqueeze(1)
            biases = torch.from_numpy(all_biases.astype(np.float32))
            return kernel, biases, pad_size
    return _standard_pattern_filters(neighborhood)


@torch.inference_mode()
def categorize_images(
    image_stack: torch.Tensor | ArrayLike,
    neighborhood: str = "von neumann",
    device: DeviceLike = None,
) -> torch.Tensor:
    '''
    Given an MxNxN stack of images, performs periodic convolution with a stack of
    kernels to produce an MxNxN output representing which of the T classes
    each pixel belongs to. Each class represents a distinct neighborhood arrangement
    around that point.

    This function may be used to find the prior distribution of inputs in an image

    Returns
    -------

    indices : torch.Tensor. Corresponds to the T labels for each pixel in the original
    image stack
    '''
    target_device = (
        get_device(device)
        if device is not None
        else (image_stack.device if isinstance(image_stack, torch.Tensor) else torch.device("cpu"))
    )
    kernel, biases, pad_size = _build_pattern_filters(neighborhood=neighborhood)
    kernel = kernel.to(target_device)
    biases = biases.to(target_device)

    state, orig_ndim = _prepare_ca_input(image_stack, device=target_device, dtype=torch.float32)
    input_padded = periodic_padding(state, pad_size)
    conv_image = F.conv2d(input_padded, kernel, bias=biases)
    activation_image = F.relu(conv_image)
    indices = torch.argmax(activation_image, dim=1)

    if orig_ndim == 2:
        return indices[0]
    return indices


def image_entropy(
    im_stack: torch.Tensor | ArrayLike,
    neighborhood: str = "von neumann",
    device: DeviceLike = None,
) -> np.ndarray:
    '''
    Given a stack of images, compute the entropy of the symbol distribution for
    each image. Currently, this function assumes a 3x3 neighborhood
    around each pixel

    im_stack : MxNxN array or tensor, where M indexes the image batch
        and NxN are the image dimensions
    '''
    categ_im = categorize_images(im_stack, neighborhood=neighborhood, device=device)
    if categ_im.ndim == 2:
        categ_im = categ_im.unsqueeze(0)

    flat_categs = categ_im.reshape(categ_im.shape[0], -1)
    all_ents = np.zeros(flat_categs.shape[0], dtype=float)

    for ind in range(flat_categs.shape[0]):
        _, counts = torch.unique(flat_categs[ind], return_counts=True)
        counts_np = counts.cpu().numpy().astype(np.float64)
        all_ents[ind] = shannon_entropy(counts_np / counts_np.sum())

    return all_ents


class CellularAutomaton(nn.Module):
    """Base module for convolutional cellular automata with shape-preserving forward and rollout."""

    def _buffer_device_dtype(self) -> tuple[torch.device, torch.dtype]:
        buf = next(self.buffers())
        return buf.device, buf.dtype

    def step(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, image_stack: torch.Tensor | ArrayLike) -> torch.Tensor:
        device, dtype = self._buffer_device_dtype()
        x, orig_ndim = _prepare_ca_input(image_stack, device=device, dtype=dtype)
        return _restore_ca_output(self.step(x), orig_ndim)

    @torch.inference_mode()
    def rollout(self, x0: torch.Tensor | ArrayLike, steps: int) -> torch.Tensor:
        """Roll out the CA for `steps` transitions, returning shape (..., steps + 1, H, W)."""
        device, dtype = self._buffer_device_dtype()
        curr, orig_ndim = _prepare_ca_input(x0, device=device, dtype=dtype)
        states = [curr[:, 0].clone()]
        for _ in range(steps):
            curr = self.step(curr)
            states.append(curr[:, 0].clone())
        traj = torch.stack(states, dim=1)
        if orig_ndim == 2:
            return traj[0]
        return traj


class RuleTableCA(CellularAutomaton):
    """Two-layer convolutional implementation of an arbitrary binary CA rule table."""

    def __init__(
        self,
        words: ArrayLike | None,
        symbols: ArrayLike,
        neighborhood: str = "von neumann",
    ) -> None:
        super().__init__()
        kernel, biases, pad_size = _build_pattern_filters(neighborhood=neighborhood, words=words)
        state_assignments = torch.as_tensor(symbols, dtype=torch.float32).reshape(1, -1, 1, 1)
        if state_assignments.shape[1] != kernel.shape[0]:
            raise ValueError(
                f"Expected {kernel.shape[0]} symbols to match rule table, got {state_assignments.shape[1]}"
            )
        self.pad_size = pad_size
        self.register_buffer("kernel", kernel)
        self.register_buffer("biases", biases)
        self.register_buffer("readout", state_assignments)

    def step(self, x: torch.Tensor) -> torch.Tensor:
        input_padded = periodic_padding(x, self.pad_size)
        activation_image = F.relu(F.conv2d(input_padded, self.kernel, bias=self.biases))
        return F.conv2d(activation_image, self.readout)


def make_ca(
    words: ArrayLike | None,
    symbols: ArrayLike,
    neighborhood: str = "von neumann",
    device: DeviceLike = None,
) -> RuleTableCA:
    '''
    Build an arbitrary cellular automaton in PyTorch.
    The CA takes images of the form MxNxN (or NxN, or Mx1xNxN) as input,
    where M is the batch size and NxN is the image dimensions.

    CA states are formulated as individual "rules" based
    on pattern matching 2^D = 2^9 single inputs

    Inputs
    ------

    words: iterable of M x (...) input states corresponding to the
    rule table for the CA

    symbols : M-vector of assignments (next states) for each of the
    words, in the same order as the words vector

    Returns
    -------

    my_ca : RuleTableCA (nn.Module)
    '''
    ca = RuleTableCA(words=words, symbols=symbols, neighborhood=neighborhood)
    if device is not None:
        ca = ca.to(get_device(device))
    return ca


class GameOfLife(CellularAutomaton):
    """Exact two-layer ReLU convolutional network implementing Conway's Game of Life."""

    def __init__(self) -> None:
        super().__init__()
        neighbor_filt = np.ones((3, 3), dtype=np.float32)
        neighbor_filt[1, 1] = 0.0
        middle_filt = np.zeros((3, 3), dtype=np.float32)
        middle_filt[1, 1] = 1.0

        filters = np.stack(
            [middle_filt, neighbor_filt, neighbor_filt, neighbor_filt, neighbor_filt],
            axis=0,
        )
        biases = np.array([0.0, -1.0, -2.0, -3.0, -4.0], dtype=np.float32)

        wh1 = np.array(
            [
                [0.0, 0.0, 4.0 / 3.0, -8.0 / 3.0, -1.0 / 3.0],
                [3.0 / 2.0, 5.0 / 4.0, -5.0, -1.0 / 4.0, -1.0 / 4.0],
            ],
            dtype=np.float32,
        )
        bh1 = np.array([-1.0 / 3.0, -7.0 / 4.0], dtype=np.float32)

        self.register_buffer("kernel", torch.from_numpy(filters).unsqueeze(1))
        self.register_buffer("biases", torch.from_numpy(biases))
        self.register_buffer("wh1", torch.from_numpy(wh1).unsqueeze(-1).unsqueeze(-1))
        self.register_buffer("bh1", torch.from_numpy(bh1))

    def step(self, x: torch.Tensor) -> torch.Tensor:
        input_padded = periodic_padding(x, 1)
        h0 = F.relu(F.conv2d(input_padded, self.kernel, bias=self.biases))
        h1 = F.relu(F.conv2d(h0, self.wh1, bias=self.bh1))
        return h1.sum(dim=1, keepdim=True)


def make_game_of_life(device: DeviceLike = None) -> GameOfLife:
    '''
    Returns a simplified PyTorch implementation of Conway's Game of Life
    '''
    ca = GameOfLife()
    if device is not None:
        ca = ca.to(get_device(device))
    return ca


class LifeLikeCA(CellularAutomaton):
    """Outer-totalistic Life-like (B/S) cellular automaton on a 3x3 Moore neighborhood."""

    def __init__(
        self,
        birth: Sequence[int] = (3,),
        survive: Sequence[int] = (2, 3),
    ) -> None:
        super().__init__()
        neighbor_filt = torch.ones((1, 1, 3, 3), dtype=torch.float32)
        neighbor_filt[0, 0, 1, 1] = 0.0
        birth_lut = torch.zeros(9, dtype=torch.bool)
        survive_lut = torch.zeros(9, dtype=torch.bool)
        for b in birth:
            birth_lut[int(b)] = True
        for s in survive:
            survive_lut[int(s)] = True

        self.birth = tuple(int(b) for b in birth)
        self.survive = tuple(int(s) for s in survive)
        self.register_buffer("neighbor_kernel", neighbor_filt)
        self.register_buffer("birth_lut", birth_lut)
        self.register_buffer("survive_lut", survive_lut)

    def extra_repr(self) -> str:
        b = "".join(str(v) for v in self.birth)
        s = "".join(str(v) for v in self.survive)
        return f"rule=B{b}/S{s}"

    def step(self, x: torch.Tensor) -> torch.Tensor:
        neighbors = F.conv2d(periodic_padding(x, 1), self.neighbor_kernel).round().long()
        alive = x > 0.5
        next_alive = (alive & self.survive_lut[neighbors]) | ((~alive) & self.birth_lut[neighbors])
        return next_alive.to(x.dtype)


LIFELIKE_RULES: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "life": ((3,), (2, 3)),
    "highlife": ((3, 6), (2, 3)),
    "seeds": ((2,), ()),
    "daynight": ((3, 6, 7, 8), (3, 4, 6, 7, 8)),
    "maze": ((3,), (1, 2, 3, 4, 5)),
}


def make_lifelike_ca(
    birth: Sequence[int] = (3,),
    survive: Sequence[int] = (2, 3),
    device: DeviceLike = None,
) -> LifeLikeCA:
    """Return a PyTorch module implementing an outer-totalistic B/S Life-like CA."""
    ca = LifeLikeCA(birth=birth, survive=survive)
    if device is not None:
        ca = ca.to(get_device(device))
    return ca


def make_ca_rule(name: str = "life", device: DeviceLike = None) -> CellularAutomaton:
    """Build a named CA rule module (life, highlife, seeds, daynight, maze)."""
    key = name.lower()
    if key in ("life", "gol", "game_of_life"):
        return make_game_of_life(device=device)
    if key not in LIFELIKE_RULES:
        raise ValueError(f"Unknown CA rule '{name}'. Available: {sorted(LIFELIKE_RULES)}")
    birth, survive = LIFELIKE_RULES[key]
    return make_lifelike_ca(birth=birth, survive=survive, device=device)


def make_glider(dims0: int | float | Sequence[int | float]) -> np.ndarray:
    """
    Produce Glider initial conditions for Conway's Game of Life

    dims0 : int, float, or length 2 iterable

    """

    dims = np.ravel(np.array([dims0], dtype=int))

    if len(dims) == 1:
        dims = np.array([dims[0], dims[0]], dtype=int)
    elif len(dims) != 2:
        raise ValueError(f"Expected 1 or 2 dimensions, got {len(dims)}")

    if np.any(dims < 3):
        raise ValueError(f"Grid dimensions must be >= 3, got {tuple(dims.tolist())}")

    glider_center = np.array(
        [
            [0, 1, 0],
            [0, 0, 1],
            [1, 1, 1],
        ],
        dtype=np.float32,
    )

    ins_inds = np.floor(dims / 2).astype(int)

    out_arr = np.zeros(tuple(dims), dtype=np.float32)
    out_arr[ins_inds[0] - 1 : ins_inds[0] + 2, ins_inds[1] - 1 : ins_inds[1] + 2] = glider_center

    return out_arr
