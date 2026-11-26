from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import time
import warnings

from numpy.typing import ArrayLike
import torch
import torch.nn as nn
import torch.nn.functional as F

from convoca.ca_funcs import DeviceLike, get_device, periodic_padding

_VALID_BCS = ("periodic", "constant")


class Wraparound2D(nn.Module):
    """
    Apply periodic boundary conditions on an image by padding
    along the spatial axes
    padding : int or tuple, the amount to wrap around
    """

    def __init__(self, padding: int | tuple[int, int] = 1) -> None:
        super().__init__()
        self.padding = padding

    def extra_repr(self) -> str:
        return f"padding={self.padding}"

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return periodic_padding(inputs, self.padding)


def make_square_filters(rad: int) -> torch.Tensor:
    """
    rad : the pixel radius for the filters
    """
    m = 2 * rad + 1
    cumulative = []
    for size in range(1, m + 1, 2):
        pad = (m - size) // 2
        cumulative.append(F.pad(torch.ones((size, size), dtype=torch.float32), (pad, pad, pad, pad)))
    square_filters = torch.stack(cumulative, dim=0)
    rings = [square_filters[0]] + [ring for ring in (square_filters[1:] - square_filters[:-1])]
    return torch.stack(rings, dim=0).unsqueeze(1)


def make_circular_filters(rad: int) -> torch.Tensor:
    """
    rad : the pixel radius for the filters
    """
    m = 2 * rad + 1
    square_filters = make_square_filters(rad)
    if rad == 0:
        return square_filters

    qq = torch.arange(m, dtype=torch.float32) - rad
    pp = torch.sqrt(qq[:, None] ** 2 + qq[None, :] ** 2)

    val_range = torch.arange(rad + 1, dtype=torch.float32)[:, None, None, None]
    circ_filters = square_filters * val_range
    inv_pp = torch.where(pp > 0, 1.0 / pp, torch.zeros_like(pp))
    rr = circ_filters * inv_pp[None, None, :, :]
    rr[0] = square_filters[0]
    return rr


class SymmetricConvolution(nn.Module):
    """
    A non-trainable convolutional layer that extracts the
    summed values in the neighborhood of each pixel. No activation
    is applied because this feature extractor does not change during training
    parametrized by the radius
    r : int, the max neighborhood size
    nhood_type : "moore" (default) uses the Moore neighborhood, while "neumann"
        uses the generalized von Neumann neighborhood, which is similar
        to a circle at large neighborhood radii
    bc : "periodic" or "constant"
    """

    def __init__(
        self,
        r: int,
        nhood_type: str = "moore",
        bc: str = "periodic",
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        if bc not in _VALID_BCS:
            raise ValueError(f"bc must be one of {_VALID_BCS}, got {bc!r}")

        self.r = r
        self.nhood_type = nhood_type
        self.bc = bc
        self.in_channels = in_channels

        nhood_key = nhood_type.lower()
        if nhood_key == "moore":
            filters = make_square_filters(r)
        elif nhood_key == "neumann":
            filters = make_circular_filters(r)
        else:
            filters = make_square_filters(r)
            warnings.warn("Neighborhood specification not recognized.", stacklevel=2)

        if in_channels > 1:
            filters = filters.repeat(in_channels, 1, 1, 1)

        self.register_buffer("filters", filters)
        self.padding = 0 if bc == "periodic" else r

    def extra_repr(self) -> str:
        return f"r={self.r}, nhood_type={self.nhood_type!r}, bc={self.bc!r}, in_channels={self.in_channels}"

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.conv2d(inputs, self.filters, padding=self.padding, groups=self.in_channels)


class ConvCA(nn.Module):
    """
    Fully convolutional cellular automaton network.

    Applies a spatial neighborhood layer (trainable Conv2d or fixed SymmetricConvolution),
    followed by 1x1 convolutions (per-cell MLP) and a linear class-logit readout.
    """

    def __init__(
        self,
        layer_dims: Sequence[int] = (10, 10, 10),
        nhood: int = 1,
        num_classes: int = 2,
        totalistic: bool = False,
        nhood_type: str = "moore",
        bc: str = "periodic",
        in_channels: int = 1,
        shape: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        dims = list(layer_dims)
        if not dims:
            raise ValueError("layer_dims must contain at least one element")
        if bc not in _VALID_BCS:
            raise ValueError(f"bc must be one of {_VALID_BCS}, got {bc!r}")

        self.config: dict[str, object] = {
            "shape": tuple(shape) if shape is not None else None,
            "layer_dims": dims,
            "nhood": nhood,
            "num_classes": num_classes,
            "totalistic": totalistic,
            "nhood_type": nhood_type,
            "bc": bc,
            "in_channels": in_channels,
        }
        self.shape = tuple(shape) if shape is not None else None
        self.nhood = nhood
        self.num_classes = num_classes
        self.totalistic = totalistic
        self.bc = bc

        diameter = 2 * nhood + 1
        self.pad: nn.Module = Wraparound2D(padding=nhood) if bc == "periodic" else nn.Identity()
        conv_pad = 0 if bc == "periodic" else nhood

        if totalistic:
            self.spatial: nn.Module = SymmetricConvolution(
                nhood,
                nhood_type=nhood_type,
                bc=bc,
                in_channels=in_channels,
            )
            self.spatial_activation: nn.Module = nn.Identity()
            in_dim = in_channels * (nhood + 1)
        else:
            self.spatial = nn.Conv2d(in_channels, dims[0], kernel_size=diameter, padding=conv_pad)
            self.spatial_activation = nn.ReLU()
            in_dim = dims[0]

        hidden: list[nn.Module] = []
        for dim in dims[1:]:
            hidden.append(nn.Conv2d(in_dim, dim, kernel_size=1))
            hidden.append(nn.ReLU())
            in_dim = dim
        self.hidden = nn.ModuleList(hidden)
        self.head = nn.Conv2d(in_dim, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def _prepare_input(self, x: torch.Tensor | ArrayLike) -> tuple[torch.Tensor, int]:
        device = self.head.weight.device
        dtype = self.head.weight.dtype
        if isinstance(x, torch.Tensor):
            t = x if (x.dtype == dtype and x.device == device) else x.to(device=device, dtype=dtype)
        else:
            t = torch.as_tensor(x, dtype=dtype, device=device)
        orig_ndim = t.ndim
        if orig_ndim == 2:
            t = t.unsqueeze(0).unsqueeze(0)
        elif orig_ndim == 3:
            t = t.unsqueeze(1)
        elif orig_ndim != 4:
            raise ValueError(f"Expected 2D, 3D, or 4D input, got shape {tuple(t.shape)}")
        return t, orig_ndim

    def forward(self, x: torch.Tensor | ArrayLike) -> torch.Tensor:
        h, _ = self._prepare_input(x)
        h = self.pad(h)
        h = self.spatial_activation(self.spatial(h))
        for layer in self.hidden:
            h = layer(h)
        return self.head(h)

    @torch.inference_mode()
    def predict(self, x: torch.Tensor | ArrayLike) -> torch.Tensor:
        """Return argmax class predictions of shape (B, H, W) (or (H, W) for 2D input)."""
        t, orig_ndim = self._prepare_input(x)
        preds = self.forward(t).argmax(dim=1)
        if orig_ndim == 2:
            return preds[0]
        return preds

    @torch.inference_mode()
    def rollout(self, x0: torch.Tensor | ArrayLike, steps: int) -> torch.Tensor:
        """Autoregressively roll out the learned CA for `steps` transitions."""
        t, orig_ndim = self._prepare_input(x0)
        curr = t[:, 0]
        states = [curr.clone()]
        for _ in range(steps):
            curr = self.forward(curr.unsqueeze(1)).argmax(dim=1).to(t.dtype)
            states.append(curr)
        traj = torch.stack(states, dim=1)
        if orig_ndim == 2:
            return traj[0]
        return traj

    @torch.inference_mode()
    def get_activations(
        self,
        x: torch.Tensor | ArrayLike,
        include_output: bool = False,
    ) -> list[torch.Tensor]:
        """Return intermediate activation tensors (B, C, H, W) after each layer."""
        h, _ = self._prepare_input(x)
        acts: list[torch.Tensor] = []
        h = self.pad(h)
        h = self.spatial_activation(self.spatial(h))
        acts.append(h.detach())
        for idx in range(0, len(self.hidden), 2):
            h = self.hidden[idx + 1](self.hidden[idx](h))
            acts.append(h.detach())
        if include_output:
            acts.append(self.head(h).detach())
        return acts

    @torch.inference_mode()
    def get_features(self, x: torch.Tensor | ArrayLike) -> list[torch.Tensor]:
        """Return binary firing maps (B, H, W, C) per hidden layer for entropy analysis."""
        return [(act > 0).movedim(1, -1).to(torch.int8) for act in self.get_activations(x)]

    def count_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters() if not trainable_only else (p for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in params)

    def summary(self) -> str:
        """Return and print a compact layer and parameter summary."""
        total = self.count_parameters(trainable_only=False)
        trainable = self.count_parameters(trainable_only=True)
        lines = [
            repr(self),
            f"Total params: {total} (trainable: {trainable}, non-trainable: {total - trainable})",
        ]
        text = "\n".join(lines)
        print(text)
        return text

    def save(self, path: str | Path) -> None:
        torch.save({"config": self.config, "state_dict": self.state_dict()}, Path(path))

    @classmethod
    def load(cls, path: str | Path, map_location: DeviceLike = None) -> ConvCA:
        loc = get_device(map_location) if map_location is not None else None
        ckpt = torch.load(Path(path), map_location=loc, weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        if loc is not None:
            model = model.to(loc)
        return model


def initialize_model(
    shape: tuple[int, int] | None = None,
    layer_dims: Sequence[int] = (10, 10, 10),
    nhood: int = 1,
    num_classes: int = 2,
    totalistic: bool = False,
    nhood_type: str = "moore",
    bc: str = "periodic",
    in_channels: int = 1,
    device: DeviceLike = None,
) -> ConvCA:
    """
    Given a domain size and layer specification, initialize a model that assigns
    each pixel a class
    shape : optional (H, W) dimensions of the CA image (networks are fully convolutional
        and accept arbitrary spatial sizes at inference time)
    layer_dims : list of number of hidden units per layer
    num_classes : int, the number of output classes for the automaton
    totalistic : bool, whether to assume that the CA is radially symmetric, making
        it outer totalistic
    nhood_type : string, default "moore". The type of neighborhood to use for the
        CA. Currently, the only other option, "Neumann," only works when "totalistic"
        is set to True
    bc : string, whether to use "periodic" or "constant" (zero padded) boundary conditions
    """
    model = ConvCA(
        layer_dims=layer_dims,
        nhood=nhood,
        num_classes=num_classes,
        totalistic=totalistic,
        nhood_type=nhood_type,
        bc=bc,
        in_channels=in_channels,
        shape=shape,
    )
    if device is not None:
        model = model.to(get_device(device))
    return model


def logit_to_pred(
    logits: torch.Tensor | ArrayLike,
    shape: Sequence[int] | None = None,
) -> torch.Tensor:
    """
    Given logits in the form of a network output, convert them to
    images
    """
    if not isinstance(logits, torch.Tensor):
        logits = torch.as_tensor(logits)
    axis = 1 if logits.ndim == 4 else -1
    labels = torch.argmax(logits, dim=axis)
    if shape is not None:
        labels = labels.reshape(tuple(shape))
    return labels


def augment_data(
    x: torch.Tensor | ArrayLike,
    y: torch.Tensor | ArrayLike,
    n: int | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generate an augmented training dataset with random reflections
    and 90 degree rotations
    x, y : Image sets of shape (Samples, Channels, Height, Width) or (Samples, Height, Width)
        training images and next images
    n : number of training examples
    """
    x_t = torch.as_tensor(x)
    y_t = torch.as_tensor(y)
    n_data = x_t.shape[0]
    if not n:
        n = n_data

    device = x_t.device
    rand_device = generator.device if generator is not None else device
    idx = torch.randint(0, n_data, (n,), generator=generator, device=rand_device).to(device)
    flip_lr = (torch.rand(n, generator=generator, device=rand_device) < 0.5).to(device)
    flip_ud = (torch.rand(n, generator=generator, device=rand_device) < 0.5).to(device)
    rots = torch.randint(0, 4, (n,), generator=generator, device=rand_device).to(device)

    x_out = x_t[idx].clone()
    y_out = y_t[idx].clone()

    if flip_lr.any():
        x_out[flip_lr] = torch.flip(x_out[flip_lr], dims=(-1,))
        y_out[flip_lr] = torch.flip(y_out[flip_lr], dims=(-1,))
    if flip_ud.any():
        x_out[flip_ud] = torch.flip(x_out[flip_ud], dims=(-2,))
        y_out[flip_ud] = torch.flip(y_out[flip_ud], dims=(-2,))

    for k in (1, 2, 3):
        mask = rots == k
        if mask.any():
            x_out[mask] = torch.rot90(x_out[mask], k=k, dims=(-2, -1))
            y_out[mask] = torch.rot90(y_out[mask], k=k, dims=(-2, -1))

    return x_out, y_out


@torch.inference_mode()
def generate_dataset(
    ca_fn: Callable[[torch.Tensor], torch.Tensor],
    n_samples: int,
    shape: int | tuple[int, int],
    p: float = 0.5,
    seed: int | None = None,
    device: DeviceLike = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate (X, Y) training pairs by applying a CA rule to random binary grids."""
    target_device = get_device(device)
    hspan, wspan = (shape, shape) if isinstance(shape, int) else shape

    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)

    x = (torch.rand((n_samples, 1, hspan, wspan), generator=gen) < p).to(
        dtype=torch.float32,
        device=target_device,
    )
    if isinstance(ca_fn, nn.Module):
        ca_fn = ca_fn.to(target_device)
    y = ca_fn(x)
    if y.ndim == 4 and y.shape[1] == 1:
        y = y[:, 0]
    return x, y.round().long()


def _prepare_targets(y: torch.Tensor | ArrayLike, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(y, device=device)
    if t.ndim == 4 and t.shape[1] == 1:
        t = t[:, 0]
    elif t.ndim == 4 and t.shape[-1] == 1:
        t = t[..., 0]
    return t.long()


def _prepare_inputs_batch(x: torch.Tensor | ArrayLike, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(x, dtype=torch.float32, device=device)
    if t.ndim == 3:
        t = t.unsqueeze(1)
    return t


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    x: torch.Tensor | ArrayLike,
    y: torch.Tensor | ArrayLike,
    device: DeviceLike = None,
) -> dict[str, float]:
    """Evaluate loss, pixel accuracy, and exact-grid match rate."""
    target_device = get_device(device) if device is not None else next(model.parameters()).device
    model.eval()
    x_t = _prepare_inputs_batch(x, target_device)
    y_t = _prepare_targets(y, target_device)

    logits = model(x_t)
    loss = F.cross_entropy(logits, y_t).item()
    preds = logits.argmax(dim=1)
    correct = preds == y_t
    accuracy = correct.float().mean().item()
    exact_match = correct.flatten(1).all(dim=1).float().mean().item()
    return {"loss": loss, "accuracy": accuracy, "exact_match": exact_match}


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def train_model(
    model: nn.Module,
    x_train: torch.Tensor | ArrayLike,
    y_train: torch.Tensor | ArrayLike,
    *,
    epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-2,
    weight_decay: float = 0.0,
    x_val: torch.Tensor | ArrayLike | None = None,
    y_val: torch.Tensor | ArrayLike | None = None,
    augment: bool = False,
    seed: int | None = None,
    device: DeviceLike = None,
    verbose: bool = False,
) -> dict[str, object]:
    """Train a ConvCA model with Adam and cross-entropy loss."""
    target_device = get_device(device) if device is not None else next(model.parameters()).device
    model = model.to(target_device)

    x_t = _prepare_inputs_batch(x_train, target_device)
    y_t = _prepare_targets(y_train, target_device)
    n_samples = x_t.shape[0]

    has_val = x_val is not None and y_val is not None
    if has_val:
        x_v = _prepare_inputs_batch(x_val, target_device)
        y_v = _prepare_targets(y_val, target_device)

    gen: torch.Generator | None = None
    if seed is not None:
        gen = torch.Generator(device="cpu").manual_seed(seed)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()

    losses: list[float] = []
    accs: list[float] = []
    val_losses: list[float] | None = [] if has_val else None
    val_accs: list[float] | None = [] if has_val else None

    _sync_device(target_device)
    t0 = time.perf_counter()

    for epoch in range(epochs):
        model.train()
        if augment:
            x_epoch, y_epoch = augment_data(x_t, y_t, generator=gen)
        else:
            if gen is not None:
                perm = torch.randperm(n_samples, generator=gen).to(target_device)
            else:
                perm = torch.randperm(n_samples, device=target_device)
            x_epoch, y_epoch = x_t[perm], y_t[perm]

        epoch_loss = torch.zeros((), device=target_device)
        epoch_correct = torch.zeros((), dtype=torch.long, device=target_device)
        epoch_cells = 0

        for start in range(0, n_samples, batch_size):
            xb = x_epoch[start : start + batch_size]
            yb = y_epoch[start : start + batch_size]

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_cells = yb.numel()
            epoch_loss += loss.detach() * batch_cells
            epoch_correct += (logits.detach().argmax(dim=1) == yb).sum()
            epoch_cells += batch_cells

        mean_loss = (epoch_loss / epoch_cells).item()
        mean_acc = (epoch_correct.float() / epoch_cells).item()
        losses.append(mean_loss)
        accs.append(mean_acc)

        if has_val and val_losses is not None and val_accs is not None:
            metrics = evaluate_model(model, x_v, y_v, device=target_device)
            val_losses.append(metrics["loss"])
            val_accs.append(metrics["accuracy"])

        if verbose and ((epoch + 1) % max(1, epochs // 10) == 0 or epoch == epochs - 1):
            msg = f"epoch {epoch + 1}/{epochs} - loss: {mean_loss:.4f} - acc: {mean_acc:.4f}"
            if val_losses is not None and val_accs is not None:
                msg += f" - val_loss: {val_losses[-1]:.4f} - val_acc: {val_accs[-1]:.4f}"
            print(msg)

    _sync_device(target_device)
    return {
        "loss": losses,
        "accuracy": accs,
        "val_loss": val_losses,
        "val_accuracy": val_accs,
        "epochs": epochs,
        "elapsed_s": time.perf_counter() - t0,
    }
