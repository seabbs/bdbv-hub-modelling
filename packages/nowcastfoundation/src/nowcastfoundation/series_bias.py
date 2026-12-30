# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Each row's place and parent, and the learned attention biases.

Chronos-3's group attention runs one group per block
(`nowcastfoundation.group_attention`): every row of a block reads every
other. It takes each batch's rows' places and parents (`parents_of`)
from `assigned`, in the order the ragged layout gives them: the targets,
then each place's lags in turn (`block_rows`).

The biases nudge the group attention between kinds of row pair
(`pair_masks`): `delays`, two rows of one place (its count row and its
lag rows, either way round); `up`, a child's row reading its parent's;
and `down`, the other way. Each is one learned value per layer and
attention head, starting at zero and added to the group mask, so a model
with them starts as upstream's, to rounding. Every other pair of a block
gets nothing added. They train beside the LoRA adapter as one of PEFT's
`modules_to_save`, so they are saved in, and loaded from, the adapter's
files, whose tensors' shape gives their layout (`check_shape`). A model
without them holds an empty bias, which carries only the rows.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import numpy as np

__all__ = [
    "BIAS_MODULE",
    "COUNT",
    "COUNTRIES",
    "LAG",
    "PAIRS",
    "STATE",
    "adapter_has_bias",
    "adapter_pairs",
    "adapter_shape",
    "assigned",
    "attach",
    "attach_for",
    "batch_rows",
    "block_rows",
    "check_shape",
    "chosen",
    "has_bias",
    "load_adapter",
    "model_pairs",
    "model_shape",
    "pair_masks",
    "pairs_in",
    "parents_of",
]

BIAS_MODULE: Final = "series_bias"
"""Name of the bias module, PEFT's `modules_to_save` entry."""

STATE: Final = "_series_bias_state"
"""Attribute of a model holding the next batch's rows."""

COUNTRIES: Final = ("CD", "DE")
"""Codes of the whole country (BDBV, Germany): the parent of a place with
no nearer parent in its block."""

COUNT: Final = 0
"""Role of a place's count row, its target row."""

LAG: Final = 1
"""Role of a lag series row."""


def parents_of(places: Sequence[str]) -> list[int]:
    """Return the index of each place's parent in `places`, -1 for none.

    A place's parent is its nearest prefix in the block, cut at a "-"
    (`R1-P03` in `R1`, `CD-NK-03` in `CD-NK`), else the country
    (`COUNTRIES`) when the block holds it, as for provinces, states, age
    groups and age totals. The country has none. Parent means belongs to:
    a parent need not be the sum of its children.
    """
    at = {p: i for i, p in enumerate(places)}
    root = next((at[c] for c in COUNTRIES if c in at), -1)
    out = []
    for p in places:
        parts = p.split("-")
        near = next(
            (
                at["-".join(parts[:k])]
                for k in range(len(parts) - 1, 0, -1)
                if "-".join(parts[:k]) in at
            ),
            None,
        )
        out.append(near if near is not None else -1 if at[p] == root else root)
    return out


def block_rows(
    target_places: Sequence[int], n_covariates: int, parents: Sequence[int]
) -> np.ndarray:
    """Return each row's place, its place's parent and its role, `[3, rows]`.

    The targets are at `target_places` (indices into `parents`), then
    each place's lags in turn, `n_covariates` in all. A parent is -1 for
    none; a target row's role is `COUNT`, a lag row's `LAG`.

    Raises
    ------
    ValueError
        If the covariates do not split evenly over the places.
    """
    n_places = len(parents)
    if n_covariates % n_places:
        raise ValueError(
            f"{n_covariates} covariates do not split over {n_places} places"
        )
    lags = np.repeat(np.arange(n_places), n_covariates // n_places)
    rows = np.concatenate([np.asarray(target_places, dtype=int), lags])
    parent = np.asarray(parents, dtype=int)
    role = np.concatenate(
        [
            np.full(len(target_places), COUNT, dtype=int),
            np.full(len(lags), LAG, dtype=int),
        ]
    )
    return np.stack([rows, parent[rows], role])


def batch_rows(blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Return the rows of blocks batched together, places kept apart.

    Each block is `[place, parent, role]` (`block_rows`).
    """
    out, offset = [], 0
    for place, parent, role in blocks:
        out.append(
            np.stack(
                [
                    place + offset,
                    np.where(parent >= 0, parent + offset, -1),
                    role,
                ]
            )
        )
        offset += int(place.max()) + 1 if len(place) else 0
    return np.concatenate(out, axis=1)


PAIRS: Final = ("delays", "up", "down")
"""The kinds of row pair with a bias each (`pair_masks`)."""


def chosen(names: Iterable[str]) -> tuple[str, ...]:
    """Return the kinds of pair a run asks for, in `PAIRS` order.

    Raises
    ------
    ValueError
        If `names` repeats a kind or names one not in `PAIRS`.
    """
    names = list(names)
    unknown = sorted(set(names) - set(PAIRS))
    if unknown:
        raise ValueError(
            f"unknown series bias pairs {unknown}, not of {list(PAIRS)}"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"series bias pairs {names}: give each at most once")
    return tuple(p for p in PAIRS if p in names)


def pair_masks(
    place: Any, parent: Any, pairs: Sequence[str] = PAIRS
) -> dict[str, Any]:
    """Return each kind of row pair in `pairs`, `[rows, rows]`, by name.

    Query first: `delays`, two rows of one place, a row and itself
    apart; `up`, a child's row and its parent's; `down`, a parent's row
    and its child's. A parent of -1 links nothing.
    """
    import torch

    me = torch.eye(len(place), dtype=torch.bool, device=place.device)
    masks = {
        "delays": lambda: (place[:, None] == place[None, :]) & ~me,
        "up": lambda: (
            (parent[:, None] == place[None, :]) & (parent[:, None] >= 0)
        ),
        "down": lambda: (
            (parent[None, :] == place[:, None]) & (parent[None, :] >= 0)
        ),
    }
    return {k: masks[k]() for k in pairs}


def check_shape(shape: Sequence[int], layers: int, heads: int) -> None:
    """Refuse a bias shape that is no layout of a model's.

    `[layers, heads]` is a value per layer and head; `[layers]` one per
    layer, read by every head, as some saved adapters hold. The number
    of dimensions tells them apart, whatever the model's layers and
    heads.

    Raises
    ------
    ValueError
        If `shape` is neither.
    """
    if tuple(shape) not in {(layers, heads), (layers,)}:
        raise ValueError(
            f"a series bias of shape {tuple(shape)} fits no layout of a "
            f"model with {layers} layers of {heads} heads"
        )


def _bias_module(pairs: Sequence[str], shape: tuple[int, ...]) -> Any:
    import torch
    from torch import nn

    class SeriesBias(nn.Module):
        """Each kind of pair's bias, fp32, in one layout (`check_shape`)."""

        def __init__(self) -> None:
            super().__init__()
            self.pairs = tuple(pairs)
            self.shape = shape
            for name in self.pairs:
                zero = torch.zeros(shape, dtype=torch.float32)
                setattr(self, name, nn.Parameter(zero))

        def forward(self, layer: int) -> Any:
            """Return each pair's bias in layer `layer`.

            `[pairs, heads]`, or `[pairs]` for one value for every head.
            """
            return torch.stack([getattr(self, n)[layer] for n in self.pairs])

    return SeriesBias()


def _base(model: Any) -> Any | None:
    for module in model.modules():
        if hasattr(module, STATE):
            return module
    return None


def has_bias(model: Any) -> bool:
    """Whether a model (or a PEFT model around it) has the bias attached."""
    return _base(model) is not None


def needs_rows(model: Any) -> bool:
    """Whether a model reads each row's place and role (`assigned`).

    For its pair biases (`has_bias`) or its place scaling
    (`place_scale.installed`).
    """
    from nowcastfoundation import place_scale

    return has_bias(model) or place_scale.installed(model)


def attach(
    model: Any,
    pairs: Sequence[str] = PAIRS,
    shape: Sequence[int] | None = None,
) -> None:
    """Add a zero bias of each of `pairs` to a model.

    One value per layer and attention head for each of `pairs`, in
    fp32 whatever the model's dtype, in place of an empty bias, and the
    group attention (`group_attention.install`) if it has none. `shape`
    is a saved adapter's (`attach_for`).

    Raises
    ------
    ValueError
        If the model has a bias with pairs already, a pair is not one of
        `PAIRS`, or `shape` is no layout of the model's (`check_shape`).
    """
    from nowcastfoundation import group_attention

    if model_pairs(model):
        raise ValueError("the model already has the series bias")
    pairs = chosen(pairs) if pairs else ()
    layers, heads = model.config.num_layers, model.config.num_heads
    shape = (layers, heads) if shape is None else tuple(shape)
    check_shape(shape, layers, heads)
    module = _bias_module(pairs, shape)
    weight = next(model.input_patch_embedding.parameters())
    setattr(model, BIAS_MODULE, module.to(weight.device))
    if not hasattr(model, STATE):
        setattr(model, STATE, {"rows": None})
    if not group_attention.installed(model):
        group_attention.install(model)


@contextmanager
def assigned(model: Any, rows: Any, days: Any = None) -> Iterator[None]:
    """Give the next batches these rows' places; no-op without the bias.

    `rows` is each row's `[place, parent, role]` (`block_rows`) and `days`
    its delay, for a model with the delay layer (`delay_layer`). They
    must stay assigned through backward, which recomputes a checkpointed
    block's mask from them.
    """
    import torch

    base = _base(model)
    if base is None or rows is None:
        yield
        return
    rows = torch.as_tensor(np.asarray(rows), dtype=torch.long)
    if rows.ndim != 2 or rows.shape[0] != 3:
        raise ValueError(
            f"rows of shape {tuple(rows.shape)}: give each row's place, "
            "parent and role, [3, rows]"
        )
    state = getattr(base, STATE)
    before = dict(state)
    state["rows"] = rows
    if days is not None:
        days = torch.as_tensor(np.asarray(days), dtype=torch.float32)
    state["days"] = days
    try:
        yield
    finally:
        # Nested uses (a step around its forward) get back the outer rows.
        state.clear()
        state.update(before)


def adapter_has_bias(adapter: Path | str) -> bool:
    """Whether an adapter directory holds the series bias."""
    config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    return BIAS_MODULE in (config.get("modules_to_save") or [])


def adapter_pairs(adapter: Path | str) -> tuple[str, ...]:
    """Return the kinds of pair an adapter's series bias holds.

    Read from the names in its weights file (`adapter_model.safetensors`),
    so an adapter loads with the biases it was trained with.

    Raises
    ------
    ValueError
        If it holds a bias of a kind this module does not know.
    """
    path = Path(adapter) / "adapter_model.safetensors"
    with path.open("rb") as f:
        head = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    try:
        return pairs_in(head)
    except ValueError as error:
        raise ValueError(f"{adapter}: {error}") from None


def pairs_in(names: Iterable[str]) -> tuple[str, ...]:
    """Return the kinds of pair whose bias weights `names` name.

    Raises
    ------
    ValueError
        If a name is a bias of a kind this module does not know.
    """
    found = {
        name.rsplit(".", 1)[-1]
        for name in names
        if f".{BIAS_MODULE}." in f".{name}"
    }
    unknown = found - set(PAIRS)
    if unknown:
        raise ValueError(f"unknown series bias pairs {sorted(unknown)}")
    return tuple(p for p in PAIRS if p in found)


def adapter_shape(adapter: Path | str) -> tuple[int, ...] | None:
    """Return the shape of an adapter's bias tensors, None without any.

    Raises
    ------
    ValueError
        If its kinds of pair differ in shape.
    """
    from safetensors import safe_open

    if not adapter_has_bias(adapter):
        return None
    path = Path(adapter) / "adapter_model.safetensors"
    with safe_open(str(path), framework="pt") as f:
        shapes = {
            tuple(f.get_slice(k).get_shape())
            # safe_open is not a mapping.
            for k in f.keys()  # noqa: SIM118
            if f".{BIAS_MODULE}." in f".{k}"
        }
    if len(shapes) > 1:
        raise ValueError(f"{adapter}: series biases of shapes {sorted(shapes)}")
    return shapes.pop() if shapes else None


def attach_for(model: Any, adapter: Path | str) -> bool:
    """Attach the bias an adapter holds, with its pairs; return whether.

    In the shape the adapter holds it (`adapter_shape`), so PEFT then
    loads its trained values (`load_adapter`).
    """
    if not adapter_has_bias(adapter):
        return False
    attach(model, adapter_pairs(adapter), adapter_shape(adapter))
    return True


def model_pairs(model: Any) -> tuple[str, ...]:
    """Return the kinds of pair a model's series bias holds, or none."""
    base = _base(model)
    module = None if base is None else getattr(base, BIAS_MODULE, None)
    return module.pairs if module is not None else ()


def model_shape(model: Any) -> tuple[int, ...] | None:
    """Return the shape of a model's series bias, None without pairs."""
    base = _base(model)
    module = None if base is None else getattr(base, BIAS_MODULE, None)
    return module.shape if module is not None and module.pairs else None


def load_adapter(model: Any, adapter: Path | str) -> Any:
    """Return `model` with an adapter merged, its bias included.

    The bias is attached first when the adapter holds it, with the kinds
    of pair it holds (`adapter_pairs`), so PEFT loads its trained values;
    an adapter without it loads as before. The adapter loads onto the
    model's device, not PEFT's default (a GPU when there is one). Every
    weight in the adapter's file must reach the model (`_check_loaded`).
    """
    import warnings

    from peft import PeftModel

    from nowcastfoundation import delay_layer

    attach_for(model, adapter)
    if delay_layer.adapter_has(adapter):
        delay_layer.attach(model)
    with warnings.catch_warnings():
        # PEFT only warns when an adapter weight has no file entry.
        warnings.filterwarnings("error", message="Found missing adapter keys")
        peft_model = PeftModel.from_pretrained(
            model,
            str(adapter),
            torch_device=str(next(model.parameters()).device),
        )
    _check_loaded(peft_model, adapter, _saved_weights(adapter))
    return peft_model.merge_and_unload()


def _saved_weights(adapter: Path | str) -> dict[str, Any]:
    from safetensors.torch import load_file

    path = Path(adapter) / "adapter_model.safetensors"
    return dict(load_file(str(path)))


def _check_loaded(
    peft_model: Any, adapter: Path | str, weights: Mapping[str, Any]
) -> None:
    """Raise unless every one of an adapter's `weights` reached the model.

    PEFT drops a file entry the model has no parameter for without a
    word, as it would the bias for a model built without it.

    Raises
    ------
    ValueError
        If an adapter weight is not in the model or differs from its own.
    """
    import torch

    def plain(name: str) -> str:
        name = name.replace(".modules_to_save.default", "")
        return name.replace(".default", "")

    loaded = {
        plain(n): p
        for n, p in [
            *peft_model.named_parameters(),
            *peft_model.named_buffers(),
        ]
    }
    for key, value in weights.items():
        have = loaded.get(key)
        if have is None:
            raise ValueError(f"{adapter}: adapter weight {key} has no place")
        if not torch.equal(have.detach().cpu().to(value.dtype), value):
            raise ValueError(f"{adapter}: adapter weight {key} did not load")
