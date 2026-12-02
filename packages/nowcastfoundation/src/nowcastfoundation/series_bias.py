# Copyright (c) 2026 The bdbv-hub-modelling authors. MIT licence, see LICENSE.
r"""Attention bias that ties a place's series together and to its parent.

Chronos-2's group attention has no series identity, so in the ragged
layout's joint block it cannot tell which place a lag series belongs to.
This adds learned biases to the group attention scores of every encoder
layer, per head, one for each kind of row pair (`pair_masks`): a row and
another of its place's delays group (its daily count row and its lag
rows, one daily series at each stage of reporting), $b_\text{delays}$;
directed, a place's aggregate row (its 7-day sums, weekly or 3-day
totals) reading its delays group, $b_\text{agg\_of}$; a child's row and
its parent's (`parents_of`), $b_\text{up}$; and a parent's row and its
child's, $b_\text{down}$. A daily or lag row reading its aggregate row
gets no bias. The biases start at zero, so a model with them starts
exactly as base Chronos-2, are kept in fp32, and need no codes, no table
and no scale, for any number of places.

Checkpoints trained with one bias for every pair of rows of a place,
`same`, load with it read as `delays` (`READ_AS`). Their `same` also
covered the pairs of a place's aggregate row and its daily rows, either
way round; read as `delays`, those pairs get no bias, so on blocks with
aggregate rows such a checkpoint does not forecast as it did when it was
trained. On blocks without them it does.

Chronos-2's encoder builds one additive group mask, `(time, 1, q, k)`
over the batch axis (`Chronos2Encoder._construct_and_invert_group_time_mask`),
which each layer's `GroupSelfAttention` adds to its scores. `attach`
wraps each layer's group attention to add its layer's bias to that mask,
from the rows' places, parents and roles (`row_roles`) set by
`assigned`, a few time steps at a time (`CHUNK_ELEMENTS`), so the
`(time, heads, q, k)` sum is never held whole. Rows are the ragged
layout's order: the targets, then each place's lags in turn
(`row_places`); rows that Chronos-2 repeats for long horizons
repeat their place. The biases train beside the LoRA adapter as one of
PEFT's `modules_to_save`, so they are saved in, and loaded from, the
adapter's files.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Final

import numpy as np

__all__ = [
    "AGGREGATE",
    "BIAS_MODULE",
    "COUNT",
    "COUNTRIES",
    "LAG",
    "PAIRS",
    "READ_AS",
    "adapter_has_bias",
    "adapter_pairs",
    "assigned",
    "attach",
    "attach_for",
    "batch_rows",
    "block_rows",
    "chosen",
    "has_bias",
    "load_adapter",
    "model_pairs",
    "pair_masks",
    "pairs_in",
    "parents_of",
    "row_places",
    "row_roles",
]

BIAS_MODULE: Final = "series_bias"
"""Name of the bias module, PEFT's `modules_to_save` entry."""

CHUNK_ELEMENTS = 2**24
"""Most elements of the mask plus bias built at once in a layer's group
attention (64 MB in fp32): the time steps are taken in chunks of this
many `heads x rows x rows`. Group attention is independent across time
steps, so the chunks give the same outputs, and each chunk's mask is one
contiguous tensor, which lets PyTorch's memory-efficient attention
kernel run where the device has one."""

_STATE: Final = "_series_bias_state"
"""Attribute of a model with the bias holding the next batch's rows."""


COUNTRIES: Final = ("CD", "DE")
"""Codes of the whole country (BDBV, Germany): the parent of a place with
no nearer parent in its block."""


def row_places(n_targets: int, n_covariates: int) -> np.ndarray:
    """Return the place of each row of a ragged block.

    Rows are the `n_targets` targets, then each place's lag series in
    turn, `n_covariates // n_targets` per place.

    Raises
    ------
    ValueError
        If the covariates do not split evenly over the places.
    """
    if n_covariates % n_targets:
        raise ValueError(
            f"{n_covariates} covariates do not split over {n_targets} places"
        )
    lags = n_covariates // n_targets
    return np.concatenate(
        [np.arange(n_targets), np.repeat(np.arange(n_targets), lags)]
    )


COUNT: Final = 0
"""Role of a place's daily count row, its first target row."""

AGGREGATE: Final = 1
"""Role of a place's aggregate row (7-day sums, weekly or 3-day totals):
any target row of a place after its first."""

LAG: Final = 2
"""Role of a lag series row."""


def row_roles(target_places: Sequence[int], n_covariates: int) -> np.ndarray:
    """Return the role of each row of a block (`COUNT`, `AGGREGATE`, `LAG`).

    The targets are at `target_places`; a place's first target row is
    its daily counts and any later one its period totals, as
    `forecaster.layout_block` and `finetune.training_block` lay them out.
    Then `n_covariates` lag rows.
    """
    seen: set[int] = set()
    roles = []
    for p in target_places:
        roles.append(AGGREGATE if int(p) in seen else COUNT)
        seen.add(int(p))
    return np.concatenate(
        [np.asarray(roles, dtype=int), np.full(n_covariates, LAG, dtype=int)]
    )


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

    The targets are at `target_places` (indices into `parents`; a place
    may have more than one target row, as its daily counts and its period
    totals), then each place's lags in turn, `n_covariates` in all. A
    parent is -1 for none; roles are `row_roles`.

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
    role = row_roles(target_places, n_covariates)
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


PAIRS: Final = ("delays", "agg_of", "up", "down")
"""The biases, one per kind of pair (`pair_masks`), in its order."""

_SAVED_ONLY: Final = "self_"
"""A row and itself: loaded with an adapter that holds it, never made."""

READ_AS: Final = {"same": "delays"}
"""Biases loaded with an adapter that holds them, never made, and the
pairs each is read on: `same`, of checkpoints with one bias for every
pair of rows of a place, is read as `delays`."""

_KNOWN: Final = (_SAVED_ONLY, *READ_AS, *PAIRS)


def chosen(names: Iterable[str]) -> tuple[str, ...]:
    """Return the kinds of pair a run asks for, in `PAIRS` order.

    Raises
    ------
    ValueError
        If `names` is empty, repeats a kind or names one not in `PAIRS`.
    """
    names = list(names)
    unknown = sorted(set(names) - set(PAIRS))
    if unknown:
        raise ValueError(
            f"unknown series bias pairs {unknown}, not of {list(PAIRS)}"
        )
    if not names or len(set(names)) != len(names):
        raise ValueError(
            f"series bias pairs {names}: give each of {list(PAIRS)} at most "
            "once, and at least one"
        )
    return tuple(p for p in PAIRS if p in names)


def pair_masks(
    place: Any, parent: Any, role: Any, pairs: Sequence[str] = PAIRS
) -> dict[str, Any]:
    """Return each kind of row pair in `pairs`, `[rows, rows]`, by name.

    Query first, from each row's place, parent and role (`row_roles`).
    `delays`, two rows of a place's delays group, its daily count row and
    its lag rows, either way round; `agg_of`, a place's aggregate row
    (query) and a row of its delays group (key), never the other way
    round; `up`, a child's row and its parent's; and `down`, a parent's
    row and its child's. A parent of -1 links nothing. A name in
    `READ_AS` gets the pairs it is read on.
    """
    import torch

    me = torch.eye(len(place), dtype=torch.bool, device=place.device)
    own = (place[:, None] == place[None, :]) & ~me
    daily = role != AGGREGATE
    up = (parent[:, None] == place[None, :]) & (parent[:, None] >= 0)
    masks = {
        "delays": own & daily[:, None] & daily[None, :],
        "agg_of": own & ~daily[:, None] & daily[None, :],
        "up": up,
        "down": up.T,
        _SAVED_ONLY: me,
    }
    return {k: masks[READ_AS.get(k, k)] for k in pairs}


def _bias_module(n_layers: int, n_heads: int, pairs: Sequence[str]) -> Any:
    import torch
    from torch import nn

    class SeriesBias(nn.Module):
        """Per layer and head, the bias of each kind of row pair, fp32."""

        def __init__(self) -> None:
            super().__init__()
            self.pairs = tuple(pairs)
            for name in self.pairs:
                zero = torch.zeros(n_layers, n_heads, dtype=torch.float32)
                setattr(self, name, nn.Parameter(zero))

        def forward(self, layer: int, masks: dict[str, Any]) -> Any:
            """Return layer `layer`'s bias, `[heads, rows, rows]`, fp32."""
            out = 0
            for name in self.pairs:
                out = (
                    out
                    + getattr(self, name)[layer][:, None, None] * masks[name]
                )
            return out

    return SeriesBias()


def _base(model: Any) -> Any | None:
    for module in model.modules():
        if hasattr(module, _STATE):
            return module
    return None


def has_bias(model: Any) -> bool:
    """Whether a model (or a PEFT model around it) has the bias attached."""
    return _base(model) is not None


def attach(model: Any, pairs: Sequence[str] = PAIRS) -> None:
    """Add a zero bias to a Chronos-2 model and wrap its group attention.

    One bias per kind of pair in `pairs` (`PAIRS`, or those an adapter
    holds, `adapter_pairs`, which may be read as another, `READ_AS`).

    Each `GroupSelfAttention`'s attention adds its layer's bias to the
    group mask, from the rows set by `assigned`, over chunks of time steps
    (`CHUNK_ELEMENTS`). A block recomputed in backward (gradient
    checkpointing) recomputes the bias from the same rows, so they must
    stay assigned until backward is done; the bias is then never held per
    layer between forward and backward. While training, each chunk is
    recomputed in backward (`torch.utils.checkpoint`) unless `assigned`
    is told to keep it, so autograd holds only its inputs and not the
    chunk's mask plus bias; the gradients are the same either way.
    """
    from chronos.chronos2.layers import AttentionOutput, GroupSelfAttention

    if has_bias(model):
        raise ValueError("the model already has the series bias")
    config = model.config
    weight = next(model.input_patch_embedding.parameters())
    unknown = set(pairs) - set(_KNOWN)
    if unknown:
        raise ValueError(f"unknown series bias pairs: {sorted(unknown)}")
    module = _bias_module(config.num_layers, config.num_heads, pairs)
    # Kept in fp32 whatever the model's dtype; cast where it is added.
    setattr(model, BIAS_MODULE, module.to(weight.device))
    setattr(model, _STATE, {"rows": None, "checkpoint": True})
    groups = [m for m in model.modules() if isinstance(m, GroupSelfAttention)]
    if len(groups) != config.num_layers:
        raise ValueError(
            f"{len(groups)} group attention layers, not {config.num_layers}"
        )

    def wrap(layer: int, attention: Any) -> Callable[..., Any]:
        forward = attention.forward

        def biased(
            hidden_states: Any, mask: Any, *args: Any, **kwargs: Any
        ) -> Any:
            import torch
            from torch.utils.checkpoint import checkpoint

            state = getattr(model, _STATE)
            rows = state["rows"]
            if rows is None:
                return forward(hidden_states, mask, *args, **kwargs)
            # Group attention runs along the rows: (time, rows, d_model).
            n_rows, n = hidden_states.shape[1], rows.shape[-1]
            if n_rows % n:
                raise ValueError(f"{n_rows} rows but places for {n}")
            rows = rows.to(hidden_states.device).repeat_interleave(
                n_rows // n, dim=-1
            )
            module = getattr(model, BIAS_MODULE)
            place, parent, role = rows
            bias = module(layer, pair_masks(place, parent, role, module.pairs))
            bias = bias[None].to(mask.dtype)
            steps = hidden_states.shape[0]
            size = max(1, CHUNK_ELEMENTS // bias[0].numel())

            def run(hidden: Any, chunk: Any) -> Any:
                return forward(hidden, chunk + bias, *args, **kwargs)

            def part(t: int) -> Any:
                hidden = hidden_states[t : t + size]
                chunk = mask[t : t + size] if mask.shape[0] > 1 else mask
                if state["checkpoint"] and torch.is_grad_enabled():
                    # Backward rebuilds the chunk's mask plus bias rather
                    # than keeping it.
                    return checkpoint(run, hidden, chunk, use_reentrant=False)
                return run(hidden, chunk)

            if size >= steps:
                return part(0)
            parts = [part(t) for t in range(0, steps, size)]
            weights = [p.attn_weights for p in parts]
            return AttentionOutput(
                hidden_states=torch.cat([p.hidden_states for p in parts]),
                attn_weights=(
                    torch.cat(weights) if weights[0] is not None else None
                ),
            )

        return biased

    for layer, group in enumerate(groups):
        attention = group.self_attention
        attention.forward = wrap(layer, attention)


@contextmanager
def assigned(model: Any, rows: Any, checkpoint: bool = True) -> Iterator[None]:
    """Give the next batches these rows' places; no-op without the bias.

    `rows` is each row's `[place, parent, role]` (`block_rows`).

    With `checkpoint`, the group attention's chunks are recomputed in
    backward rather than held (`attach`), which needs less memory for the
    same gradients. The rows must stay assigned through backward, which
    recomputes a checkpointed block's bias from them.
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
    state = getattr(base, _STATE)
    before = state["rows"], state["checkpoint"]
    state["rows"] = rows
    state["checkpoint"] = checkpoint
    try:
        yield
    finally:
        # Nested uses (a step around its forward) get back the outer rows.
        state["rows"], state["checkpoint"] = before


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
    unknown = found - set(_KNOWN)
    if unknown:
        raise ValueError(f"unknown series bias pairs {sorted(unknown)}")
    return tuple(p for p in _KNOWN if p in found)


def attach_for(model: Any, adapter: Path | str) -> bool:
    """Attach the bias an adapter holds, with its pairs; return whether.

    So PEFT then loads the adapter's trained values (`load_adapter`, or
    an unmerged `PeftModel.from_pretrained`).
    """
    if not adapter_has_bias(adapter):
        return False
    attach(model, adapter_pairs(adapter))
    return True


def model_pairs(model: Any) -> tuple[str, ...]:
    """Return the kinds of pair a model's series bias holds, or none."""
    base = _base(model)
    return getattr(base, BIAS_MODULE).pairs if base is not None else ()


def load_adapter(model: Any, adapter: Path | str) -> Any:
    """Return Chronos-2 `model` with an adapter merged, its bias included.

    The bias is attached first when the adapter holds it, with the kinds
    of pair it holds (`adapter_pairs`), so PEFT loads its trained values;
    an adapter without it loads as before. The adapter loads onto the
    model's device, not PEFT's default (a GPU when there is one). Every
    weight in the adapter's file must reach the model (`_check_loaded`).
    """
    import warnings

    from peft import PeftModel

    attach_for(model, adapter)
    with warnings.catch_warnings():
        # PEFT only warns when an adapter weight has no file entry.
        warnings.filterwarnings("error", message="Found missing adapter keys")
        peft_model = PeftModel.from_pretrained(
            model,
            str(adapter),
            torch_device=str(next(model.parameters()).device),
        )
    _check_loaded(peft_model, adapter)
    return peft_model.merge_and_unload()


def _check_loaded(peft_model: Any, adapter: Path | str) -> None:
    """Raise unless every weight in an adapter's file reached the model.

    PEFT drops a file entry the model has no parameter for without a
    word, as it would the bias for a model built without it.

    Raises
    ------
    ValueError
        If an adapter weight is not in the model or differs from the file.
    """
    import torch
    from safetensors.torch import load_file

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
    for key, value in load_file(
        str(Path(adapter) / "adapter_model.safetensors")
    ).items():
        have = loaded.get(key)
        if have is None:
            raise ValueError(f"{adapter}: adapter weight {key} has no place")
        if not torch.equal(have.detach().cpu().to(value.dtype), value):
            raise ValueError(f"{adapter}: adapter weight {key} did not load")
