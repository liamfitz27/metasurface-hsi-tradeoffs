"""Small JAX/Optax optimization loops for Fouriax parameters."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Generic, TypeVar, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax

ParamsT = TypeVar("ParamsT")
BatchT = TypeVar("BatchT")


def iter_minibatches(
    *arrays: Any,
    batch_size: int,
    seed: int | None = None,
    shuffle: bool = True,
    drop_last: bool = False,
) -> Iterator[tuple[Any, ...]]:
    """Yield aligned array minibatches for ``optimize_minibatches``."""
    if not arrays:
        raise ValueError("at least one array is required")
    if batch_size <= 0:
        raise ValueError("batch_size must be > 0")
    n_items = len(arrays[0])
    if n_items == 0:
        raise ValueError("arrays must be non-empty")
    if any(len(array) != n_items for array in arrays):
        raise ValueError("all arrays must have the same length")

    indices = np.arange(n_items)
    if shuffle:
        indices = np.random.default_rng(seed).permutation(indices)
    for start in range(0, n_items, batch_size):
        stop = min(start + batch_size, n_items)
        if drop_last and stop - start < batch_size:
            continue
        batch_indices = indices[start:stop]
        yield tuple(array[batch_indices] for array in arrays)


@dataclass
class OptimizationResult(Generic[ParamsT]):
    """Result from fixed-step optimization of a parameter pytree.

    ``best_params`` is selected from every measured state, including the final
    post-update state. Therefore ``best_step == steps`` means the final state is
    also the best state, while ``loss_history`` remains the sequence of
    pre-update measurements.
    """

    best_params: ParamsT
    final_params: ParamsT
    loss_history: list[float]
    best_loss: float
    final_loss: float
    best_step: int


@dataclass(frozen=True)
class ValidationRecord:
    """One validation measurement from minibatch optimization."""

    step: int
    epoch: int
    loss: float


@dataclass
class MinibatchOptimizationResult(Generic[ParamsT]):
    """Result from optimization over caller-provided minibatches.

    The final state is evaluated after the last update and can become
    ``best_params`` when it has the lowest validation or training loss.
    """

    best_params: ParamsT
    final_params: ParamsT
    train_loss_history: list[float]
    validation_history: list[ValidationRecord]
    best_value: float
    best_step: int
    best_epoch: int | None
    final_train_loss: float
    final_validation_loss: float | None


def _copy_pytree(value: ParamsT) -> ParamsT:
    return cast(ParamsT, jax.tree.map(lambda leaf: leaf, value))


def optimize(
    *,
    init_params: ParamsT,
    loss_fn: Callable[[ParamsT], jax.Array | jnp.ndarray],
    optimizer: optax.GradientTransformation,
    steps: int,
    jit: bool = True,
    on_step: Callable[[int, float], None] | None = None,
) -> OptimizationResult[ParamsT]:
    """Optimize a parameter pytree against a scalar loss.

    Module construction, optical forward passes, and objective definitions all
    belong in ``loss_fn``. The optimizer only manages parameters and Optax state.
    The objective is always minimized; negate a score when maximizing it.
    ``loss_history`` records pre-update losses, while the final state is
    evaluated after the last update and included in best-state selection.
    """
    if steps <= 0:
        raise ValueError("steps must be > 0")

    value_and_grad = jax.value_and_grad(loss_fn)
    if jit:
        value_and_grad = jax.jit(value_and_grad)

    params = init_params
    opt_state = optimizer.init(params)
    loss_history: list[float] = []
    best_params: ParamsT | None = None
    best_loss = float("inf")
    best_step = -1

    for step in range(steps):
        loss, grads = value_and_grad(params)
        loss_value = float(loss)
        loss_history.append(loss_value)

        if loss_value < best_loss:
            best_loss = loss_value
            best_params = _copy_pytree(params)
            best_step = step
        if on_step is not None:
            on_step(step, loss_value)

        updates, opt_state = optimizer.update(grads, opt_state, params)
        params = optax.apply_updates(params, updates)

    final_params = _copy_pytree(params)
    final_loss = float(loss_fn(params))
    if final_loss < best_loss:
        best_loss = final_loss
        best_params = _copy_pytree(params)
        best_step = steps

    if best_params is None:
        raise RuntimeError("optimization did not produce a best state")

    return OptimizationResult(
        best_params=best_params,
        final_params=final_params,
        loss_history=loss_history,
        best_loss=best_loss,
        final_loss=final_loss,
        best_step=best_step,
    )


def optimize_minibatches(
    *,
    init_params: ParamsT,
    batch_iter_fn: Callable[[int], Iterable[BatchT]],
    loss_fn: Callable[[ParamsT, BatchT], jax.Array | jnp.ndarray],
    optimizer: optax.GradientTransformation,
    epochs: int,
    validation_fn: Callable[[ParamsT], jax.Array | jnp.ndarray] | None = None,
    validation_every_epochs: int = 1,
    validation_every_steps: int = 0,
    jit: bool = True,
    on_step: Callable[[int, int, float], None] | None = None,
    on_epoch_end: Callable[[int, float, float | None], None] | None = None,
) -> MinibatchOptimizationResult[ParamsT]:
    """Optimize a parameter pytree over caller-provided minibatches.

    ``batch_iter_fn(epoch)`` controls data loading and shuffling. ``loss_fn``
    always receives a complete batch and must return one scalar. Validation is
    optional and returns one scalar loss; the best parameters are selected by
    validation loss when validation is enabled, otherwise by training loss. The
    final post-update state is evaluated before returning.
    """
    if epochs <= 0:
        raise ValueError("epochs must be > 0")
    if validation_every_epochs < 0:
        raise ValueError("validation_every_epochs must be >= 0")
    if validation_every_steps < 0:
        raise ValueError("validation_every_steps must be >= 0")

    value_and_grad = jax.value_and_grad(loss_fn)
    if jit:
        value_and_grad = jax.jit(value_and_grad)

    params = init_params
    opt_state = optimizer.init(params)
    train_loss_history: list[float] = []
    validation_history: list[ValidationRecord] = []
    best_params: ParamsT | None = None
    best_value = float("inf")
    best_step = -1
    best_epoch: int | None = None
    final_validation_loss: float | None = None
    last_validation_step: int | None = None

    def record_validation(step: int, epoch: int) -> float:
        nonlocal best_params, best_value, best_step, best_epoch
        nonlocal final_validation_loss, last_validation_step
        if validation_fn is None:
            raise RuntimeError("validation is not configured")
        if last_validation_step == step:
            assert final_validation_loss is not None
            return final_validation_loss

        validation_loss = float(validation_fn(params))
        validation_history.append(
            ValidationRecord(step=step, epoch=epoch, loss=validation_loss)
        )
        final_validation_loss = validation_loss
        last_validation_step = step
        if validation_loss < best_value:
            best_value = validation_loss
            best_params = _copy_pytree(params)
            best_step = step
            best_epoch = epoch
        return validation_loss

    step = 0
    last_batch: BatchT | None = None
    for epoch in range(epochs):
        saw_batch = False
        last_train_loss: float | None = None
        for batch in batch_iter_fn(epoch):
            saw_batch = True
            last_batch = batch
            loss, grads = value_and_grad(params, batch)
            last_train_loss = float(loss)
            train_loss_history.append(last_train_loss)

            if validation_fn is None and last_train_loss < best_value:
                best_value = last_train_loss
                best_params = _copy_pytree(params)
                best_step = step
                best_epoch = epoch

            if on_step is not None:
                on_step(epoch, step, last_train_loss)

            updates, opt_state = optimizer.update(grads, opt_state, params)
            params = optax.apply_updates(params, updates)

            if (
                validation_fn is not None
                and validation_every_steps > 0
                and (step + 1) % validation_every_steps == 0
            ):
                record_validation(step, epoch)
            step += 1

        if not saw_batch:
            raise ValueError(f"batch_iter_fn produced no batches for epoch {epoch}")
        assert last_train_loss is not None

        epoch_validation_loss: float | None = None
        if (
            validation_fn is not None
            and validation_every_epochs > 0
            and (epoch + 1) % validation_every_epochs == 0
        ):
            epoch_validation_loss = record_validation(step - 1, epoch)
        if on_epoch_end is not None:
            on_epoch_end(epoch, last_train_loss, epoch_validation_loss)

    if not train_loss_history:
        raise RuntimeError("optimization did not run any training steps")

    if last_batch is None:
        raise RuntimeError("optimization did not retain the final training batch")
    final_train_loss = float(loss_fn(params, last_batch))

    if validation_fn is not None:
        if last_validation_step != step:
            record_validation(step, epochs - 1)
    elif final_train_loss < best_value:
        best_value = final_train_loss
        best_params = _copy_pytree(params)
        best_step = step
        best_epoch = epochs - 1

    if best_params is None:
        raise RuntimeError("optimization did not produce a best state")

    return MinibatchOptimizationResult(
        best_params=best_params,
        final_params=_copy_pytree(params),
        train_loss_history=train_loss_history,
        validation_history=validation_history,
        best_value=best_value,
        best_step=best_step,
        best_epoch=best_epoch,
        final_train_loss=final_train_loss,
        final_validation_loss=final_validation_loss,
    )


__all__ = [
    "MinibatchOptimizationResult",
    "OptimizationResult",
    "ValidationRecord",
    "iter_minibatches",
    "optimize",
    "optimize_minibatches",
]
