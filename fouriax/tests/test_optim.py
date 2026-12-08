from __future__ import annotations

import numpy as np
import optax
import pytest
from jax import numpy as jnp

from fouriax.optim import iter_minibatches, optimize, optimize_minibatches


def test_iter_minibatches_preserves_alignment_and_seed() -> None:
    x = np.arange(6)
    y = x + 100

    first = list(iter_minibatches(x, y, batch_size=2, seed=5))
    second = list(iter_minibatches(x, y, batch_size=2, seed=5))

    assert len(first) == 3
    for first_batch, second_batch in zip(first, second, strict=True):
        np.testing.assert_array_equal(first_batch[0], second_batch[0])
        np.testing.assert_array_equal(first_batch[1], first_batch[0] + 100)


def test_iter_minibatches_rejects_empty_and_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="arrays must be non-empty"):
        list(iter_minibatches(np.empty((0, 2)), batch_size=2))
    with pytest.raises(ValueError, match="batch_size must be > 0"):
        list(iter_minibatches(np.arange(2), batch_size=0))


def test_optimize_returns_best_and_final_parameters() -> None:
    result = optimize(
        init_params=jnp.array(0.0),
        loss_fn=lambda params: (params - 2.0) ** 2,
        optimizer=optax.sgd(0.1),
        steps=5,
        jit=False,
    )

    assert result.best_step == 5
    assert len(result.loss_history) == 5
    np.testing.assert_allclose(np.asarray(result.best_params), np.asarray(result.final_params))
    assert result.best_loss == pytest.approx(float((result.best_params - 2.0) ** 2))
    assert result.final_loss == pytest.approx(result.best_loss)


def test_optimize_minibatches_selects_best_validation_parameters() -> None:
    train = jnp.asarray([0.0, 1.0, 2.0, 3.0])
    validation = jnp.asarray([0.5, 1.5])

    def batches(epoch: int):
        del epoch
        return iter_minibatches(train, batch_size=2, shuffle=False)

    def loss_fn(params: jnp.ndarray, batch: tuple[jnp.ndarray]) -> jnp.ndarray:
        (batch_values,) = batch
        return jnp.mean((params - batch_values) ** 2)

    result = optimize_minibatches(
        init_params=jnp.array(0.0),
        batch_iter_fn=batches,
        loss_fn=loss_fn,
        optimizer=optax.sgd(0.1),
        epochs=2,
        validation_fn=lambda params: jnp.mean((params - validation) ** 2),
        jit=False,
    )

    assert result.validation_history
    assert result.final_validation_loss is not None
    assert result.best_value == pytest.approx(
        min(record.loss for record in result.validation_history)
    )
    assert result.validation_history[-1].step == len(result.train_loss_history)
    assert result.final_validation_loss == pytest.approx(
        float(jnp.mean((result.final_params - validation) ** 2))
    )
