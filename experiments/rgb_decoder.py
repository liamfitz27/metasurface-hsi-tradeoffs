"""CNN decoder of the end-to-end RGB experiment (Fig. 3(c,d), Table I).

Shared by `rgb_e2e_cnn.py`, which trains it, and `evaluate_rgb_e2e.py`, which
evaluates saved runs; the parameter tree of saved runs depends on this layout.
"""

from __future__ import annotations

import jax.numpy as jnp
from flax import linen as nn


class RGBReconCNN(nn.Module):
    base_channels: int = 32

    @nn.compact
    def __call__(self, mono: jnp.ndarray) -> jnp.ndarray:
        if mono.ndim == 3:
            x = mono[..., None]
        else:
            x = mono

        x1 = nn.relu(nn.Conv(self.base_channels, (7, 7), padding="SAME")(x))
        x2 = nn.relu(nn.Conv(self.base_channels * 2, (5, 5), padding="SAME")(x1))
        x3 = nn.relu(nn.Conv(self.base_channels * 4, (3, 3), padding="SAME")(x2))
        x4 = nn.relu(nn.Conv(self.base_channels * 8, (3, 3), padding="SAME")(x3))

        y = nn.relu(nn.Conv(self.base_channels * 8, (3, 3), padding="SAME")(x4))
        y = nn.relu(nn.Conv(self.base_channels * 4, (3, 3), padding="SAME")(y))
        y = nn.relu(nn.Conv(self.base_channels * 2, (3, 3), padding="SAME")(y))
        y = nn.relu(nn.Conv(self.base_channels, (5, 5), padding="SAME")(y))

        rgb_logits = nn.Conv(3, (7, 7), padding="SAME")(y)
        rgb_logits = (
            rgb_logits
            + 0.1 * nn.Conv(3, (1, 1), padding="SAME")(x1)
            + 0.1 * nn.Conv(3, (1, 1), padding="SAME")(x2)
        )
        return rgb_logits.astype(jnp.float32)
