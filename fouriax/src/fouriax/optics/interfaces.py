from __future__ import annotations

from abc import ABC, abstractmethod

from fouriax.optics.field import Field


class OpticalLayer(ABC):
    """Base interface for field-to-field optical transformations.

    Subclasses must implement :meth:`forward`, which receives a
    :class:`~fouriax.Field` and returns a transformed ``Field`` with
    the same grid and spectrum (unless the layer explicitly changes them).

    Override :meth:`validate_for` to add layer-specific compatibility
    checks (e.g. domain or polarisation requirements).
    """

    @abstractmethod
    def forward(self, field: Field) -> Field:
        """Apply this layer's optical transformation to ``field``.

        Args:
            field: Input optical field to transform.

        Returns:
            Transformed field. Subclasses should preserve batch axes,
            wavelength axes, and metadata unless the layer explicitly changes
            them.
        """

    def validate_for(self, field: Field) -> None:
        """Check that *field* is compatible with this layer.

        The default implementation validates the field itself.  Subclasses
        should call ``super().validate_for(field)`` and add any
        layer-specific checks such as domain, polarization, or shape
        requirements.
        """
        field.validate()
