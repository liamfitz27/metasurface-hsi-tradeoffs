"""Core optics data models."""

from fouriax.linop import LinearOperator
from fouriax.optics.field import Field, Intensity
from fouriax.optics.grid import Grid, Spectrum
from fouriax.optics.imaging import PSFImager
from fouriax.optics.interfaces import OpticalLayer
from fouriax.optics.layers import (
    AmplitudeMask,
    ComplexMask,
    FourierTransform,
    InverseFourierTransform,
    KSpaceAmplitudeMask,
    KSpaceComplexMask,
    KSpacePhaseMask,
    OpticalModule,
    PhaseMask,
    ThinLens,
)
from fouriax.optics.meta_atoms import MetaAtomInterpolationLayer, MetaAtomLibrary
from fouriax.optics.normalization import normalize_array
from fouriax.optics.polarization import JonesMatrixLayer, KJonesMatrixLayer
from fouriax.optics.propagation import (
    ASMPropagator,
    KSpacePropagator,
    RSPropagator,
    critical_distance_um,
    plan_propagation,
    recommend_nyquist_grid,
    select_propagator_method,
)
from fouriax.optics.readouts import field_readout, integrate_intensity, intensity_readout
from fouriax.optics.sensors import DetectorArray

__all__ = [
    "LinearOperator",
    "Field",
    "Intensity",
    "Grid",
    "Spectrum",
    "field_readout",
    "intensity_readout",
    "integrate_intensity",
    "OpticalLayer",
    "OpticalModule",
    "PhaseMask",
    "AmplitudeMask",
    "ComplexMask",
    "FourierTransform",
    "InverseFourierTransform",
    "KSpacePhaseMask",
    "KSpaceAmplitudeMask",
    "KSpaceComplexMask",
    "JonesMatrixLayer",
    "KJonesMatrixLayer",
    "ThinLens",
    "PSFImager",
    "normalize_array",
    "DetectorArray",
    "MetaAtomLibrary",
    "MetaAtomInterpolationLayer",
    "ASMPropagator",
    "RSPropagator",
    "KSpacePropagator",
    "plan_propagation",
    "critical_distance_um",
    "select_propagator_method",
    "recommend_nyquist_grid",
]
