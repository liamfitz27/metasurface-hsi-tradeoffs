"""fouriax package."""

from fouriax import analysis, optim
from fouriax import optics as _optics
from fouriax.fft import fftconvolve
from fouriax.optics import __all__ as _OPTICS_EXPORTS

# Re-export the canonical optics surface without maintaining a second import
# list here.
globals().update({name: getattr(_optics, name) for name in _OPTICS_EXPORTS})

# ``fouriax.optics.__all__`` is the canonical optics export list.  The root
# package adds only the two convenience modules and the FFT helper.
__all__ = ["analysis", "optim", "fftconvolve", *_OPTICS_EXPORTS]
