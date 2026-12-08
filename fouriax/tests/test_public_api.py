import fouriax as fx


def test_pruned_symbols_are_not_root_exports():
    assert not hasattr(fx, "AngularGrid")
    assert not hasattr(fx, "IncoherentLayer")
    assert not hasattr(fx, "IncoherentImager")
    assert not hasattr(fx, "build_na_mask")


def test_kspace_propagator_remains_available():
    from fouriax.optics import KSpacePropagator

    assert KSpacePropagator is fx.KSpacePropagator


def test_psf_imager_remains_available():
    from fouriax.optics import PSFImager

    assert PSFImager is fx.PSFImager


def test_layer_parameter_introspection_is_removed():
    layer = fx.PhaseMask(phase_map_rad=0.0)
    module = fx.OpticalModule(layers=(layer,))

    assert not hasattr(layer, "parameters")
    assert not hasattr(module, "parameters")
