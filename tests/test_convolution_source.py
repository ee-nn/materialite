"""Check the source operator independently of path generation and grain kinetics."""

from types import SimpleNamespace as NS
import numpy as np
import pytest
from scipy.ndimage import gaussian_filter
from materialite.models.convolution_model import ConvolutionModel
from materialite.models._convolution_source import source_increment


def test_path_samples():
    model = NS(
        source_integration="midpoint",
        dt=1,
        volumetric_specific_heat=1,
        power_absorptivity=1,
        _x=NS(sub_set=np.zeros((2, 2, 2))),
        _y=NS(sub_set=0),
        _z=NS(sub_set=0),
    )
    laser = NS(
        get_power=lambda: 1,
        heat_input=lambda x, y, z: x + y,
        time_step=1,
        scan_number=[0, 0],
        layer_number=[1, 1],
        beam_power=[1, 1],
        x_pos=[1, 7],
        y_pos=[5, 3],
    )

    def value():
        return source_increment(model, laser, 0, gaussian_filter)

    np.testing.assert_equal(value(), 0)
    laser._generated_endpoints = True
    np.testing.assert_equal(value(), 2)
    for attr in ("scan_number", "layer_number", "beam_power"):
        seq = getattr(laser, attr)
        orig = seq[0]
        seq[0] = 0 if orig else 1
        np.testing.assert_equal(value(), 0)
        seq[0] = orig
    model.source_integration = "legacy"
    np.testing.assert_equal(value(), 0)
    laser.get_power = lambda: 0
    laser.heat_input = lambda *args: pytest.fail("Laser off")
    assert value() == 0


def test_invalid_method():
    with pytest.raises(ValueError, match="source_integration"):
        ConvolutionModel(source_integration="invalid")


@pytest.mark.parametrize("backend", ["cpu", "gpu", "coupled"])
@pytest.mark.parametrize("enthalpy", [False, True])
@pytest.mark.parametrize("profile", ["gaussian", "disk", "ring"])
@pytest.mark.parametrize("method", ["midpoint", "legacy"])
def test_source(backend, enthalpy, profile, method):
    xp = np
    cls = ConvolutionModel
    if backend != "cpu":
        xp = pytest.importorskip("cupy")
        try:
            if not xp.cuda.runtime.getDeviceCount():
                pytest.skip("No GPU")
        except xp.cuda.runtime.CUDARuntimeError:
            pytest.skip("CUDA unavailable")
        from materialite.models.convolution_gpu_model import ConvolutionGPUModel
        from materialite.models.convolution_microstructure_model import (
            ConvolutionMicrostructureGPUModel,
        )

        cls = (
            ConvolutionGPUModel
            if backend == "gpu"
            else ConvolutionMicrostructureGPUModel
        )
    model = cls(**({} if method == "midpoint" else {"source_integration": method}))
    assert model.source_integration == method
    model.dt = model.dx = model.thermal_diffusivity = model.volumetric_specific_heat = (
        model.power_absorptivity
    ) = 1.0
    x, y, z = np.mgrid[-6:7, -6:7, -3:1].astype(float)
    r = x * x + y * y
    a = {"gaussian": np.exp(-r / 4), "disk": r <= 9, "ring": (r >= 4) & (r <= 9)}[
        profile
    ] * np.exp(-z * z)
    laser = NS(get_power=lambda: 1, heat_input=lambda *args: xp.asarray(a))
    for name, v in zip(
        ("_x", "_y", "_z", "_temperature", "_enthalpy", "_phase"),
        (x, y, z, 300 + x * 0, 300 + x * 0, x * 0),
    ):
        setattr(model, name, NS(sub_set=xp.asarray(v)))
    if enthalpy:
        model.enth_interp = model.temp_interp = xp.array([0.0, 500.0])
        model.phase_interp = xp.array([0.0, 0.0])
        model._take_enthalpy_time_step(laser)
    else:
        model._take_temperature_time_step(laser)
    expected = (
        a
        if method == "legacy"
        else gaussian_filter(a, 1.0, mode=["constant", "constant", "reflect"])
    )
    actual = model._temperature.sub_set
    np.testing.assert_allclose(
        actual if xp is np else actual.get(), 300 + expected, atol=1e-10, rtol=1e-12
    )
