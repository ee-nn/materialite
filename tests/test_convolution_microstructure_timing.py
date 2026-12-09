from types import SimpleNamespace

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from materialite.models.convolution_microstructure_model import (
    ConvolutionMicrostructureGPUModel,
    _seed_numba_rngs,
)


def capture_step(spins, radius, dt, *, undercooling=2.0):
    model = ConvolutionMicrostructureGPUModel
    zeros = np.zeros(1)
    return model._determine_solidifying_sites(
        np.array([1]),
        np.array([1, 1]),
        np.array([[1], [0]]),
        spins,
        np.ones((2, 1)),
        radius,
        np.array([undercooling]),
        np.zeros((2, 3)),
        zeros,
        zeros,
        zeros,
        np.zeros((3, 3)),
        np.eye(3),
        np.zeros((3, 3)),
        1.0,
        1.0,
        0.5,
        dt,
    )


def test_capture_integrates_elapsed_seconds_and_waits_for_a_solid_neighbor():
    spins = np.array([0, 0], dtype=np.int32)
    for increments in ((0.25,), (0.125, 0.125)):
        radius = np.zeros(2)
        for dt in increments:
            _, distance, status, captured = capture_step(spins, radius, dt)
            radius[1] = distance[0]
            assert status[0] == 1
            assert not captured[0]
        assert radius[1] == 0.5

        # The neighboring grain becomes available at the capture threshold.
        solidified, distance, status, captured = capture_step(
            np.array([1, 0], dtype=np.int32), radius, 0.0
        )
        assert captured[0]
        assert solidified[0] == 1
        assert status[0] == 0
        assert distance[0] == 0.0


def test_potts_carries_fractional_attempts_across_thermal_steps():
    model = ConvolutionMicrostructureGPUModel(K_0=1.0, K_MC=1.0, Q=0.0)
    model.dx = 2.0
    model.dt = 0.25
    model._fractional_potts_attempts = 0.0
    # With Q=0, this is 0.25 attempts per step for the four sites.
    assert [model._potts_attempts(1000.0, 4) for _ in range(4)] == [0, 0, 0, 1]
    assert model._fractional_potts_attempts == 0.0
    model.dt = 1.0
    assert model._potts_attempts(1000.0, 4) == 1
    assert model._potts_attempts(0.0, 4) == 0


def test_batched_mobility_gate_preserves_the_proposal_rate():
    _seed_numba_rngs(42)
    # Each site proposes its own spin, so the count measures the mobility gate.
    spins = np.array([1, 2, 0, 3])
    mobility = np.array([0.1, 0.2, 1.0, 0.0])
    _, successful, _ = ConvolutionMicrostructureGPUModel._do_neighbor_flips(
        spins,
        mobility,
        np.arange(4).reshape(-1, 1),
        np.ones(4, dtype=int),
        100_000,
        spins.size,
        None,
        0,
        0.66,
    )
    # The molten site contributes zero and the remaining probabilities sum to .3.
    assert 7000 < successful < 8000


@pytest.fixture
def cuda_device():
    try:
        gpu_available = cp.is_available()
    except cp.cuda.runtime.CUDARuntimeError:
        gpu_available = False
    if not gpu_available:
        pytest.skip("CUDA device required for GPU model integration")


@pytest.mark.usefixtures("cuda_device")
def test_potts_step_uses_hottest_solid_and_normalizes_mobility(monkeypatch):
    model = ConvolutionMicrostructureGPUModel(K_0=0.1, K_MC=1.0)
    shape = (3, 1, 1)
    model.dx = 1e-5
    model.dt = 0.01
    model._fractional_potts_attempts = 0.0
    model._temperature = SimpleNamespace(
        sub_set=cp.array([600, 1200, 4000.0]).reshape(shape)
    )
    model._solidification = SimpleNamespace(sub_set=cp.array([0, 0, 2]).reshape(shape))
    model._spin = SimpleNamespace(sub_vector=np.array([1, 2, 0]))
    model.sub_neighbors = model.sub_num_neighbors = None

    def check_flips(spins, mobility, _, __, attempts, num_points, *rest):
        expected = num_points * model.dt * model.K_0 / model.dx**2
        expected *= np.exp(-model.Q / (8.314 * 1200.0))
        assert attempts == int(expected) > 0
        assert mobility[0] < 1
        assert mobility[1] == 1
        return spins, 0, []

    monkeypatch.setattr(model, "_do_neighbor_flips", check_flips)
    model._take_microstructure_time_step()


@pytest.mark.usefixtures("cuda_device")
def test_remelting_clears_partial_capture_distance():
    model = ConvolutionMicrostructureGPUModel()
    temperature = cp.full((3, 3, 3), model.melt_temperature - 100)
    temperature[1, 1, 1] = model.melt_temperature
    status = cp.zeros_like(temperature)
    status[1, 1, 1] = 1
    model._temperature = SimpleNamespace(sub_set=temperature)
    model._solidification = SimpleNamespace(sub_set=status)
    model._spin = SimpleNamespace(sub_vector=np.ones(27, dtype=np.int32))
    model._grab_distance = SimpleNamespace(sub_vector=np.full(27, 5e-6))

    model._update_liquid_and_mushy_sites()

    assert status[1, 1, 1] == 2
    assert model._spin.sub_vector[13] == 0
    assert model._grab_distance.sub_vector[13] == 0.0
