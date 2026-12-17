"""Source integration shared by the NumPy and CuPy convolution models."""

import numpy as np


def validate_integration(method):
    if method not in ("legacy", "midpoint"):
        raise ValueError("source_integration must be 'legacy' or 'midpoint'")
    return method


def source_increment(model, laser, sigma, gaussian_filter):
    """Return the absorbed increment in K, before enthalpy interpolation.

    Imported paths prescribe a source sample per interval. Generated scan paths
    contain endpoints, so translate the evaluation grid by half the displacement
    within a continuous powered scan. Never interpolate across a turn or layer.
    """
    if laser.get_power() <= 0.0001:
        return 0.0
    x, y, z = model._x.sub_set, model._y.sub_set, model._z.sub_set
    midpoint = model.source_integration == "midpoint"
    if midpoint and getattr(laser, "_generated_endpoints", False):
        i = laser.time_step
        if (
            i > 0
            and laser.beam_power[i - 1] > 0.0001
            and laser.scan_number[i] == laser.scan_number[i - 1]
            and laser.layer_number[i] == laser.layer_number[i - 1]
        ):
            x = x + 0.5 * (laser.x_pos[i] - laser.x_pos[i - 1])
            y = y + 0.5 * (laser.y_pos[i] - laser.y_pos[i - 1])

    increment = (
        model.dt
        / model.volumetric_specific_heat
        * model.power_absorptivity
        * laser.heat_input(x, y, z)
    )
    if not midpoint or np.isscalar(increment):
        return increment
    return gaussian_filter(
        increment,
        sigma / np.sqrt(2.0),
        mode=["constant", "constant", "reflect"],
        cval=0.0,
    )
