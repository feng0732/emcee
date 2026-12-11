# -*- coding: utf-8 -*-
"""Regression tests for the initial-state independence check.

The decision made by :func:`emcee.walkers_independent` must be invariant to
translating the whole walker cloud by a large constant vector and to
rescaling individual dimensions (a change of units).  It must also stay
free of numerical overflow on legitimate finite coordinates, while genuine
linear dependence (constant dimensions, too few walkers, projected clouds)
is still rejected and the ``EnsembleSampler`` entry point keeps enforcing
the check.
"""

import numpy as np
import pytest

from emcee import EnsembleSampler, walkers_independent


def _normal_log_prob(params):
    return -0.5 * np.sum(params**2)


@pytest.mark.parametrize("nwalkers, ndim", [(10, 2), (20, 5), (30, 10)])
def test_independent_random_cloud(nwalkers, ndim):
    rng = np.random.default_rng(nwalkers * 100 + ndim)
    assert walkers_independent(rng.standard_normal((nwalkers, ndim)))


@pytest.mark.parametrize(
    "nwalkers, ndim, offset",
    [
        (10, 2, 1e3),
        (10, 2, 1e12),
        (20, 5, 1e10),
        (20, 5, 1e13),
        (30, 10, 1e14),
    ],
)
def test_translation_invariance_float64(nwalkers, ndim, offset):
    rng = np.random.default_rng(0)
    coords = rng.standard_normal((nwalkers, ndim))
    assert walkers_independent(coords)
    shifted = coords + np.ones((nwalkers, ndim)) * offset
    assert np.all(np.isfinite(shifted))
    assert walkers_independent(shifted) == walkers_independent(coords)


@pytest.mark.parametrize("offset, spread", [(1e15, 1e2), (1e16, 1e3)])
def test_large_translation_with_representable_perturbations(offset, spread):
    # At these absolute magnitudes the float64 spacing is O(0.1-1), so the
    # inter-walker perturbations are scaled up to stay well resolved.
    rng = np.random.default_rng(1)
    coords = rng.standard_normal((30, 10)) * spread
    shifted = coords + offset
    assert np.all(np.isfinite(shifted))
    assert walkers_independent(coords)
    assert walkers_independent(shifted)


@pytest.mark.parametrize(
    "offset",
    [1e5, 1e10, 1e14, 1e16, 0.1 / np.finfo(np.longdouble).eps],
)
def test_translation_invariance_longdouble(offset):
    rng = np.random.default_rng(2)
    coords = rng.standard_normal((30, 10)).astype(np.longdouble)
    shifted = coords + np.longdouble(offset)
    assert np.all(np.isfinite(shifted))
    assert walkers_independent(coords)
    assert walkers_independent(shifted)


def test_per_dimension_unit_scaling_invariance():
    rng = np.random.default_rng(3)
    nwalkers, ndim = 30, 10
    coords = rng.standard_normal((nwalkers, ndim))
    scales = np.array(
        [1e300, 1e-300, 1e200, 1e-200, 1e100, 1e-100, 1e10, 1e-10, 1.0, 1e50]
    )
    scaled = coords * scales[None, :]
    assert np.all(np.isfinite(scaled))
    assert walkers_independent(coords)
    assert walkers_independent(scaled)


def test_combined_translation_and_scaling_invariance():
    rng = np.random.default_rng(4)
    coords = rng.standard_normal((30, 10))
    scales = np.array(
        [1e200, 1e-200, 1e100, 1e-100, 1e50, 1e-50, 1e10, 1e-10, 1.0, 1e3]
    )
    transformed = (coords + 1e14) * scales[None, :]
    assert np.all(np.isfinite(transformed))
    assert walkers_independent(coords)
    assert walkers_independent(transformed)


@pytest.mark.parametrize(
    "offset, spread",
    [
        (1e308, 1e295),
        (1e308, 1e296),
        (1e307, 1e292),
        (1e306, 1e290),
        (1e300, 1e285),
    ],
)
def test_extreme_finite_coordinates_do_not_overflow(offset, spread):
    # Every entry is a finite float64 and the cloud is a well-conditioned
    # random cloud with a large common offset; the internal reductions must
    # not overflow and the check must accept it.
    rng = np.random.default_rng(5)
    coords = offset + rng.standard_normal((30, 10)) * spread
    assert np.all(np.isfinite(coords))
    assert walkers_independent(coords)


@pytest.mark.parametrize("value", [0.0, 1.0, 1e10, 1e18, 1e20 + 123456789.0])
def test_constant_dimension_at_any_coordinate_is_rejected(value):
    rng = np.random.default_rng(6)
    coords = rng.standard_normal((30, 10))
    coords[:, 0] = value
    assert np.all(np.isfinite(coords))
    assert not walkers_independent(coords)


def test_all_equal_walkers_rejected_after_shift_and_scale():
    coords = np.ones((30, 10))
    transformed = (coords + 1e10) * np.array([1e200, 1e-200] + [1.0] * 8)[
        None, :
    ]
    assert np.all(np.isfinite(transformed))
    assert not walkers_independent(transformed)


def test_projected_cloud_rejected_at_ordinary_coordinates():
    rng = np.random.default_rng(7)
    nwalkers, ndim = 30, 10
    coords = rng.standard_normal((nwalkers, ndim))
    direction = rng.standard_normal(ndim)
    direction /= np.sqrt(np.sum(direction**2))
    coords -= (
        np.sum(direction[None, :] * coords, axis=1)[:, None]
        * direction[None, :]
    )
    assert not walkers_independent(coords)


@pytest.mark.parametrize("nwalkers, ndim", [(10, 11), (2, 3)])
def test_too_few_walkers_rejected(nwalkers, ndim):
    rng = np.random.default_rng(8)
    assert not walkers_independent(rng.standard_normal((nwalkers, ndim)))


def test_non_finite_coordinates_rejected():
    coords = np.random.default_rng(9).standard_normal((10, 2))
    coords[0, 0] = np.inf
    assert not walkers_independent(coords)
    coords[0, 0] = np.nan
    assert not walkers_independent(coords)


def test_check_does_not_mutate_input():
    coords = np.random.default_rng(10).standard_normal((10, 2))
    original = coords.copy()
    walkers_independent(coords)
    np.testing.assert_array_equal(coords, original)


def test_sampler_accepts_large_offset_initial_state():
    rng = np.random.default_rng(11)
    nwalkers, ndim = 20, 3
    coords = rng.standard_normal((nwalkers, ndim)) + 1e14
    sampler = EnsembleSampler(nwalkers, ndim, _normal_log_prob)
    # This must not raise the "large condition number" initialization error.
    sampler.run_mcmc(coords, 2)
    assert sampler.get_chain().shape == (2, nwalkers, ndim)


def test_sampler_still_rejects_dependent_initial_state():
    sampler = EnsembleSampler(8, 3, _normal_log_prob)
    with pytest.raises(ValueError, match="large condition number"):
        sampler.run_mcmc(np.ones((8, 3)), 1)


def test_sampler_check_can_be_skipped_for_dependent_state():
    sampler = EnsembleSampler(8, 3, _normal_log_prob)
    # The existing escape hatch must keep working.
    sampler.run_mcmc(np.ones((8, 3)), 1, skip_initial_state_check=True)
