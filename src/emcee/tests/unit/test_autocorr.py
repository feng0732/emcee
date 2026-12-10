# -*- coding: utf-8 -*-

import logging

import numpy as np
import pytest

from emcee.autocorr import AutocorrError, function_1d, integrated_time

# Diagnostics must agree to at least this precision across unit changes.
SCALE_TOL = 1e-10


def get_chain(seed=1234, ndim=3, N=100000):
    np.random.seed(seed)
    a = 0.9
    x = np.empty((N, ndim))
    x[0] = np.zeros(ndim)
    for i in range(1, N):
        x[i] = x[i - 1] * a + np.random.rand(ndim)
    return x


def test_1d(seed=1234, ndim=1, N=250000):
    x = get_chain(seed=seed, ndim=ndim, N=N)
    tau = integrated_time(x)
    assert np.all(np.abs(tau - 19.0) / 19.0 < 0.2)


def test_nd(seed=1234, ndim=3, N=150000):
    x = get_chain(seed=seed, ndim=ndim, N=N)
    tau = integrated_time(x)
    assert np.all(np.abs(tau - 19.0) / 19.0 < 0.2)


def test_nd_without_walkers(seed=1234, ndim=3, N=10000):
    x = get_chain(seed=seed, ndim=ndim, N=N)
    tau1 = integrated_time(x[:, np.newaxis])
    tau2 = integrated_time(x, has_walkers=False)
    assert np.allclose(tau1, tau2)


def test_too_short(seed=1234, ndim=3, N=100):
    x = get_chain(seed=seed, ndim=ndim, N=N)
    with pytest.raises(AutocorrError):
        integrated_time(x)
    tau = integrated_time(x, quiet=True)  # NOQA


def test_autocorr_multi_works():
    np.random.seed(42)
    xs = np.random.randn(16384, 2)

    acls_multi = integrated_time(xs[:, np.newaxis])
    acls_single = np.array(
        [integrated_time(xs[:, i]) for i in range(xs.shape[1])]
    ).squeeze()

    assert np.allclose(acls_multi, acls_single)


def test_function_1d_scale_invariant():
    x = get_chain(ndim=1, N=20000)[:, 0]
    expected = function_1d(x)

    # Scales spanning the float64 overflow/underflow boundaries.
    for scale in (1e300, 1e-300, 1e200, 1e-200, 1e100, 1e-100, -7.3, 2.718):
        acf = function_1d(x * scale)
        assert np.all(np.isfinite(acf))
        assert np.max(np.abs(acf - expected)) <= SCALE_TOL


def test_integrated_time_scale_invariant():
    x = get_chain(ndim=1, N=20000)[:, 0]
    expected = integrated_time(x, quiet=True)

    for scale in (1e300, 1e-300, 1e200, 1e-200, 1e100, 1e-100):
        tau = integrated_time(x * scale, quiet=True)
        assert np.all(np.isfinite(tau))
        assert np.all(np.abs(tau - expected) / np.abs(expected) <= SCALE_TOL)


def test_per_walker_scaling_does_not_change_summary():
    # (n_step, n_walker, n_param)
    x = get_chain(ndim=4, N=20000).reshape(20000, 1, 4)
    x = np.broadcast_to(x, (20000, 3, 4)).copy()
    expected = integrated_time(x, quiet=True)

    rng = np.random.RandomState(1)
    scales = rng.choice(
        np.array(
            [1e300, 1e-300, 1e200, 1e-200, 1e100, 1e-100, 1.0, -3.14]
        ),
        size=x.shape[1],
    )
    scaled = x.copy()
    for k, scale in enumerate(scales):
        scaled[:, k, :] *= scale

    tau = integrated_time(scaled, quiet=True)
    assert np.all(np.abs(tau - expected) / np.abs(expected) <= SCALE_TOL)

    # Same property on the has_walkers=False 2-D path.
    y = get_chain(ndim=3, N=20000)
    expected_y = integrated_time(y, has_walkers=False, quiet=True)
    scaled_y = y * np.array([1e250, 1e-250, 42.0])
    tau_y = integrated_time(scaled_y, has_walkers=False, quiet=True)
    assert np.all(
        np.abs(tau_y - expected_y) / np.abs(expected_y) <= SCALE_TOL
    )


def test_no_variance_chain_is_explicitly_not_estimable(caplog):
    constant = np.ones(5000) * 42.0

    # The normalized autocorrelation function is undefined for a flat chain.
    assert np.all(np.isnan(function_1d(constant)))

    # Loud mode: a dedicated error carrying nan estimates.
    with pytest.raises(AutocorrError) as excinfo:
        integrated_time(constant)
    assert np.all(np.isnan(excinfo.value.tau))

    # Quiet mode: nan estimates plus a warning, not a silent result.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        tau = integrated_time(constant, quiet=True)
    assert np.all(np.isnan(tau))
    assert "no representable fluctuations" in caplog.text

    # Integer-dtype flat chains get the same treatment (nan needs a float).
    assert np.all(np.isnan(function_1d(np.full(100, 5, dtype=np.int64))))


def test_mixed_variance_parameters():
    x = get_chain(ndim=1, N=5000)[:, 0]
    mixed = np.empty((5000, 2))
    mixed[:, 0] = x
    mixed[:, 1] = 7.0  # no fluctuations

    with pytest.raises(AutocorrError) as excinfo:
        integrated_time(mixed, has_walkers=False)
    assert np.isfinite(excinfo.value.tau[0])
    assert np.isnan(excinfo.value.tau[1])

    tau = integrated_time(mixed, has_walkers=False, quiet=True)
    assert np.isfinite(tau[0])
    assert np.isnan(tau[1])


def test_non_finite_chain_is_not_estimable():
    bad = np.array([1.0, np.inf, 2.0, 3.0] * 25)
    assert np.all(np.isnan(function_1d(bad)))
    assert np.all(np.isnan(integrated_time(bad, quiet=True)))


def test_function_1d_preserves_floating_dtype():
    rng = np.random.RandomState(0)
    x = rng.randn(500)
    assert function_1d(x).dtype == np.float64
    assert function_1d(x.astype(np.float32)).dtype == np.float32
    assert function_1d(x.astype(np.longdouble)).dtype == np.longdouble
    # Integer inputs are promoted to float so that nan is representable.
    assert function_1d(x.astype(np.int64)).dtype == np.float64


def test_short_chain_warning_rule_still_applies(caplog):
    # A short, fluctuating chain still triggers the original rule.
    short = get_chain(ndim=3, N=100)
    with pytest.raises(AutocorrError):
        integrated_time(short)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        tau = integrated_time(short, quiet=True)
    assert "shorter than" in caplog.text

    # A short chain that is also flat reports both problems at once.
    mixed = np.empty((100, 2))
    mixed[:, 0] = get_chain(ndim=1, N=100)[:, 0]
    mixed[:, 1] = 1.0
    with pytest.raises(AutocorrError) as excinfo:
        integrated_time(mixed, has_walkers=False)
    assert np.isnan(excinfo.value.tau[1])

