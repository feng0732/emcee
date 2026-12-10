# -*- coding: utf-8 -*-
"""Regression tests for resuming sequential Gaussian proposals.

A ``GaussianMove(mode="sequential")`` keeps a counter selecting which
coordinate is updated on each step. That counter used to live only on the
move object, so rebuilding the sampler from a saved ``State`` reset it to
zero and produced a different path even when the random state was restored.
The counter is now checkpointed in ``State.move_state`` and restored into a
fresh move, so a cut at any position reproduces the uninterrupted run
(exact coordinates and acceptance decisions).
"""

import copy
import pickle

import numpy as np
import pytest

from emcee import EnsembleSampler, State, backends
from emcee.moves import GaussianMove

__all__ = [
    "test_sequential_resume_from_copied_state",
    "test_sequential_resume_backend_restart",
    "test_vector_resume_is_unchanged",
    "test_sequential_index_is_checkpointed",
]


def normal_log_prob(params):
    return -0.5 * np.sum(params**2)


class _RecordingBackend(backends.Backend):
    """Backend that stores the per-step acceptance flags."""

    def __init__(self):
        super(_RecordingBackend, self).__init__()
        self.step_accepted = []

    def save_step(self, state, accepted):
        self.step_accepted.append(np.array(accepted, dtype=bool))
        super(_RecordingBackend, self).save_step(state, accepted)


def _initial_state(nwalkers, ndim, seed):
    coords = np.random.RandomState(seed + 1).randn(nwalkers, ndim)
    random_state = np.random.RandomState(seed).get_state()
    return State(coords, random_state=random_state)


def _make_sampler(nwalkers, ndim, cov, mode, backend):
    return EnsembleSampler(
        nwalkers,
        ndim,
        normal_log_prob,
        moves=GaussianMove(cov, mode=mode),
        backend=backend,
    )


def _reference_run(nwalkers, ndim, cov, total, seed, mode="sequential"):
    backend = _RecordingBackend()
    sampler = _make_sampler(nwalkers, ndim, cov, mode, backend)
    sampler.run_mcmc(_initial_state(nwalkers, ndim, seed), total)
    return (
        backend.get_chain(),
        backend.accepted.copy(),
        backend.step_accepted,
    )


@pytest.mark.parametrize("copy_mode", ["deepcopy", "pickle", "identity"])
@pytest.mark.parametrize("cut", [1, 2, 3, 5, 7])
@pytest.mark.parametrize(
    "cov",
    [
        0.5,  # isotropic scalar proposal
        0.5 * np.ones(3),  # axis-aligned diagonal proposal
    ],
)
def test_sequential_resume_from_copied_state(cov, cut, copy_mode):
    nwalkers, ndim, total, seed = 4, 3, 12, 617
    ref_chain, ref_accepted, ref_steps = _reference_run(
        nwalkers, ndim, cov, total, seed
    )

    # First segment: run `cut` steps, then save/copy the state.
    backend1 = _RecordingBackend()
    sampler1 = _make_sampler(nwalkers, ndim, cov, "sequential", backend1)
    cut_state = sampler1.run_mcmc(_initial_state(nwalkers, ndim, seed), cut)

    if copy_mode == "deepcopy":
        saved = copy.deepcopy(cut_state)
    elif copy_mode == "pickle":
        saved = pickle.loads(pickle.dumps(cut_state))
    else:
        saved = cut_state

    # The old sampler (and its move) must not be needed anymore.
    del sampler1, cut_state

    # Rebuild an independent sampler with a brand-new move and resume.
    backend2 = _RecordingBackend()
    sampler2 = _make_sampler(nwalkers, ndim, cov, "sequential", backend2)
    sampler2.run_mcmc(saved, total - cut)

    chain = np.concatenate(
        [backend1.get_chain(), backend2.get_chain()], axis=0
    )
    accepted = backend1.accepted + backend2.accepted

    # Every post-cut coordinate must match the continuous path to within
    # the required one-part-in-a-trillion tolerance (in practice exactly).
    assert chain.shape == ref_chain.shape
    assert np.max(np.abs(chain - ref_chain)) <= 1e-12

    # Cumulative acceptance counts are unchanged by the cut.
    assert np.array_equal(accepted, ref_accepted)

    # Every individual post-cut acceptance decision is identical.
    assert len(backend2.step_accepted) == len(ref_steps) - cut
    for got, expected in zip(backend2.step_accepted, ref_steps[cut:]):
        assert np.array_equal(got, expected)


@pytest.mark.parametrize("backend_factory", backends.get_test_backends())
@pytest.mark.parametrize("cut", [1, 3, 5])
def test_sequential_resume_backend_restart(backend_factory, cut):
    nwalkers, ndim, total, seed = 4, 3, 10, 618
    cov = 0.5 * np.ones(ndim)
    ref_chain, ref_accepted, _ = _reference_run(
        nwalkers, ndim, cov, total, seed
    )

    with backend_factory() as backend:
        sampler1 = _make_sampler(nwalkers, ndim, cov, "sequential", backend)
        sampler1.run_mcmc(_initial_state(nwalkers, ndim, seed), cut)
        del sampler1

        # A rebuilt sampler attached to the same initialized backend picks
        # up both the random state and the sequential coordinate counter.
        sampler2 = _make_sampler(nwalkers, ndim, cov, "sequential", backend)
        sampler2.run_mcmc(None, total - cut)

        chain = backend.get_chain()
        assert chain.shape == ref_chain.shape
        assert np.max(np.abs(chain - ref_chain)) <= 1e-12
        assert np.array_equal(backend.accepted, ref_accepted)


def test_vector_resume_is_unchanged():
    nwalkers, ndim, total, seed = 4, 3, 10, 619
    cov = 0.5 * np.ones(ndim)
    ref_chain, ref_accepted, ref_steps = _reference_run(
        nwalkers, ndim, cov, total, seed, mode="vector"
    )

    cut = 4
    backend1 = backends.Backend()
    sampler1 = _make_sampler(nwalkers, ndim, cov, "vector", backend1)
    cut_state = sampler1.run_mcmc(_initial_state(nwalkers, ndim, seed), cut)
    # Vector proposals have no cross-step coordinate state.
    assert sampler1._moves[0].get_state() is None
    assert cut_state.move_state == [None]

    backend2 = _RecordingBackend()
    sampler2 = _make_sampler(nwalkers, ndim, cov, "vector", backend2)
    sampler2.run_mcmc(copy.deepcopy(cut_state), total - cut)

    chain = np.concatenate(
        [backend1.get_chain(), backend2.get_chain()], axis=0
    )
    assert np.array_equal(chain, ref_chain)
    assert np.array_equal(backend1.accepted + backend2.accepted, ref_accepted)
    for got, expected in zip(backend2.step_accepted, ref_steps[cut:]):
        assert np.array_equal(got, expected)


def test_sequential_index_is_checkpointed():
    ndim = 3
    move = GaussianMove(0.5 * np.ones(ndim), mode="sequential")
    rng = np.random.RandomState(0)
    x0 = np.zeros((2, ndim))

    for step in range(7):
        state = move.get_state()
        assert state == {"index": step % ndim}
        move.get_proposal(x0, rng)

    # A fresh move restored from the checkpoint continues at dimension
    # 7 % 3 == 1, whereas a freshly constructed move starts at 0.
    fresh = GaussianMove(0.5 * np.ones(ndim), mode="sequential")
    assert fresh.get_state() is not None
    fresh.set_state(move.get_state())
    assert fresh.get_proposal.index == 7 % ndim

    # And the restored counter selects the same coordinate on the next
    # call as the original move.
    rng_a = np.random.RandomState(123)
    rng_b = np.random.RandomState(123)
    x_a, _ = move.get_proposal(x0, rng_a)
    x_b, _ = fresh.get_proposal(x0, rng_b)
    assert np.array_equal(x_a, x_b)
