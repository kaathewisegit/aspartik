import pytest

from aspartik.b3.priors import Distribution
from aspartik.distributions import Exponential, Uniform
from aspartik.phylo.parameters import Real


def test_distribution_probability():
    dist = Exponential(1.0)

    prior = Distribution(Real(2.0), dist)
    assert prior.probability() == pytest.approx(dist.ln_pdf(2.0))
    assert prior.probability() == pytest.approx(-2.0)


def test_distribution_is_changed():
    param = Real(2.0)
    prior = Distribution(param, Uniform(0, 10))

    assert not prior.is_changed()

    param.set(3.0)
    assert prior.is_changed()
