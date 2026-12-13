from aspartik.b3.priors import Bound
from aspartik.phylo.parameters import Real


def test_bound_real():
    param = Real(2.0)
    prior = Bound(param, 0, 10)

    assert prior.probability() == 0.0

    param.set(20.0)
    assert prior.probability() == float("-inf")

    param.set(-2)
    assert prior.probability() == float("-inf")

    param.set(1)
    assert prior.probability() == 0.0

    # borders
    param.set(0)
    assert prior.probability() == 0.0
    param.set(10)
    assert prior.probability() == float("-inf")


def test_bound_is_changed():
    param = Real(2.0)
    prior = Bound(param, 0, 10)

    assert not prior.is_changed()

    param.set(3.0)
    assert prior.is_changed()
