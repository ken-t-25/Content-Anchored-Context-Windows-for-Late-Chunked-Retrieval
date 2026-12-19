import pytest
from strata import crossover


def test_reweighting():
    assert crossover(.02,-.01)==pytest.approx(1/3)
    assert crossover(-.02,.01)==pytest.approx(1/3)
    assert crossover(.02,.01)==""
    assert crossover(0,0)==""
