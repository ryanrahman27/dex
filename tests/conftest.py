import pytest

from taku_live.runtime import Runtime
from taku_live.scene import compile_scene
from taku_live.sim import World


@pytest.fixture(scope="session")
def model():
    return compile_scene()


@pytest.fixture
def rt(model):
    return Runtime(world=World(42, model))
