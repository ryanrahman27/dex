import pytest

from dex.runtime import Runtime
from dex.scene import compile_scene
from dex.sim import World


@pytest.fixture(scope="session")
def model():
    return compile_scene()


@pytest.fixture
def rt(model):
    return Runtime(world=World(42, model))
