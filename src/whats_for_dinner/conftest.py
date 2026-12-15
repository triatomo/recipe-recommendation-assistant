import pytest


@pytest.fixture
def anyio_backend() -> str:
    # anyio would otherwise also run every async test on trio, which is not installed
    return "asyncio"
