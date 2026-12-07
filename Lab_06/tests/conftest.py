import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# put src/ on the path so `import main` works
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture(scope="module")
def client():
    import main

    # the `with` block is what runs the lifespan (loads the model)
    with TestClient(main.app) as c:
        yield c
