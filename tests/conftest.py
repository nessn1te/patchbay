import socket
import threading
import time

import pytest
import uvicorn

from patchbay.api import create_app
from patchbay.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(backend="mock", output_dir=tmp_path / "out", patch_dir=tmp_path / "patches",
                    presets_file=tmp_path / "presets" / "mine.json")


@pytest.fixture
def live_api(settings):
    """Run the real API (mock backend) on a free port, like it runs in Docker."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(5)
