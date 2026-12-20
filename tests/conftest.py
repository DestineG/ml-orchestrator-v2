from threading import Thread

import pytest

from ml_orch_v2.storage_server import server


@pytest.fixture
def http_root(tmp_path):
    with server(tmp_path / "bucket") as service:
        worker = Thread(target=service.serve_forever, args=(0.02,))
        worker.start()
        try:
            yield f"http://127.0.0.1:{service.server_port}"
        finally:
            service.shutdown()
            worker.join()
