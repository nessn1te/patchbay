"""ComfyUI backend against a stand-in ComfyUI server (local routes, and Comfy Cloud's /api + key + redirect)."""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from patchbay.api import create_app
from patchbay.config import Settings

PNG = b"\x89PNG\r\n\x1a\nfake"


class FakeComfy:
    def __init__(self, cloud: bool):
        self.cloud, self.prompts, self.view_headers = cloud, [], []
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _json(self, obj, code=200):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def _path(self):
                p = urlparse(self.path)
                path = p.path
                if fake.cloud:
                    if self.headers.get("X-API-Key") != "k" and not path.startswith("/signed"):
                        self._json({"error": "no key"}, 401)
                        return None, None
                    path = path.removeprefix("/api")
                return path, parse_qs(p.query)

            def do_GET(self):
                path, q = self._path()
                if path is None:
                    return
                if path == "/object_info/LoraLoader":
                    self._json({"LoraLoader": {"input": {"required": {"lora_name": [["fyre.safetensors", "furl.safetensors"], {}]}}}})
                elif path.startswith("/history/"):
                    pid = path.split("/")[-1]
                    self._json({pid: {"status": {"status_str": "success", "completed": True},
                                      "outputs": {"9": {"images": [{"filename": f"{pid}.png", "subfolder": "", "type": "output"}]}}}})
                elif path == "/view":
                    fake.view_headers.append(self.headers.get("X-API-Key"))
                    if fake.cloud:
                        self.send_response(302)
                        self.send_header("Location", f"http://127.0.0.1:{fake.port}/signed/{q['filename'][0]}")
                        self.end_headers()
                    else:
                        self._send_png()
                elif path.startswith("/signed/"):
                    fake.view_headers.append(self.headers.get("X-API-Key"))
                    self._send_png()
                else:
                    self._json({}, 404)

            def _send_png(self):
                self.send_response(200)
                self.send_header("content-length", str(len(PNG)))
                self.end_headers()
                self.wfile.write(PNG)

            def do_POST(self):
                path, _ = self._path()
                if path is None:
                    return
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                fake.prompts.append(body["prompt"])
                self._json({"prompt_id": f"p{len(fake.prompts)}", "number": 0, "node_errors": {}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture(params=[False, True], ids=["local", "cloud"])
def comfy(request, tmp_path):
    fake = FakeComfy(cloud=request.param)
    s = Settings(backend="comfy+mock", output_dir=tmp_path / "out", patch_dir=tmp_path / "patches",
                 comfy_url=f"http://127.0.0.1:{fake.port}", comfy_api_key="k" if request.param else None)
    yield fake, s
    fake.server.shutdown()


def wait(c, job_id):
    for _ in range(200):
        j = c.get(f"/v1/jobs/{job_id}").json()
        if j["state"] not in ("queued", "running"):
            return j
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_comfy_runs_saved_workflow_with_patch_and_base(comfy):
    fake, s = comfy
    with TestClient(create_app(s)) as c:
        assert c.get("/v1/patches").json()["image"] == ["furl", "fyre"]  # LoRAs ComfyUI has, by name
        assert c.get("/healthz").json()["backends"]["image"]["backend"] == "comfy"
        ids = [c.post("/v1/images", json={"prompt": "fyre on a cliff", "seed": 42, "patch": p, "strength": 0.8}).json()["id"]
               for p in ("fyre", None)]
        jobs = [wait(c, i) for i in ids]
        assert [j["state"] for j in jobs] == ["done", "done"], jobs
        assert c.get(jobs[0]["output_url"]).content == PNG

    patched, base = fake.prompts
    assert patched["10"]["inputs"]["lora_name"] == "fyre.safetensors"
    assert patched["10"]["inputs"]["strength_model"] == 0.8      # typed, not the string "{{strength}}"
    assert patched["3"]["inputs"]["seed"] == base["3"]["inputs"]["seed"] == 42
    assert patched["6"]["inputs"]["text"] == "fyre on a cliff"
    assert base["10"]["inputs"]["strength_model"] == 0.0         # no patch = LoRA all the way down
    assert "_comment" not in patched
    if fake.cloud:  # the key goes to Comfy Cloud, never to the signed download URL
        assert fake.view_headers[::2] == ["k", "k"] and fake.view_headers[1::2] == [None, None]


def test_comfy_unknown_patch_is_404(comfy):
    _, s = comfy
    with TestClient(create_app(s)) as c:
        r = c.post("/v1/images", json={"prompt": "x", "patch": "nope"})
        assert r.status_code == 404
