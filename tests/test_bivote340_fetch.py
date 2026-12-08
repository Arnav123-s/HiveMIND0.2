"""Transfer checks use an in-process HTTP server, including real Range replies."""
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest

from training.experiments.bivote340 import fetch as transfer


@pytest.fixture
def server():
    data = b"abcdef" * 400000
    calls = []
    mode = {"ignore_range": False, "wrong_range": False, "truncate_once": False}

    class Handler(BaseHTTPRequestHandler):
        def do_HEAD(self):
            calls.append(("HEAD", None))
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()

        def do_GET(self):
            requested = self.headers.get("Range")
            calls.append(("GET", requested))
            start = int(requested[6:-1]) if requested and not mode["ignore_range"] else 0
            self.send_response(206 if start else 200)
            if start:
                self.send_header("Content-Range",
                                 f"bytes {start + int(mode['wrong_range'])}-{len(data)-1}/{len(data)}")
            self.send_header("Content-Length", str(len(data)-start))
            self.end_headers()
            if mode["truncate_once"]:
                mode["truncate_once"] = False
                self.wfile.write(data[start:start + transfer.BLOCK + 1024])
                self.wfile.flush()
                self.close_connection = True
            else:
                self.wfile.write(data[start:])

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_port}/file", data, calls, mode
    finally:
        httpd.shutdown()
        thread.join()
        httpd.server_close()


@pytest.mark.parametrize("ignore_range", [False, True])
def test_fetch_resumes_and_verified_rerun_is_network_free(server, tmp_path, ignore_range):
    url, data, calls, mode = server
    mode["ignore_range"] = ignore_range
    dest = tmp_path / "file"
    transfer.partial_path(dest).write_bytes(data[:100])
    pin = {"sha256": hashlib.sha256(data).hexdigest()}
    transfer.download(url, dest, pin)
    assert dest.read_bytes() == data
    assert ("GET", "bytes=100-") in calls
    calls.clear()
    transfer.download(url, dest, pin)
    assert calls == []
    assert transfer.verify(dest, pin)["size"] == len(data)


def test_corrupt_complete_file_redownloads(server, tmp_path):
    url, data, calls, _ = server
    dest = tmp_path / "file"
    transfer.download(url, dest, {})
    dest.write_bytes(b"x" * len(data))
    with pytest.raises(RuntimeError, match="digest"):
        transfer.verify(dest, {})
    calls.clear()
    transfer.download(url, dest, {})
    assert ("GET", None) in calls
    assert dest.read_bytes() == data


def test_bad_range_never_appends(server, tmp_path):
    url, data, _, mode = server
    mode["wrong_range"] = True
    dest = tmp_path / "file"
    part = transfer.partial_path(dest)
    part.write_bytes(data[:100])
    with pytest.raises(RuntimeError, match="Content-Range"):
        transfer.download(url, dest, {}, attempts=1)
    assert part.read_bytes() == data[:100]
    assert not dest.exists()


def test_pinned_size_and_digest_rejected(server, tmp_path):
    url, data, _, _ = server
    with pytest.raises(RuntimeError, match="size"):
        transfer.download(url, tmp_path / "size", {"size": len(data)+1}, attempts=1)
    with pytest.raises(RuntimeError, match="digest"):
        transfer.download(url, tmp_path / "digest", {"sha256": "0"*64}, attempts=1)
    assert not (tmp_path / "digest").exists()


def test_local_copy_resumes_and_validates(tmp_path):
    data = b"local file"
    src, dest = tmp_path / "input", tmp_path / "sources" / "file"
    src.write_bytes(data)
    dest.parent.mkdir()
    transfer.partial_path(dest).write_bytes(data[:3])
    pin = {"sha256": hashlib.sha256(data).hexdigest()}
    transfer.copy_local(src, dest, pin)
    assert dest.read_bytes() == data
    src.unlink()
    transfer.copy_local(src, dest, pin)
    assert transfer.verify(dest, pin)["sha256"] == pin["sha256"]


def test_interrupted_response_retries_from_saved_bytes(server, tmp_path, monkeypatch):
    url, data, calls, mode = server
    mode["truncate_once"] = True
    monkeypatch.setattr(transfer.time, "sleep", lambda _: None)
    dest = tmp_path/"file"
    transfer.download(url, dest, {"sha256": hashlib.sha256(data).hexdigest()}, attempts=2)
    assert dest.read_bytes() == data
    assert ("GET", f"bytes={transfer.BLOCK}-") in calls
