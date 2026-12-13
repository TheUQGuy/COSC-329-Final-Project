"""Tests for scripts/download_oulad.py.

No test touches the network: Kaggle and the UCI download are replaced with fakes
that return small, known archives. The docstring of each test says what behaviour
it protects.
"""
import io
import sys
import types
import zipfile

import pytest

import download_oulad as dl

REAL_DOWNLOAD = dl.download_with_resume


@pytest.fixture
def raw_dir(tmp_path, monkeypatch):
    """Send the script's output to an empty temporary data/raw folder."""
    d = tmp_path / "raw"
    monkeypatch.setattr(dl, "RAW_DIR", d)
    return d


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Safety net: if a test forgets to fake the UCI download, fail fast instead of going online."""
    def blocked(url, dest, attempts=5):
        raise OSError("network disabled in tests")
    monkeypatch.setattr(dl, "download_with_resume", blocked)


def fake_kagglehub(monkeypatch, folder=None, error=None):
    """Install a stand-in kagglehub module that returns `folder` or raises `error`."""
    def dataset_download(name):
        assert name == dl.KAGGLE_DATASET
        if error:
            raise error
        return str(folder)
    monkeypatch.setitem(sys.modules, "kagglehub", types.SimpleNamespace(dataset_download=dataset_download))


def zip_bytes(files):
    """Build an in-memory zip from {name: bytes}."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_does_nothing_if_all_files_already_present(raw_dir, monkeypatch):
    """Re-running the script after a successful download doesn't download again."""
    raw_dir.mkdir()
    for f in dl.EXPECTED:
        (raw_dir / f).write_text("x\n")
    fake_kagglehub(monkeypatch, error=AssertionError("should not be called"))
    assert dl.main() == 0


def test_kaggle_files_are_found_in_subfolders_regardless_of_case(raw_dir, tmp_path, monkeypatch):
    """Kaggle uploads may nest the CSVs in a subfolder or change their case. All seven are still
    found and copied to data/raw/ under their standard names."""
    kaggle = tmp_path / "kaggle" / "anonymisedData"
    kaggle.mkdir(parents=True)
    for f in dl.EXPECTED:
        (kaggle / f.upper()).write_text(f"{f}\n")
    fake_kagglehub(monkeypatch, folder=tmp_path / "kaggle")

    assert dl.main() == 0
    assert sorted(p.name for p in raw_dir.iterdir()) == sorted(dl.EXPECTED)
    assert (raw_dir / "vle.csv").read_text() == "vle.csv\n"


def test_kaggle_zip_is_unpacked(raw_dir, tmp_path, monkeypatch):
    """If the Kaggle download is a zip of the CSVs, it is unpacked before copying."""
    kaggle = tmp_path / "kaggle"
    kaggle.mkdir()
    (kaggle / "oulad.zip").write_bytes(zip_bytes({f: b"x\n" for f in dl.EXPECTED}))
    fake_kagglehub(monkeypatch, folder=kaggle)

    assert dl.main() == 0
    assert not dl.missing_files()


def test_falls_back_to_uci_when_kaggle_fails(raw_dir, monkeypatch):
    """If Kaggle errors (no network, needs a login), the UCI mirror is tried. UCI nests the CSVs
    inside a second zip, which is unpacked too."""
    fake_kagglehub(monkeypatch, error=RuntimeError("401 Unauthorized"))
    inner = zip_bytes({f: b"x\n" for f in dl.EXPECTED})

    def fake_download(url, dest, attempts=5):
        assert url == dl.UCI_URL
        dest.write_bytes(zip_bytes({"anonymisedData.zip": inner}))
    monkeypatch.setattr(dl, "download_with_resume", fake_download)

    assert dl.main() == 0
    assert not dl.missing_files()


def test_uci_fills_in_files_kaggle_was_missing(raw_dir, tmp_path, monkeypatch):
    """If Kaggle only has some of the files, success is only reported once UCI supplies the rest."""
    kaggle = tmp_path / "kaggle"
    kaggle.mkdir()
    for f in dl.EXPECTED[:-1]:
        (kaggle / f).write_text("x\n")
    fake_kagglehub(monkeypatch, folder=kaggle)
    monkeypatch.setattr(dl, "download_with_resume",
                        lambda url, dest, attempts=5: dest.write_bytes(zip_bytes({dl.EXPECTED[-1]: b"x\n"})))

    assert dl.main() == 0
    assert not dl.missing_files()


def test_reports_failure_when_every_source_fails(raw_dir, monkeypatch, capsys):
    """If no source works, the script exits with code 1 and says which files are still missing."""
    fake_kagglehub(monkeypatch, error=RuntimeError("offline"))

    def broken(url, dest, attempts=5):
        raise OSError("offline")
    monkeypatch.setattr(dl, "download_with_resume", broken)

    assert dl.main() == 1
    assert "still missing" in capsys.readouterr().out


class FakeResponse(io.BytesIO):
    """Mimics the object urllib returns: readable bytes plus an HTTP status."""
    def __init__(self, data, status):
        super().__init__(data)
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class DropsHalfway(io.BytesIO):
    """A response that sends part of the file and then loses the connection."""
    status = 200

    def read(self, *args):
        data = super().read(*args)
        if not data:
            raise ConnectionResetError("connection lost")
        return data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def real_download(monkeypatch):
    """Undo the no_network fixture for tests that exercise download_with_resume itself
    (they fake urlopen instead, so they still never go online)."""
    monkeypatch.setattr(dl, "download_with_resume", REAL_DOWNLOAD)


def test_download_resumes_after_connection_drop(tmp_path, monkeypatch, real_download):
    """The UCI download that failed for you (IncompleteRead) is retried, and the retry asks the
    server only for the missing bytes (an HTTP Range request) instead of starting over."""
    full = b"0123456789" * 10
    requests = []

    def fake_urlopen(req, timeout):
        requests.append(req.get_header("Range"))
        if len(requests) == 1:
            return DropsHalfway(full[:40])
        start = int(req.get_header("Range").split("=")[1].rstrip("-"))
        return FakeResponse(full[start:], status=206)

    monkeypatch.setattr(dl.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    dest = tmp_path / "oulad.zip"
    dl.download_with_resume("https://example.test/oulad.zip", dest)

    assert dest.read_bytes() == full
    assert requests == [None, "bytes=40-"]


def test_download_restarts_if_server_ignores_resume(tmp_path, monkeypatch, real_download):
    """If the server ignores the Range request and sends the whole file again (status 200),
    the partial file is overwritten rather than appended to, so the zip isn't corrupted."""
    full = b"abcdefghij" * 10
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(1)
        return DropsHalfway(full[:30]) if len(calls) == 1 else FakeResponse(full, status=200)

    monkeypatch.setattr(dl.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    dest = tmp_path / "oulad.zip"
    dl.download_with_resume("https://example.test/oulad.zip", dest)

    assert dest.read_bytes() == full


def test_download_gives_up_after_all_attempts(tmp_path, monkeypatch, real_download):
    """A download that keeps failing stops after the given number of attempts and raises the error."""
    calls = []

    def always_fails(req, timeout):
        calls.append(1)
        raise OSError("offline")

    monkeypatch.setattr(dl.urllib.request, "urlopen", always_fails)
    monkeypatch.setattr(dl.time, "sleep", lambda s: None)
    with pytest.raises(OSError):
        dl.download_with_resume("https://example.test/oulad.zip", tmp_path / "x.zip", attempts=3)
    assert len(calls) == 3
