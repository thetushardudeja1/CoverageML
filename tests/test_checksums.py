"""The data files are those with which the reference results were calculated."""
import hashlib
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def test_checksums():
    listed = dict(reversed(line.split("  ")) for line in (DATA / "SHA256SUMS").read_text().splitlines())
    files = {p.relative_to(DATA).as_posix(): p for p in DATA.rglob("*") if p.suffix in (".csv", ".npz")}
    assert set(files) == set(listed)
    for name, path in files.items():
        content = path.read_bytes()
        if path.suffix == ".csv":
            content = content.replace(b"\r\n", b"\n")      # git may change the line ends on Windows
        assert hashlib.sha256(content).hexdigest() == listed[name], name
