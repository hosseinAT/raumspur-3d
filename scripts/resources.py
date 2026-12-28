"""Explicit, checksum-verified downloads of optional public test resources."""

import hashlib
from argparse import ArgumentParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from raumspur.indoor import CHECKSUMS, REPO, VERSION
from raumspur.validation import REDWOOD_SHA, REDWOOD_URL


def get(url, dest, digest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"{dest} already exists with other contents")
        return
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        h = hashlib.sha256()
        with urlopen(url, timeout=100) as stream, name.open("wb") as target:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                h.update(chunk)
                target.write(chunk)
        if h.hexdigest() != digest:
            raise ValueError("Resource validation failed")
        name.replace(dest)
    finally:
        name.unlink(missing_ok=True)
    print("Verified", dest)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=["redwood", "indoor"])
    parser.add_argument("--root", type=Path, default=Path("runtime"))
    args = parser.parse_args()
    if args.asset == "redwood":
        get(REDWOOD_URL, args.root / "redwood.zip", REDWOOD_SHA)
    else:
        for name, sha in CHECKSUMS.items():
            get(
                f"https://huggingface.co/{REPO}/resolve/{VERSION}/{name}",
                args.root / "indoor" / name,
                sha,
            )


if __name__ == "__main__":
    main()
