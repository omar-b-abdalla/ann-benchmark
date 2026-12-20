"""Download SIFT1M from the TEXMEX corpus and unpack it into data/sift.

Usage:
    uv run python scripts/download_sift.py --size-only   # print the server's byte size, no download
    uv run python scripts/download_sift.py               # download, unpack, verify

The archive is fetched over anonymous FTP (the link given on http://corpus-texmex.irisa.fr/).
After unpacking, the four files are checked against their known byte sizes.
"""

import argparse
import ftplib
import sys
import tarfile
from pathlib import Path

FTP_HOST = "ftp.irisa.fr"
FTP_PATH = "/local/texmex/corpus/sift.tar.gz"

# Known sizes of the unpacked files: n_rows * 4 * (d + 1) bytes.
EXPECTED_BYTES = {
    "sift_base.fvecs": 516_000_000,  # 1,000,000 x (1 + 128) x 4
    "sift_query.fvecs": 5_160_000,  # 10,000 x (1 + 128) x 4
    "sift_groundtruth.ivecs": 4_040_000,  # 10,000 x (1 + 100) x 4
    "sift_learn.fvecs": 51_600_000,  # 100,000 x (1 + 128) x 4
}


def remote_size_bytes() -> int:
    """Ask the FTP server for the size of the archive.

    Returns:
        Size of sift.tar.gz in bytes, as reported by the server's SIZE command.
    """
    with ftplib.FTP(FTP_HOST, timeout=60) as ftp:
        ftp.login()  # anonymous
        ftp.voidcmd("TYPE I")  # binary mode; SIZE is only exact in binary mode
        size = ftp.size(FTP_PATH)
    if size is None:
        raise RuntimeError(f"server did not report a size for {FTP_PATH}")
    return size


def download(archive_path: Path, expected_bytes: int) -> None:
    """Download the archive and check that the received byte count matches the server's size.

    Args:
        archive_path: Where to write sift.tar.gz.
        expected_bytes: Size reported by the server; a shorter file means a broken transfer.
    """
    received = 0
    with ftplib.FTP(FTP_HOST, timeout=60) as ftp, archive_path.open("wb") as out:
        ftp.login()

        def write_chunk(chunk: bytes) -> None:
            nonlocal received
            out.write(chunk)
            received += len(chunk)

        ftp.retrbinary(f"RETR {FTP_PATH}", write_chunk)
    if received != expected_bytes:
        raise RuntimeError(f"received {received} bytes, server reported {expected_bytes}")


def unpack(archive_path: Path, data_dir: Path) -> None:
    """Unpack the archive into data_dir; it contains a top-level sift/ folder.

    filter="data" refuses absolute paths, links and paths that leave data_dir.
    """
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(data_dir, filter="data")


def verify(sift_dir: Path) -> bool:
    """Print each file's size next to the expected one.

    Returns:
        True when all four files exist with the expected sizes.
    """
    all_ok = True
    for name, expected in EXPECTED_BYTES.items():
        path = sift_dir / name
        actual = path.stat().st_size if path.exists() else None
        ok = actual == expected
        all_ok = all_ok and ok
        print(
            f"{name:24s} expected {expected:>13,d}  actual {actual!s:>13}  {'ok' if ok else 'BAD'}"
        )
    return all_ok


def main() -> int:
    """Run the download, or only report the remote size with --size-only."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="parent of sift/")
    parser.add_argument("--size-only", action="store_true", help="print remote size and exit")
    args = parser.parse_args()

    size = remote_size_bytes()
    print(f"ftp://{FTP_HOST}{FTP_PATH}: {size:,d} bytes")
    if args.size_only:
        return 0

    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = args.data_dir / "sift.tar.gz"
    download(archive_path, size)
    unpack(archive_path, args.data_dir)
    return 0 if verify(args.data_dir / "sift") else 1


if __name__ == "__main__":
    sys.exit(main())
