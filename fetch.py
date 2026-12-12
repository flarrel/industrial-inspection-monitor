"""Fetch the exact dataset archives and pretrained weights used by train.py."""
import hashlib
from urllib.request import urlopen

from data import DOWNLOADS, LOCAL

FILES = (
    (DOWNLOADS / "vision.zip", "https://data.vicos.si/datasets/KSDD/KolektorSDD.zip",
     "65dc621693418585de9c4467d1340ea7958a6181816f0dc2883a1e8b61f9d4dc", 110_000_000),
    (DOWNLOADS / "turbine.zip",
     "https://archive.ics.uci.edu/static/public/551/gas+turbine+co+and+nox+emission+data+set.zip",
     "55fdb1acc25f05bd9c77aac285c424e9154ffb0dbf1bbadb56b69a1142231295", 6_000_000),
    (LOCAL / "cache/torch/hub/checkpoints/mobilenet_v3_small-047dcff4.pth",
     "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth",
     "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f", 12_000_000),
)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(path, url, expected, limit):
    if path.is_file() and digest(path) == expected:
        print(f"Verified {path.name}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".part")
    try:
        size = 0
        with urlopen(url, timeout=60) as response, pending.open("wb") as file:
            while chunk := response.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise ValueError(f"{path.name} exceeds the download limit")
                file.write(chunk)
        if digest(pending) != expected:
            raise ValueError(f"Checksum changed for {path.name}")
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Downloaded and verified {path.name}")


if __name__ == "__main__":
    for entry in FILES:
        download(*entry)
