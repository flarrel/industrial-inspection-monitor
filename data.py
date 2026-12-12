"""Load the original dataset archives without extracting them."""
import csv
import hashlib
import io
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image

LOCAL = Path(__file__).resolve().parent / ".local"
DOWNLOADS = LOCAL / "downloads"
RUN = LOCAL / "run"
IMAGE_SIZE = (112, 288)
CHANNELS = ("AT", "AP", "AH", "AFDP", "GTEP", "TIT", "TAT", "TEY", "CDP")


def vision_index(archive):
    members = {PurePosixPath(name) for name in archive.namelist() if not name.endswith("/")}
    masks = {name.with_name(name.stem.removesuffix("_label")): name
             for name in members if name.stem.endswith("_label")}
    images = sorted(name for name in members if name.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                    and not name.stem.endswith("_label") and "__MACOSX" not in name.parts)
    pairs = [(image, masks.get(image.with_suffix(""))) for image in images]
    if len(pairs) != 399 or any(mask is None for _, mask in pairs):
        raise ValueError("Expected 399 production images with matching masks")
    return pairs


def vision_data():
    pixels, labels, parts, names = [], [], [], []
    with ZipFile(DOWNLOADS / "vision.zip") as archive:
        for image, mask in vision_index(archive):
            with Image.open(io.BytesIO(archive.read(str(image)))) as photo:
                pixels.append(np.array(photo.convert("L").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)))
            with Image.open(io.BytesIO(archive.read(str(mask)))) as annotation:
                labels.append(int(annotation.convert("L").getbbox() is not None))
            parts.append(image.parent.name)
            names.append(str(image))
    if sum(labels) != 52 or len(set(parts)) != 50:
        raise ValueError("Unexpected defect or production part count")
    return np.stack(pixels), np.array(labels), np.array(parts), names


def turbine_data():
    years = {}
    with ZipFile(DOWNLOADS / "turbine.zip") as archive:
        members = {PurePosixPath(name).name: name for name in archive.namelist()}
        for year in range(2011, 2016):
            source = archive.read(members[f"gt_{year}.csv"]).decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(source))
            if not set(CHANNELS).issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing turbine columns in {year}")
            values = np.array([[float(row[key]) for key in CHANNELS] for row in reader])
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite measurement in {year}")
            years[year] = values
    if sum(map(len, years.values())) != 36733:
        raise ValueError("Expected 36,733 turbine records")
    return years


def source_manifest():
    hashes = {}
    for name in ("vision.zip", "turbine.zip"):
        with (DOWNLOADS / name).open("rb") as archive:
            hashes[name] = hashlib.file_digest(archive, "sha256").hexdigest()
    return hashes
