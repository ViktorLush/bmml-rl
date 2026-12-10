"""Download the two official indices and only the labeled wallaby JPEGs."""

import argparse
import csv
import hashlib
import re
import tempfile
import time
import zipfile
import zlib
from email.utils import parsedate_to_datetime
from pathlib import Path

COMPETITION = "imagenet-object-localization-challenge"
WNID = "n01877812"
TRAIN_INDEX = "ILSVRC/ImageSets/CLS-LOC/train_cls.txt"
VAL_INDEX = "LOC_val_solution.csv"
VAL_SHA256 = "09811d286325caee803bdeb74d536ece564aa6faf1ebe1e839c70981f3ce9788"
DATA = "ILSVRC/Data/CLS-LOC"


def inventory(raw):
    train = []
    with (raw / TRAIN_INDEX).open() as stream:
        for line in stream:
            stem = line.split()[0]
            if stem.startswith(WNID + "/"):
                if not re.fullmatch(rf"{WNID}/{WNID}_\d+", stem):
                    raise ValueError(f"Unexpected train file: {stem}")
                train.append("train/" + stem + ".JPEG")

    val = []
    labels = raw / VAL_INDEX
    if hashlib.sha256(labels.read_bytes()).hexdigest() != VAL_SHA256:
        raise ValueError("Validation CSV differs from the canonical snapshot source")
    with labels.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            classes = set(row["PredictionString"].split()[::5])
            if WNID in classes:
                stem = row["ImageId"]
                if classes != {WNID} or not re.fullmatch(r"ILSVRC2012_val_\d{8}", stem):
                    raise ValueError(f"Ambiguous validation row: {row}")
                val.append("val/" + stem + ".JPEG")

    for paths, count in [(train, 1300), (val, 50)]:
        if len(paths) != count or len(set(paths)) != count:
            raise ValueError(f"Expected {count} distinct image IDs, found {len(set(paths))}")
    return {"train": sorted(train), "val": sorted(val)}


def archive_url():
    # The 1.7.4.5 single-file API requires one Kaggle request per JPEG. Use its
    # authenticated download-all request, stopping at the storage redirect.
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiDownloadDataFilesRequest

    request = ApiDownloadDataFilesRequest()
    request.competition_name = COMPETITION
    with api.build_kaggle_client() as client:
        http = client.http_client()
        http._init_session()
        prepared = http._prepare_request(
            "competitions.CompetitionApiService", "ApiDownloadDataFiles", request
        )
        while True:
            with http._session.send(prepared, stream=True, allow_redirects=False, timeout=60) as response:
                if response.is_redirect:
                    return response.headers["Location"]
                if response.status_code != 429:
                    raise RuntimeError(f"Kaggle archive request returned HTTP {response.status_code}")
                retry_after = response.headers.get("Retry-After", "120")
                try:
                    delay = int(retry_after)
                except ValueError:
                    delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
            delay = max(60, delay) + 5
            print(f"Kaggle rate limit: next request in {delay:.0f}s", flush=True)
            time.sleep(delay)


def extract_member(archive, raw, name):
    dest = raw / name
    info = archive.getinfo(name)
    if dest.is_file() and dest.stat().st_size == info.file_size and zlib.crc32(dest.read_bytes()) == info.CRC:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = archive.read(info)  # ZipFile verifies CRC before publishing the file.
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)


def fetch(raw):
    import fsspec
    import requests

    signed = archive_url()
    with requests.get(signed, headers={"Range": "bytes=0-0"}, stream=True, timeout=60) as response:
        if response.status_code != 206:
            raise RuntimeError(f"Expected a byte range, received HTTP {response.status_code}")
        size = int(response.headers["Content-Range"].split("/")[-1])

    fs = fsspec.filesystem("http", client_kwargs={"trust_env": True})
    with fs.open(signed, "rb", size=size, block_size=2**20, cache_type="readahead") as stream:
        with zipfile.ZipFile(stream) as archive:
            for index in (TRAIN_INDEX, VAL_INDEX):
                extract_member(archive, raw, index)
            names = [f"{DATA}/{name}" for paths in inventory(raw).values() for name in paths]
            # Neighboring training JPEGs share HTTP reads. Val IDs are scattered.
            names.sort(key=lambda name: archive.getinfo(name).header_offset)
            for i, name in enumerate(names, 1):
                extract_member(archive, raw, name)
                if i % 100 == 0 or i == len(names):
                    print(f"{i}/{len(names)} JPEGs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    fetch(parser.parse_args().raw)
