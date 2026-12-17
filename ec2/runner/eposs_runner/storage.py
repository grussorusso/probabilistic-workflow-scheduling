"""Directory transfers to/from object storage.

A location is a URI prefix ending with "/":
  s3://bucket/some/prefix/    Amazon S3 (used on EC2)
  file:///abs/path/           local directory (used by the local test)
"""
from __future__ import annotations

import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, List, Tuple
from urllib.parse import urlparse

MAX_THREADS = 16

_s3_lock = threading.Lock()
_s3_client = None


def _s3():
    global _s3_client
    with _s3_lock:
        if _s3_client is None:
            import boto3
            from botocore.config import Config

            _s3_client = boto3.client(
                "s3",
                region_name=os.environ.get("AWS_REGION") or None,
                config=Config(max_pool_connections=MAX_THREADS * 2,
                              retries={"mode": "standard", "max_attempts": 5}),
            )
        return _s3_client


def join(base: str, *parts: str) -> str:
    """Join a location and relative parts; the result ends with "/"."""
    out = base if base.endswith("/") else base + "/"
    for p in parts:
        out += p.strip("/") + "/"
    return out


def _split(uri: str) -> Tuple[str, str, str]:
    u = urlparse(uri)
    if u.scheme == "s3":
        return "s3", u.netloc, u.path.lstrip("/")
    if u.scheme == "file":
        return "file", "", u.path
    raise ValueError(f"Unsupported storage URI: {uri}")


def _local_files(local_dir: Path) -> List[Path]:
    return sorted(p for p in local_dir.rglob("*") if p.is_file())


def upload_dir(local_dir: Path, uri: str) -> Tuple[int, int]:
    """Upload every file under local_dir to the location. Returns (files, bytes)."""
    scheme, bucket, prefix = _split(uri)
    files = _local_files(local_dir)
    nbytes = sum(f.stat().st_size for f in files)
    if scheme == "file":
        shutil.copytree(local_dir, prefix, dirs_exist_ok=True)
        return len(files), nbytes
    s3 = _s3()
    with ThreadPoolExecutor(MAX_THREADS) as ex:
        list(ex.map(lambda f: s3.upload_file(
            str(f), bucket, prefix + f.relative_to(local_dir).as_posix()), files))
    return len(files), nbytes


def download_dirs(pairs: Iterable[Tuple[str, Path]]) -> Tuple[int, int]:
    """Download several locations (each into its local dir), all in parallel.

    Returns (files, bytes). An empty location is an error: every task writes
    at least its manifest, so it means the producer's upload is missing.
    """
    jobs = []  # (scheme, bucket, key or path, destination, size)
    for uri, dest in pairs:
        scheme, bucket, prefix = _split(uri)
        found = 0
        if scheme == "file":
            src = Path(prefix)
            for f in (_local_files(src) if src.is_dir() else []):
                jobs.append(("file", "", str(f), dest / f.relative_to(src), f.stat().st_size))
                found += 1
        else:
            pages = _s3().get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
            for page in pages:
                for obj in page.get("Contents", []):
                    rel = obj["Key"][len(prefix):]
                    if rel and not rel.endswith("/"):
                        jobs.append(("s3", bucket, obj["Key"], dest / rel, obj["Size"]))
                        found += 1
        if found == 0:
            raise FileNotFoundError(f"No objects under {uri}")

    def fetch(job):
        scheme, bucket, key, dest, _ = job
        dest.parent.mkdir(parents=True, exist_ok=True)
        if scheme == "file":
            shutil.copyfile(key, dest)
        else:
            _s3().download_file(bucket, key, str(dest))

    with ThreadPoolExecutor(MAX_THREADS) as ex:
        list(ex.map(fetch, jobs))
    return len(jobs), sum(j[4] for j in jobs)


def put_bytes(uri: str, data: bytes) -> None:
    """Write one object; here uri is the full object URI (no trailing "/")."""
    scheme, bucket, key = _split(uri)
    if scheme == "file":
        Path(key).parent.mkdir(parents=True, exist_ok=True)
        Path(key).write_bytes(data)
    else:
        _s3().put_object(Bucket=bucket, Key=key, Body=data)


def get_bytes(uri: str) -> bytes:
    scheme, bucket, key = _split(uri)
    if scheme == "file":
        return Path(key).read_bytes()
    return _s3().get_object(Bucket=bucket, Key=key)["Body"].read()
