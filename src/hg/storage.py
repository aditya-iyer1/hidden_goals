"""Durable storage in S3 for what outlives a pod: adapters, resume state, corpora, activations.

Pods keep big files in their own /tmp and copy them here. Credentials come from ~/.aws (on DSMLP the default
profile is a user limited to this bucket; on the Mac set AWS_PROFILE=hg).
"""

from __future__ import annotations

import os
from pathlib import Path

BUCKET = os.environ.get("HG_BUCKET", "hidden-goals-adiyer-530181")


def _client():
    import boto3

    return boto3.client("s3")


def upload_file(path: str | Path, key: str) -> None:
    _client().upload_file(str(path), BUCKET, key)


def download_file(key: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _client().download_file(BUCKET, key, str(path))
    return path


def list_keys(prefix: str) -> list[str]:
    s3, keys, token = _client(), [], None
    while True:
        kw = {"Bucket": BUCKET, "Prefix": prefix, **({"ContinuationToken": token} if token else {})}
        resp = s3.list_objects_v2(**kw)
        keys += [o["Key"] for o in resp.get("Contents", [])]
        if not resp.get("IsTruncated"):
            return keys
        token = resp["NextContinuationToken"]


def exists(key: str) -> bool:
    return key in list_keys(key)


def upload_dir(local: str | Path, prefix: str) -> int:
    """Copy every file under `local` to `prefix/<relative path>`. Returns the number of files."""
    local, n = Path(local), 0
    for p in sorted(local.rglob("*")):
        if p.is_file():
            upload_file(p, f"{prefix.rstrip('/')}/{p.relative_to(local).as_posix()}")
            n += 1
    return n


def download_dir(prefix: str, local: str | Path) -> int:
    """Copy every object under `prefix/` into `local`, keeping relative paths. Returns the number of files."""
    prefix, local = prefix.rstrip("/") + "/", Path(local)
    keys = list_keys(prefix)
    for k in keys:
        download_file(k, local / k[len(prefix):])
    return len(keys)


def delete_prefix(prefix: str) -> int:
    s3, keys = _client(), list_keys(prefix.rstrip("/") + "/")
    for i in range(0, len(keys), 1000):
        s3.delete_objects(Bucket=BUCKET, Delete={"Objects": [{"Key": k} for k in keys[i : i + 1000]]})
    return len(keys)


def fetch(key: str, cache: str | Path = "/tmp/hg-cache") -> Path:
    """Local copy of an object, downloaded once per pod."""
    path = Path(cache) / key
    return path if path.exists() else download_file(key, path)
