"""B2 storage helpers (native B2 API, standard library only).

Credentials come from the environment: B2_KEY_ID and B2_KEY.
Everything lives in the private bucket `maximoai-research`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "maximoai-research"
API = "https://api.backblazeb2.com/b2api/v3"


def _call(url: str, token: str | None = None, body: dict | None = None, basic: str | None = None) -> dict:
    headers = {}
    if token:
        headers["Authorization"] = token
    if basic:
        headers["Authorization"] = "Basic " + basic
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


class B2:
    def __init__(self):
        basic = base64.b64encode(f"{os.environ['B2_KEY_ID']}:{os.environ['B2_KEY']}".encode()).decode()
        auth = _call(f"{API}/b2_authorize_account", basic=basic)
        self.token = auth["authorizationToken"]
        api = auth["apiInfo"]["storageApi"]
        self.api_url, self.download_url = api["apiUrl"], api["downloadUrl"]
        buckets = _call(f"{self.api_url}/b2api/v3/b2_list_buckets", self.token,
                        {"accountId": auth["accountId"], "bucketName": BUCKET})["buckets"]
        self.bucket_id = buckets[0]["bucketId"]

    def upload(self, path: Path, key: str, retries: int = 6) -> None:
        data = path.read_bytes()
        sha1 = hashlib.sha1(data).hexdigest()
        for attempt in range(retries):
            try:
                up = _call(f"{self.api_url}/b2api/v3/b2_get_upload_url", self.token, {"bucketId": self.bucket_id})
                req = urllib.request.Request(up["uploadUrl"], data=data, headers={
                    "Authorization": up["authorizationToken"],
                    "X-Bz-File-Name": urllib.parse.quote(key, safe="/"),
                    "Content-Type": "b2/x-auto",
                    "X-Bz-Content-Sha1": sha1,
                })
                with urllib.request.urlopen(req, timeout=900) as r:
                    r.read()
                return
            except Exception:  # noqa: BLE001 - B2 asks clients to retry with a fresh upload URL
                if attempt == retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))

    def list(self, prefix: str) -> list[dict]:
        out, start = [], None
        while True:
            body = {"bucketId": self.bucket_id, "prefix": prefix, "maxFileCount": 1000}
            if start:
                body["startFileName"] = start
            r = _call(f"{self.api_url}/b2api/v3/b2_list_file_names", self.token, body)
            out += r["files"]
            start = r.get("nextFileName")
            if not start:
                return out

    def download(self, key: str, dst: Path) -> None:
        url = f"{self.download_url}/file/{BUCKET}/{urllib.parse.quote(key, safe='/')}"
        req = urllib.request.Request(url, headers={"Authorization": self.token})
        dst.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(req, timeout=900) as r, open(dst, "wb") as f:
            while True:
                block = r.read(1 << 20)
                if not block:
                    break
                f.write(block)


def upload_tree(local_root: Path, prefix: str, suffixes: tuple[str, ...] | None = None) -> int:
    b2, n = B2(), 0
    for p in sorted(local_root.rglob("*")):
        if p.is_file() and (suffixes is None or p.suffix in suffixes):
            key = f"{prefix}/{p.relative_to(local_root).as_posix()}"
            b2.upload(p, key)
            n += p.stat().st_size
            print(f"  b2://{BUCKET}/{key}  ({p.stat().st_size/1e6:.1f} MB)", flush=True)
    return n


def download_tree(prefix: str, local_root: Path) -> int:
    b2, n = B2(), 0
    for f in b2.list(prefix + "/"):
        b2.download(f["fileName"], local_root / f["fileName"][len(prefix) + 1:])
        n += f["contentLength"]
    return n
