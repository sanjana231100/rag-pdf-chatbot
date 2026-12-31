"""
Download the public NIST PDFs used by eval/table_qa_eval.py into eval/.cache/tables.

The PDFs are not committed. Each one is a NIST Technical Series publication
that states it is not subject to copyright in the United States.

    python scripts/download_table_pdfs.py
"""

import hashlib
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "eval", ".cache", "tables")

SOURCES = {
    "NIST.SP.800-61r2.pdf": {
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r2.pdf",
        "sha256": "b1c5ead0632dcfb979c59d8c462b094ad2465ddaf62d5c246289d6d9b4419df1",
        "title": "NIST SP 800-61 Rev. 2, Computer Security Incident Handling Guide",
    },
    "NIST.SP.800-63b.pdf": {
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-63b.pdf",
        "sha256": "ccfce7510a1267933f912d023306c6e7d485f21be63d271108b61aad6139127e",
        "title": "NIST SP 800-63B, Digital Identity Guidelines: Authentication and Lifecycle Management",
    },
    "nistspecialpublication800-88r1.pdf": {
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-88r1.pdf",
        "sha256": "81958a2724f76ba3f602531d8a04f268e042ccfdf306e946f793e1cd7addfc4a",
        "title": "NIST SP 800-88 Rev. 1, Guidelines for Media Sanitization",
    },
}


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(cache_dir=None):
    cache_dir = cache_dir or CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    paths = {}
    for name, info in SOURCES.items():
        path = os.path.join(cache_dir, name)
        if not os.path.exists(path) or sha256_of(path) != info["sha256"]:
            print(f"Downloading {info['url']}")
            req = urllib.request.Request(info["url"], headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(path, "wb") as out:
                out.write(resp.read())
            digest = sha256_of(path)
            if digest != info["sha256"]:
                raise RuntimeError(f"{name}: sha256 {digest} does not match the recorded {info['sha256']}")
        paths[name] = path
    return paths


if __name__ == "__main__":
    for name, path in download().items():
        print(path)
    sys.exit(0)
