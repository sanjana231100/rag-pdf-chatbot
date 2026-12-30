"""
Download the TechQA-RAG-Eval files used by eval/techqa_benchmark.py.

The files stay in eval/.cache/techqa and are not committed. Source and license
are listed in the README.

    python scripts/download_techqa.py
"""

import os
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "eval", ".cache", "techqa")
BASE_URL = "https://huggingface.co/datasets/nvidia/TechQA-RAG-Eval/resolve/main"
TRAIN_URL = f"{BASE_URL}/train.json"
CORPUS_URL = f"{BASE_URL}/corpus.zip"


def _download(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"Already present: {dest}")
        return
    print(f"Downloading {url}")
    tmp = dest + ".part"
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dest)


def download(cache_dir=None):
    cache_dir = cache_dir or CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    train_path = os.path.join(cache_dir, "train.json")
    zip_path = os.path.join(cache_dir, "corpus.zip")
    corpus_dir = os.path.join(cache_dir, "corpus")

    _download(TRAIN_URL, train_path)
    _download(CORPUS_URL, zip_path)

    if not os.path.isdir(corpus_dir) or not any(name.endswith(".txt") for name in os.listdir(corpus_dir)):
        print(f"Extracting {zip_path}")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(cache_dir)
        # The zip stores files under corpus/.
        if not os.path.isdir(corpus_dir):
            nested = os.path.join(cache_dir, "corpus", "corpus")
            if os.path.isdir(nested):
                corpus_dir = nested

    txt_count = 0
    for dirpath, _, filenames in os.walk(cache_dir):
        txt_count += sum(1 for name in filenames if name.endswith(".txt"))
    print(f"Ready in {cache_dir}: train.json and {txt_count} corpus documents")
    return cache_dir


if __name__ == "__main__":
    download()
