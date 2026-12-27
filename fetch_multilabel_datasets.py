"""Fetch and 64-hex SHA-256 pin all 8 canonical official OpenML/MULAN Multi-Label benchmarks
(yeast, scene, emotions, image, reuters, birds, slashdot, enron; 40 folds) for BW-MULTILABEL-PRISM.
Strictly uses pathlib.Path(__file__).resolve().parent (zero hardcoded paths).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "datasets"
RAW_DIR = DATA_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SOURCES = {
    "yeast": {
        "openml_id": 41473,
        "url": "https://openml.org/data/v1/download/21230430/yeast.arff",
        "filename": "yeast.arff",
        "source": "OpenML 41473 / MULAN (Bioinformatics Gene Functional Classes)",
        "domain": "Bioinformatics",
    },
    "scene": {
        "openml_id": 41471,
        "url": "https://openml.org/data/v1/download/21230428/scene.arff",
        "filename": "scene.arff",
        "source": "OpenML 41471 / MULAN (Natural Scene Multi-Tag Vision)",
        "domain": "Computer Vision",
    },
    "emotions": {
        "openml_id": 41465,
        "url": "https://openml.org/data/v1/download/21230422/emotions.arff",
        "filename": "emotions.arff",
        "source": "OpenML 41465 / MULAN (Music Audio Affect Multi-Label)",
        "domain": "Audio / Media",
    },
    "image": {
        "openml_id": 41468,
        "url": "https://openml.org/data/v1/download/21230425/image.arff",
        "filename": "image.arff",
        "source": "OpenML 41468 / MULAN (Multi-Object Natural Image Tagging)",
        "domain": "Computer Vision",
    },
    "reuters": {
        "openml_id": 41470,
        "url": "https://openml.org/data/v1/download/21230427/reuters.arff",
        "filename": "reuters.arff",
        "source": "OpenML 41470 / MULAN (Reuters Financial & Corporate News)",
        "domain": "Financial NLP",
    },
    "birds": {
        "openml_id": 41464,
        "url": "https://openml.org/data/v1/download/21230421/birds.arff",
        "filename": "birds.arff",
        "source": "OpenML 41464 / MULAN (Bioacoustics Multi-Species Audio)",
        "domain": "Bioacoustics",
    },
    "slashdot": {
        "openml_id": 41472,
        "url": "https://openml.org/data/v1/download/21230429/slashdot.arff",
        "filename": "slashdot.arff",
        "source": "OpenML 41472 / MULAN (Slashdot Tech News Multi-Topic)",
        "domain": "Enterprise Media NLP",
    },
    "enron": {
        "openml_id": 41466,
        "url": "https://openml.org/data/v1/download/21230423/enron.arff",
        "filename": "enron.arff",
        "source": "OpenML 41466 / MULAN (Enron Enterprise Email & Compliance)",
        "domain": "Enterprise Compliance",
    },
}


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_openml_targets(did: int) -> list[str]:
    u = f"https://www.openml.org/api/v1/json/data/{did}"
    req = urllib.request.Request(u, headers={"User-Agent": "BW-MULTILABEL-PRISM/1.0"})
    d = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())["data_set_description"]
    raw_t = d["default_target_attribute"]
    if isinstance(raw_t, list):
        return [str(x).strip() for x in raw_t]
    return [x.strip() for x in str(raw_t).split(",") if x.strip()]


def download_file(url: str, dst: pathlib.Path):
    req = urllib.request.Request(url, headers={"User-Agent": "BW-MULTILABEL-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dst.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def main():
    t0 = time.time()
    manifest = {
        "suite": "BW-MULTILABEL-PRISM 8-Benchmark Official OpenML/MULAN Multi-Label Corpus",
        "files": {},
    }
    for name, info in SOURCES.items():
        dst = RAW_DIR / info["filename"]
        if not dst.exists() or dst.stat().st_size == 0:
            t1 = time.time()
            print(f"[FETCH] {name:12s} <- {info['url']}", flush=True)
            download_file(info["url"], dst)
            print(f"[OK]    {name:12s} ({dst.stat().st_size/1e6:.2f} MB) in {time.time()-t1:.1f}s", flush=True)
        targets = fetch_openml_targets(info["openml_id"])
        manifest["files"][name] = {
            "openml_id": info["openml_id"],
            "source": info["source"],
            "url": info["url"],
            "domain": info["domain"],
            "n_targets_raw": len(targets),
            "target_columns": targets,
            "relative_path": dst.relative_to(ROOT).as_posix(),
            "bytes": int(dst.stat().st_size),
            "sha256": sha256_file(dst),
        }
        print(f"        {name:12s} pinned {len(targets)} official target labels", flush=True)
    out = DATA_DIR / "manifest_multilabel_sha256.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Pinned all {len(manifest['files'])}/8 official multi-label datasets in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
