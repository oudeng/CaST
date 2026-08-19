#!/usr/bin/env python
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import requests
from tqdm import tqdm

URLS = {
    "hpo": "https://purl.obolibrary.org/obo/hp.obo",
    "do": "https://purl.obolibrary.org/obo/doid.obo",
    # GO: go-basic is the filtered release that is is-a complete and acyclic by
    # construction, which is exactly the guarantee the rest of the pipeline
    # assumes (T2.24). The full go.obo is neither.
    "go": "https://purl.obolibrary.org/obo/go/go-basic.obo",
    # MeSH availability varies by release. We try the OBO mirror first.
    "mesh": "https://purl.obolibrary.org/obo/mesh.obo",
}

FILENAMES = {"hpo": "hp.obo", "do": "doid.obo", "go": "go-basic.obo", "mesh": "mesh.obo"}

# Ontology releases used for all reported results. Resolving the bare PURLs
# above returns whatever is current, which silently changes the corpus between
# runs; --pinned_dir copies these exact releases instead.
PINNED_RELEASES = {
    "hpo": {
        "data_version": "hp/releases/2026-01-08",
        "md5": "35ea66a39365a5a0f1ccbe37a9eaf612",
    },
    "do": {
        "data_version": "releases/2025-12-23/doid.obo",
        "md5": "e83a51bda47b405e7155989f8e5c30c1",
    },
    "go": {
        "data_version": "releases/2026-06-15",
        "md5": "2505dfd5f7158c757252c53059fcf2e5",
        "sha256": "c72fc198a86983d55e43aac585d1ffdbeb6e3601475b3f18b6045acdc0a0734c",
    },
}

DEFAULT_PINNED_DIR = "data_R1/raw_pinned"


def md5_of(path: Path, chunk: int = 1024 * 1024) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(chunk), b""):
            h.update(part)
    return h.hexdigest()


def read_data_version(path: Path) -> str | None:
    """Read the OBO header's data-version without loading the whole file."""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for _ in range(64):
            line = f.readline()
            if not line or line.startswith("[Term]"):
                break
            if line.startswith("data-version:"):
                return line.split(":", 1)[1].strip()
    return None


def verify(ds: str, path: Path, strict: bool = True) -> bool:
    """Check a file against the pinned md5 and data-version. Returns True if it matches."""
    spec = PINNED_RELEASES.get(ds)
    if spec is None:
        print(f"[verify] {ds}: no pinned release recorded, skipping checksum")
        return True

    actual_md5 = md5_of(path)
    actual_version = read_data_version(path)
    ok = actual_md5 == spec["md5"]

    if ok:
        print(f"[verify] {ds}: OK  md5={actual_md5}  data-version={actual_version}")
        return True

    msg = (
        f"[verify] {ds}: CHECKSUM MISMATCH\n"
        f"    expected md5 {spec['md5']} (data-version {spec['data_version']})\n"
        f"    actual   md5 {actual_md5} (data-version {actual_version})\n"
        f"    file: {path}\n"
        "    The ontology release differs from the one used for all reported\n"
        "    results. Numbers produced from it will not be comparable."
    )
    if strict:
        raise SystemExit(msg + "\n    Pass --allow_version_drift to proceed anyway.")
    print(msg + "\n    Proceeding because --allow_version_drift was given.")
    return False


def download(url: str, dest: Path, chunk: int = 1024 * 1024) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar:
        for part in r.iter_content(chunk_size=chunk):
            if part:
                f.write(part)
                pbar.update(len(part))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Fetch ontologies. Defaults to copying the pinned releases; "
                    "network download must be requested explicitly with --from_network."
    )
    ap.add_argument("--datasets", nargs="+", default=["hpo", "do"], choices=list(URLS.keys()))
    ap.add_argument("--out_dir", type=str, default="data/raw")
    ap.add_argument(
        "--pinned_dir",
        type=str,
        default=DEFAULT_PINNED_DIR,
        help="Directory holding the pinned .obo releases (default: %(default)s).",
    )
    ap.add_argument(
        "--from_network",
        action="store_true",
        help="Download from the bare PURLs instead of copying the pinned files. "
             "The PURLs always resolve to the latest release, so the result is "
             "checked against the pinned md5 and rejected on mismatch.",
    )
    ap.add_argument(
        "--allow_version_drift",
        action="store_true",
        help="Downgrade a checksum mismatch from a hard error to a warning.",
    )
    ap.add_argument("--force", action="store_true", help="Overwrite even if the destination exists.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    pinned_dir = Path(args.pinned_dir)

    for ds in args.datasets:
        fname = FILENAMES.get(ds, f"{ds}.dat")
        dest = out_dir / ds / fname

        if dest.exists() and not args.force:
            print(f"[skip] {ds}: {dest} exists")
            verify(ds, dest, strict=not args.allow_version_drift)
            continue

        if args.from_network:
            url = URLS[ds]
            try:
                print(f"[download] {ds} <- {url}")
                download(url, dest)
            except Exception as e:
                print(f"[warning] Failed to download {ds} from {url}: {e}")
                print("If this persists (e.g., MeSH mirror moved), download the file manually and place it at:")
                print(f"  {dest}")
                raise
        else:
            src = pinned_dir / fname
            if not src.exists():
                raise SystemExit(
                    f"[error] {ds}: pinned file not found at {src}\n"
                    f"    Either populate {pinned_dir}/ or pass --from_network to fetch\n"
                    "    the current release from the PURL (which may differ from the\n"
                    "    release used for the reported results)."
                )
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"[pinned] {ds} <- {src}")
            shutil.copy2(src, dest)

        verify(ds, dest, strict=not args.allow_version_drift)


if __name__ == "__main__":
    main()
