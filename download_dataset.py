"""Download the public TrashNet repository and prepare its six image folders."""

from __future__ import annotations

import hashlib
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import re
import shutil
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from pathlib import PurePosixPath
from urllib.parse import quote

from PIL import Image, UnidentifiedImageError

from utils import CLASS_NAMES, PROJECT_ROOT

REPOSITORY_URL = "https://github.com/garythung/trashnet/archive/refs/heads/master.zip"
REALWASTE_REPOSITORY = "shahzaibvohra/realwaste"
REALWASTE_REVISION = "c626504f80c98ffe0d437e8ebf65a642e8d9fdba"
REALWASTE_DATASET_URL = "https://archive.ics.uci.edu/dataset/908/realwaste"
REALWASTE_MIRROR_URL = f"https://huggingface.co/datasets/{REALWASTE_REPOSITORY}"
REALWASTE_API_URL = (
    f"https://huggingface.co/api/datasets/{REALWASTE_REPOSITORY}/tree/"
    f"{REALWASTE_REVISION}?recursive=true&expand=false&limit=1000"
)
DATASET_DIR = PROJECT_ROOT / "dataset"
RESULTS_DIR = PROJECT_ROOT / "results"
ARCHIVE_DIR = PROJECT_ROOT / ".cache"
ARCHIVE_PATH = ARCHIVE_DIR / "trashnet-master.zip"
REALWASTE_EXTRACT_DIR = ARCHIVE_DIR / "realwaste"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
REALWASTE_CLASS_MAP = {
    "cardboard": "cardboard",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "miscellaneoustrash": "trash",
    "trash": "trash",
}


def download_archive() -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE_PATH.is_file() or not zipfile.is_zipfile(ARCHIVE_PATH):
        request = urllib.request.Request(
            REPOSITORY_URL, headers={"User-Agent": "SmartWaste-educational-project"}
        )
        with urllib.request.urlopen(request, timeout=60) as response, ARCHIVE_PATH.open("wb") as target:
            shutil.copyfileobj(response, target)
    if not zipfile.is_zipfile(ARCHIVE_PATH):
        raise RuntimeError("TrashNet download is not a valid ZIP archive.")
    return ARCHIVE_PATH


def extract_source(archive_path: Path) -> Path:
    source_root = ARCHIVE_DIR / "trashnet-master"
    if not source_root.is_dir():
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(ARCHIVE_DIR)
    nested_archive = source_root / "data" / "dataset-resized.zip"
    if not nested_archive.is_file():
        raise FileNotFoundError(
            "The TrashNet repository archive did not contain data/dataset-resized.zip."
        )
    extracted = ARCHIVE_DIR / "dataset-resized"
    if not extracted.is_dir():
        with zipfile.ZipFile(nested_archive) as archive:
            archive.extractall(extracted)
    return extracted


def normalize_class_name(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def realwaste_class_for_path(path: str | Path) -> str | None:
    parts = PurePosixPath(str(path).replace("\\", "/")).parts
    for part in parts[:-1]:
        normalized = normalize_class_name(part)
        if normalized in REALWASTE_CLASS_MAP:
            return REALWASTE_CLASS_MAP[normalized]
    filename_class = re.sub(r"_\d+$", "", Path(parts[-1]).stem)
    return REALWASTE_CLASS_MAP.get(normalize_class_name(filename_class))


def collect_realwaste_records(root: Path) -> dict[str, list[Path]]:
    records = {name: [] for name in CLASS_NAMES}
    for image_path in sorted(root.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in ALLOWED_EXTENSIONS:
            continue
        class_name = realwaste_class_for_path(image_path.relative_to(root))
        if class_name is not None:
            records[class_name].append(image_path)
    return records


def list_realwaste_images() -> list[tuple[str, str, int]]:
    files = []
    next_url = REALWASTE_API_URL
    while next_url:
        request = urllib.request.Request(
            next_url, headers={"User-Agent": "SmartWaste-educational-project"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            entries = json.load(response)
            link_header = response.headers.get("Link", "")
        for entry in entries:
            remote_path = entry.get("path", "")
            if entry.get("type") != "file":
                continue
            if PurePosixPath(remote_path).suffix.lower() not in ALLOWED_EXTENSIONS:
                continue
            class_name = realwaste_class_for_path(remote_path)
            if class_name is not None:
                files.append((class_name, remote_path, int(entry["size"])))
        next_page = re.search(r'<([^>]+)>;\s*rel="next"', link_header)
        next_url = next_page.group(1) if next_page else ""
    if not files:
        raise FileNotFoundError("RealWaste mirror contains no supported class images.")
    return files


def download_realwaste_image(remote_path: str, class_name: str, expected_size: int) -> Path:
    destination_dir = REALWASTE_EXTRACT_DIR / class_name
    destination_dir.mkdir(parents=True, exist_ok=True)
    destination = destination_dir / PurePosixPath(remote_path).name
    if destination.is_file() and destination.stat().st_size == expected_size:
        return destination

    partial_path = destination.with_suffix(destination.suffix + ".part")
    encoded_path = quote(remote_path, safe="/")
    url = (
        f"{REALWASTE_MIRROR_URL}/resolve/{REALWASTE_REVISION}/{encoded_path}"
    )
    request = urllib.request.Request(
        url, headers={"User-Agent": "SmartWaste-educational-project"}
    )
    for attempt in range(3):
        try:
            downloaded = 0
            with urllib.request.urlopen(request, timeout=60) as response:
                with partial_path.open("wb") as target:
                    while chunk := response.read(1024 * 1024):
                        target.write(chunk)
                        downloaded += len(chunk)
            if downloaded != expected_size:
                raise OSError(
                    f"Expected {expected_size} bytes for {remote_path}, received {downloaded}."
                )
            partial_path.replace(destination)
            return destination
        except (OSError, TimeoutError) as exc:
            partial_path.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f"Failed to download RealWaste image {remote_path}.") from exc
            time.sleep(2**attempt)
    raise RuntimeError(f"Failed to download RealWaste image {remote_path}.")


def download_realwaste_source() -> Path:
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    records = list_realwaste_images()
    print(
        f"Downloading {len(records)} compatible RealWaste images "
        f"({sum(size for _, _, size in records) / (1024 * 1024):.0f} MB)...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=8) as executor:
        futures = [
            executor.submit(download_realwaste_image, remote_path, class_name, size)
            for class_name, remote_path, size in records
        ]
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 100 == 0 or completed == len(futures):
                print(
                    f"Downloaded {completed}/{len(futures)} RealWaste images.",
                    flush=True,
                )
    return REALWASTE_EXTRACT_DIR


def locate_class_folders(root: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for folder in root.rglob("*"):
        if folder.is_dir() and folder.name.lower() in CLASS_NAMES:
            found.setdefault(folder.name.lower(), folder)
    missing = set(CLASS_NAMES) - set(found)
    if missing:
        raise FileNotFoundError(f"TrashNet source is missing class folders: {sorted(missing)}")
    return found


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_dataset(
    source_dir: Path | None = None, include_realwaste: bool = False
) -> dict:
    source_root = source_dir if source_dir else extract_source(download_archive())
    if not source_root.is_dir():
        raise NotADirectoryError(f"Dataset source directory does not exist: {source_root}")
    source_folders = locate_class_folders(source_root)
    statistics_path = RESULTS_DIR / "dataset_statistics.json"
    previous_sources = []
    if statistics_path.is_file():
        previous_sources = json.loads(
            statistics_path.read_text(encoding="utf-8")
        ).get("sources", [])
    previous_realwaste = next(
        (source for source in previous_sources if source.get("name") == "RealWaste"),
        None,
    )
    realwaste_records = {name: [] for name in CLASS_NAMES}
    if include_realwaste:
        realwaste_root = download_realwaste_source()
        realwaste_records = collect_realwaste_records(realwaste_root)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    counts: Counter[str] = Counter()
    corrupt = 0
    duplicates = 0
    seen_hashes: set[str] = set()
    source_hashes: set[str] = set()
    for class_name in CLASS_NAMES:
        target_folder = DATASET_DIR / class_name
        target_folder.mkdir(exist_ok=True)
        existing = sorted(
            path
            for path in target_folder.iterdir()
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
        )
        downloaded = sorted(
            path
            for path in source_folders[class_name].iterdir()
            if path.is_file() and path.suffix.lower() in ALLOWED_EXTENSIONS
        )
        imported = downloaded + realwaste_records[class_name]
        sources = [
            *((path, True) for path in existing),
            *((path, False) for path in imported),
        ]
        for source in sources:
            image_path, already_prepared = source
            try:
                with Image.open(image_path) as image:
                    image.verify()
                digest = file_hash(image_path)
            except (OSError, ValueError, UnidentifiedImageError):
                corrupt += 1
                if already_prepared:
                    image_path.unlink()
                continue
            if already_prepared:
                if digest in seen_hashes:
                    duplicates += 1
                    image_path.unlink()
                    continue
                seen_hashes.add(digest)
                counts[class_name] += 1
                continue
            if digest in source_hashes:
                duplicates += 1
                continue
            source_hashes.add(digest)
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            destination = target_folder / image_path.name
            if destination.exists():
                destination = target_folder / (
                    f"{image_path.stem}_{digest[:8]}{image_path.suffix.lower()}"
                )
            shutil.copy2(image_path, destination)
            counts[class_name] += 1

    if any(counts[name] == 0 for name in CLASS_NAMES):
        raise RuntimeError(f"Prepared dataset has an empty class: {dict(counts)}")
    sources = [{"name": "TrashNet", "url": REPOSITORY_URL}]
    if include_realwaste or previous_realwaste:
        realwaste_metadata = {
            "name": "RealWaste",
            "url": REALWASTE_DATASET_URL,
            "mirror_url": f"{REALWASTE_MIRROR_URL}/tree/{REALWASTE_REVISION}",
            "license": "CC BY 4.0",
            "revision": REALWASTE_REVISION,
            "mapped_classes": {
                "Cardboard": "cardboard",
                "Glass": "glass",
                "Metal": "metal",
                "Paper": "paper",
                "Plastic": "plastic",
                "Miscellaneous Trash": "trash",
            },
        }
        sources.append(realwaste_metadata)
    statistics = {
        "dataset_name": " + ".join(source["name"] for source in sources),
        "source": "; ".join(source["url"] for source in sources),
        "source_repository": "; ".join(source["url"] for source in sources),
        "source_archive_sha256": file_hash(ARCHIVE_PATH) if ARCHIVE_PATH.is_file() else None,
        "sources": sources,
        "class_counts": {name: counts[name] for name in CLASS_NAMES},
        "total_images": sum(counts.values()),
        "corrupt_images_skipped": corrupt,
        "exact_duplicates_skipped": duplicates,
        "input_size": [224, 224],
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    statistics_path.write_text(
        json.dumps(statistics, indent=2), encoding="utf-8"
    )
    print(json.dumps(statistics, indent=2))
    return statistics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Use an extracted folder containing the six class folders instead of downloading.",
    )
    parser.add_argument(
        "--include-realwaste",
        action="store_true",
        help="Also download compatible UCI RealWaste images from the pinned mirror.",
    )
    args = parser.parse_args()
    prepare_dataset(args.source_dir, include_realwaste=args.include_realwaste)
