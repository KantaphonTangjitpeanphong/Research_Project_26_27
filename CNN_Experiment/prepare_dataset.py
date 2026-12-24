"""
prepare_dataset.py
------------------
Turns the Kaggle "Brain Tumor MRI Dataset" into ONE file of ready-to-train
pixels, so the training scripts never decode or resize images while timed.

For every image:
    grayscale -> crop to the head -> pad to a square (black) -> resize to 128x128 (uint8)

Run:    python prepare_dataset.py

Runs unchanged on Windows 11 and macOS. Run the SAME copy of this file on both
machines, then compare the PIXEL FINGERPRINT printed at the end.

Outputs (in data/):
    brain_mri_128_gray.npz   pixels, labels, class names and file names
    dataset_info.json        counts, settings, versions, timings, fingerprints
    preview.png              16 random images: original on top, processed below
    fallbacks.png            images where the crop fell back (only if any)

Uses only kagglehub, opencv-python, pillow, numpy, matplotlib and the standard library.
"""

# =============================================================================
# CONFIG
# =============================================================================
# Public (no Kaggle login needed). Pinned to version 2 (Feb 2026: duplicates removed,
# balanced classes, no train/test overlap) so both machines get exactly the same files.
KAGGLE_DATASET = "masoudnickparvar/brain-tumor-mri-dataset/versions/2"
IMG_SIZE       = 128     # final size: 128 x 128
CROP_THRESHOLD = 30      # pixel brightness that counts as "head", not background
CROP_MARGIN    = 4       # pixels of border kept around the head after cropping
OUT_DIR        = "data"  # output folder (next to this script)

# Fixed parts of the crop method (part of the method, not meant to be tuned)
BLUR_KERNEL      = (5, 5)  # Gaussian blur before thresholding
MORPH_ITERATIONS = 2       # erode 2x, then dilate 2x (3x3 kernel) to remove small specks
MIN_BOX_FRACTION = 0.10    # head box smaller than 10% of the image -> keep whole image (fallback)

PREVIEW_SEED   = 0       # fixed random seed for picking the preview images
PREVIEW_COUNT  = 16      # images shown in preview.png (and max shown in fallbacks.png)
PROGRESS_EVERY = 1000    # print a progress line every this many images

# Library versions both machines should have. If any differs you are warned and asked.
EXPECTED_VERSIONS = {"pillow": "13.0.0", "opencv-python": "5.0.0.93", "numpy": "2.5.4"}

# Class folders, sorted alphabetically -> labels 0..3
EXPECTED_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
EXPECTED_TOTALS  = {"train": 5600, "test": 1600}  # version 2: 1400 train + 400 test per class
# =============================================================================

import hashlib
import json
import os
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

import cv2
import kagglehub
import matplotlib

matplotlib.use("Agg")  # only write image files, never open a window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

SCRIPT_DIR     = Path(__file__).resolve().parent
OUT_PATH       = SCRIPT_DIR / OUT_DIR
NPZ_PATH       = OUT_PATH / "brain_mri_128_gray.npz"
INFO_PATH      = OUT_PATH / "dataset_info.json"
PREVIEW_PATH   = OUT_PATH / "preview.png"
FALLBACKS_PATH = OUT_PATH / "fallbacks.png"

SPLITS       = [("train", "Training"), ("test", "Testing")]  # (our name, dataset folder)
IMAGE_EXTS   = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MORPH_KERNEL = np.ones((3, 3), np.uint8)
TIME_FMT     = "%Y-%m-%d %H:%M:%S"


# -----------------------------------------------------------------------------
# Start-up checks
# -----------------------------------------------------------------------------
def ask_yes(prompt):
    """True only if the user types 'yes'. No keyboard input available -> False."""
    try:
        return input(prompt).strip().lower() == "yes"
    except EOFError:
        print("(no keyboard input available)")
        return False


def detect_machine():
    system = platform.system()
    if system == "Windows":
        return "WINDOWS"
    if system == "Darwin":
        return "MACOS"
    sys.exit(f"Unsupported operating system '{system}'. This script is for Windows or macOS.")


def installed_version(dist):
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "not installed"


def check_versions():
    """Print library versions, warn and ask if any differs from EXPECTED_VERSIONS."""
    print("Installed versions:")
    print(f"  {'python':<14} {platform.python_version()}")
    mismatched = []
    for dist, wanted in EXPECTED_VERSIONS.items():
        have = installed_version(dist)
        note = "OK" if have == wanted else f"<-- expected {wanted}"
        print(f"  {dist:<14} {have:<12} {note}")
        if have != wanted:
            mismatched.append(dist)
    for dist in ("matplotlib", "kagglehub"):
        print(f"  {dist:<14} {installed_version(dist)}")

    if mismatched:
        print(f"\nWARNING: {', '.join(mismatched)} differ(s) from the expected version.")
        print("Different library versions can change the pixels, so the PIXEL FINGERPRINT")
        print("may not match the other machine.")
        if not ask_yes("Type yes to continue anyway: "):
            sys.exit("Stopped. Install the expected versions and run again.")

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "opencv_python_package": installed_version("opencv-python"),
        "pillow": Image.__version__,
        "matplotlib": matplotlib.__version__,
        "kagglehub": installed_version("kagglehub"),
    }


# -----------------------------------------------------------------------------
# Finding the dataset
# -----------------------------------------------------------------------------
def already_downloaded():
    """True if kagglehub's cache already holds this dataset (so nothing will be downloaded)."""
    parts = KAGGLE_DATASET.split("/")  # owner/name or owner/name/versions/N
    cache_root = os.environ.get("KAGGLEHUB_CACHE") or (Path.home() / ".cache" / "kagglehub")
    cache = Path(cache_root) / "datasets" / parts[0] / parts[1]
    if len(parts) == 4:
        return (cache / f"{parts[3]}.complete").exists(), cache
    return cache.is_dir() and any(cache.glob("*.complete")), cache


def locate_dataset():
    """Download (after asking) or reuse the cached dataset. Returns (download path, root, version)."""
    already, cache = already_downloaded()
    if already:
        print(f"\nDataset already downloaded (kagglehub cache: {cache}).")
    else:
        print(f"\nThe dataset '{KAGGLE_DATASET}' is not downloaded on this machine yet")
        print("(about 150 MB from Kaggle; it is public, so no Kaggle login should be needed).")
        if not ask_yes("Type yes to download it: "):
            sys.exit("Stopped. Nothing was downloaded.")

    try:
        download_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    except Exception as e:  # noqa: BLE001 - show any kagglehub problem clearly
        print(f"\nkagglehub could not get the dataset:\n  {type(e).__name__}: {e}")
        print("If this mentions a login, credentials, 401 or 403: STOP. The dataset is public,")
        print("so it should not need a Kaggle login.")
        sys.exit(1)

    # The folder holding Training/ and Testing/ is the "dataset folder".
    root = None
    for cand in [download_path] + sorted(p for p in download_path.rglob("*") if p.is_dir()):
        if (cand / "Training").is_dir() and (cand / "Testing").is_dir():
            root = cand
            break
    if root is None:
        sys.exit(f"Could not find Training/ and Testing/ folders inside {download_path}")

    parts = download_path.parts
    version = None
    if "versions" in parts:
        idx = parts.index("versions")
        if idx + 1 < len(parts) and parts[idx + 1].isdigit():
            version = int(parts[idx + 1])

    print(f"Dataset folder: {root}  (version {version})")
    return download_path, root, version


def find_classes(root):
    def class_dirs(folder):
        return sorted(p.name for p in (root / folder).iterdir()
                      if p.is_dir() and not p.name.startswith("."))

    train_classes = class_dirs("Training")
    test_classes = class_dirs("Testing")
    if train_classes != test_classes:
        sys.exit(f"Training and Testing have different class folders: {train_classes} vs {test_classes}")
    if train_classes != EXPECTED_CLASSES:
        sys.exit(f"Unexpected class folders {train_classes}; expected {EXPECTED_CLASSES}.")
    return train_classes


def list_images(root, folder, class_names):
    """[(relative path with forward slashes, label)], sorted by that path string.

    Sorting by the forward-slash path makes the order identical on Windows and macOS.
    """
    items, skipped = [], 0
    for label, cls in enumerate(class_names):
        for p in (root / folder / cls).rglob("*"):
            if not p.is_file() or p.name.startswith("."):
                continue
            if p.suffix.lower() in IMAGE_EXTS:
                items.append((p.relative_to(root).as_posix(), label))
            else:
                skipped += 1
    items.sort(key=lambda t: t[0])
    if skipped:
        print(f"  note: skipped {skipped} non-image file(s) in {folder}/")
    return items


# -----------------------------------------------------------------------------
# Image processing
# -----------------------------------------------------------------------------
def load_gray(root, rel):
    try:
        with Image.open(root / rel) as im:
            return np.array(im.convert("L"), dtype=np.uint8)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Could not read image {rel}: {type(e).__name__}: {e}")


def crop_to_head(gray):
    """Crop the original grayscale image to the head.

    Returns (cropped image, box) where box = (x0, y0, x1, y1),
    or (original image, None) when the crop falls back.
    """
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)
    _, mask = cv2.threshold(blurred, CROP_THRESHOLD, 255, cv2.THRESH_BINARY)
    mask = cv2.erode(mask, MORPH_KERNEL, iterations=MORPH_ITERATIONS)
    mask = cv2.dilate(mask, MORPH_KERNEL, iterations=MORPH_ITERATIONS)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    if len(contours) == 0:
        return gray, None

    largest = max(contours, key=cv2.contourArea)
    x, y, bw, bh = cv2.boundingRect(largest)
    if bw * bh < MIN_BOX_FRACTION * h * w:  # head box (before margin) is too small
        return gray, None

    x0, y0 = max(x - CROP_MARGIN, 0), max(y - CROP_MARGIN, 0)
    x1, y1 = min(x + bw + CROP_MARGIN, w), min(y + bh + CROP_MARGIN, h)
    return gray[y0:y1, x0:x1], (x0, y0, x1, y1)


def pad_to_square(img):
    """Pad the shorter side with black, split equally (odd pixel goes bottom/right)."""
    h, w = img.shape
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    return np.pad(img, ((top, side - h - top), (left, side - w - left)),
                  mode="constant", constant_values=0)


def process_image(gray):
    """Returns (128x128 uint8 image, crop box or None if fallback, square side before resize)."""
    cropped, box = crop_to_head(gray)
    square = np.ascontiguousarray(pad_to_square(cropped))
    out = cv2.resize(square, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return out.astype(np.uint8, copy=False), box, square.shape[0]


# -----------------------------------------------------------------------------
# Checks, hashes and pictures
# -----------------------------------------------------------------------------
def count_per_class(labels, class_names):
    counts = {name: int((labels == i).sum()) for i, name in enumerate(class_names)}
    counts["total"] = int(len(labels))
    return counts


def check_duplicates(train_X, train_files, test_X, test_files):
    """Exact duplicates of PROCESSED images (SHA-1 of the bytes). Report only."""
    def group(X, files):
        groups = defaultdict(list)
        for img, f in zip(X, files):
            groups[hashlib.sha1(img.tobytes()).hexdigest()].append(f)
        return groups

    tr, te = group(train_X, train_files), group(test_X, test_files)

    def within(groups, n):
        dup = [files for files in groups.values() if len(files) > 1]
        return {
            "extra_copies": n - len(groups),  # images that are a copy of another image in this split
            "duplicate_groups": len(dup),
            "images_in_groups": sum(len(g) for g in dup),
            "groups": dup,
        }

    shared = sorted(set(tr) & set(te), key=lambda h: te[h][0])
    return {
        "method": "SHA-1 of each processed 128x128 uint8 image; reported only, nothing removed",
        "train": within(tr, len(train_files)),
        "test": within(te, len(test_files)),
        "train_test_overlap": {
            "test_images_also_in_train": sum(len(te[h]) for h in shared),
            "train_images_also_in_test": sum(len(tr[h]) for h in shared),
            "unique_images_in_both": len(shared),
            "pairs": [{"test": te[h], "train": tr[h]} for h in shared],
        },
    }


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pixel_sha256(X_train, y_train, X_test, y_test):
    h = hashlib.sha256()
    for a in (X_train, y_train, X_test, y_test):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def save_pairs_figure(entries, path, title):
    """Each entry: original on top (red box = crop), processed 128x128 below."""
    cols = min(8, len(entries))
    pair_rows = -(-len(entries) // cols)
    fig, axes = plt.subplots(pair_rows * 2, cols, figsize=(cols * 2.1, pair_rows * 4.6), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, e in enumerate(entries):
        r, c = divmod(k, cols)
        top, bottom = axes[2 * r, c], axes[2 * r + 1, c]
        h, w = e["original"].shape
        top.imshow(e["original"], cmap="gray", vmin=0, vmax=255)
        if e["box"] is not None:
            x0, y0, x1, y1 = e["box"]
            top.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0,
                                    fill=False, edgecolor="red", linewidth=1))
        top.set_title(f"{e['class']} ({e['split']})\n{Path(e['file']).name}\noriginal {w}x{h}", fontsize=7)
        bottom.imshow(e["processed"], cmap="gray", vmin=0, vmax=255)
        bottom.set_title(f"processed {IMG_SIZE}x{IMG_SIZE}" + (" (fallback)" if e["box"] is None else ""),
                         fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    machine = detect_machine()
    print(f"Machine: {machine}  ({platform.platform()})\n")
    versions = check_versions()
    download_path, root, version = locate_dataset()
    class_names = find_classes(root)
    items = {split: list_images(root, folder, class_names) for split, folder in SPLITS}
    total = sum(len(v) for v in items.values())
    print(f"Classes: {class_names}")
    print(f"Found {len(items['train'])} train and {len(items['test'])} test images.")

    # Preview images: fixed random pick over all images (train first, then test).
    rng = np.random.default_rng(PREVIEW_SEED)
    pick = [int(i) for i in rng.choice(total, size=min(PREVIEW_COUNT, total), replace=False)]
    preview_slot = {g: k for k, g in enumerate(pick)}
    preview = [None] * len(pick)
    fallback_examples = []

    # ---- timed part starts here (after questions and any download) ----
    start_wall = datetime.now()
    t0 = time.perf_counter()
    print(f"\nSTART TIME: {start_wall.strftime(TIME_FMT)}   processing {total} images...")

    results = {}
    done = 0
    for split, _ in SPLITS:
        files = [rel for rel, _ in items[split]]
        labels = np.array([lab for _, lab in items[split]], dtype=np.int64)
        X = np.empty((len(files), IMG_SIZE, IMG_SIZE), dtype=np.uint8)
        fallbacks, enlarged = [], 0
        for i, rel in enumerate(files):
            gray = load_gray(root, rel)
            out, box, side = process_image(gray)
            X[i] = out
            if side < IMG_SIZE:
                enlarged += 1
            entry = None
            if box is None or done in preview_slot:
                entry = {"original": gray, "processed": out, "box": box, "file": rel,
                         "split": split, "class": class_names[labels[i]]}
            if box is None:
                fallbacks.append(rel)
                if len(fallback_examples) < PREVIEW_COUNT:
                    fallback_examples.append(entry)
            if done in preview_slot:
                preview[preview_slot[done]] = entry
            done += 1
            if done % PROGRESS_EVERY == 0 or done == total:
                print(f"  {done:>5} / {total} images  ({time.perf_counter() - t0:.1f} s)", flush=True)
        results[split] = {"X": X, "y": labels, "files": files,
                          "fallbacks": fallbacks, "enlarged": enlarged}

    tr, te = results["train"], results["test"]

    print("Checking for duplicates...")
    dups = check_duplicates(tr["X"], tr["files"], te["X"], te["files"])

    print(f"Saving {NPZ_PATH.relative_to(SCRIPT_DIR).as_posix()} ...")
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    np.savez(NPZ_PATH,
             X_train=tr["X"], y_train=tr["y"], X_test=te["X"], y_test=te["y"],
             class_names=np.array(class_names),
             train_files=np.array(tr["files"]), test_files=np.array(te["files"]))
    npz_sha = file_sha256(NPZ_PATH)
    pix_sha = pixel_sha256(tr["X"], tr["y"], te["X"], te["y"])
    npz_bytes = NPZ_PATH.stat().st_size

    save_pairs_figure(preview, PREVIEW_PATH,
                      f"{len(preview)} random images (seed {PREVIEW_SEED}): original on top "
                      f"(red box = crop), processed below  |  {machine}")
    if fallback_examples:
        save_pairs_figure(fallback_examples, FALLBACKS_PATH,
                          f"Crop fallbacks (first {len(fallback_examples)}): whole image kept  |  {machine}")
    elif FALLBACKS_PATH.exists():
        FALLBACKS_PATH.unlink()  # stale file from an earlier run

    end_wall = datetime.now()
    total_seconds = time.perf_counter() - t0
    # ---- timed part ends here ----

    info = {
        "sha256": npz_sha,
        "pixel_sha256": pix_sha,
        "pixel_sha256_covers": "X_train, y_train, X_test, y_test as C-contiguous bytes, in that order",
        "machine": machine,
        "platform": platform.platform(),
        "kaggle_dataset": KAGGLE_DATASET,
        "dataset_version": version,
        "download_path": str(download_path),
        "dataset_folder": str(root),
        "npz_file": NPZ_PATH.relative_to(SCRIPT_DIR).as_posix(),
        "npz_size_bytes": npz_bytes,
        "class_names": class_names,
        "counts": {"train": count_per_class(tr["y"], class_names),
                   "test": count_per_class(te["y"], class_names)},
        "settings": {
            "img_size": IMG_SIZE,
            "crop_threshold": CROP_THRESHOLD,
            "crop_margin": CROP_MARGIN,
            "blur_kernel": list(BLUR_KERNEL),
            "erode_iterations": MORPH_ITERATIONS,
            "dilate_iterations": MORPH_ITERATIONS,
            "morph_kernel": "3x3 ones",
            "min_box_fraction": MIN_BOX_FRACTION,
            "grayscale": "Pillow convert('L')",
            "pad": "black (0), equal on both sides, odd pixel bottom/right",
            "resize": "cv2.INTER_AREA",
            "dtype": "uint8 (0-255), not normalised",
            "file_order": "sorted by forward-slash path relative to the dataset folder",
            "preview_seed": PREVIEW_SEED,
        },
        "fallbacks": {s: {"count": len(results[s]["fallbacks"]), "files": results[s]["fallbacks"]}
                      for s in ("train", "test")},
        "enlarged_to_img_size": {s: results[s]["enlarged"] for s in ("train", "test")},
        "duplicates": dups,
        "versions": versions,
        "start_time": start_wall.strftime(TIME_FMT),
        "end_time": end_wall.strftime(TIME_FMT),
        "total_seconds": round(total_seconds, 3),
    }
    with open(INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    # ---- printout ----
    def class_line(counts):
        return ", ".join(f"{c} {counts[c]}" for c in class_names)

    o = dups["train_test_overlap"]
    print("\n" + "=" * 72)
    print("DATASET READY")
    print("=" * 72)
    print(f"Machine        : {machine}")
    print(f"Start time     : {info['start_time']}")
    print(f"End time       : {info['end_time']}")
    print(f"Total time     : {total_seconds:.1f} s")
    for s in ("train", "test"):
        c = info["counts"][s]
        print(f"{s.capitalize():<5} images   : {c['total']:>5}  ({class_line(c)})"
              f"   expected about {EXPECTED_TOTALS[s]}")
    print(f"Crop fallbacks : train {len(tr['fallbacks'])}, test {len(te['fallbacks'])}")
    print("Duplicates (identical after processing; reported only, nothing removed):")
    for s in ("train", "test"):
        d = dups[s]
        print(f"  inside {s:<5}  : {d['extra_copies']} extra copies ({d['duplicate_groups']} groups)")
    print(f"  train vs test : {o['test_images_also_in_train']} test images also appear in train "
          f"({o['unique_images_in_both']} unique images)")
    print(f"File           : {info['npz_file']}  ({npz_bytes / 1e6:.1f} MB, {npz_bytes:,} bytes)")
    print(f"File sha256    : {npz_sha}")
    print(f"Also saved     : {INFO_PATH.name}, {PREVIEW_PATH.name}"
          + (f", {FALLBACKS_PATH.name}" if fallback_examples else ""))
    print()
    print(f"PIXEL FINGERPRINT: {pix_sha}")
    print()
    print("Compare the PIXEL FINGERPRINT with the other machine's. They should be identical.")


if __name__ == "__main__":
    main()
