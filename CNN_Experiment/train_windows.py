"""
train_windows.py - CNN training script for the research project

    "Is a CPU or GPU better value for money when training a CNN,
     and does the answer change as the model gets bigger?"

How to run
----------
    python train_windows.py                 (asks two questions, then type go)
    python train_windows.py --model small --device gpu
    python train_windows.py --model large --device cpu --dry-run

What it does
------------
1. Trains one setup (model x device) for TRIALS trials of EPOCHS epochs each.
   Trial n always uses seed n, so trial n starts from the same weights and sees
   the images in the same order on every device and every machine.
2. Saves every epoch and every trial to CSV files the moment a trial finishes,
   so a crash or power cut never leaves half a trial in the results.
3. Pauses for "go" every BREAK_EVERY trials. Breaks are never timed.
4. Resumes from the first missing trial when run again, and records any trial
   that was cut off (power cut, crash, closed window) in interruptions.csv.
5. At the end, copies the most accurate model to the models/ folder.

Energy is NOT measured here. It is logged outside the script by a power logger
(HWiNFO64). This script records exact timestamps so that the power log
can be lined up with each trial afterwards.
"""

# =============================================================================
# CONFIG - the experiment's settings. Do not change these mid-experiment.
# =============================================================================
MACHINE         = "WINDOWS" # name of this computer, used in every label
TRIALS          = 50        # trials per setup (same for every setup)
EPOCHS          = 100       # epochs per trial
BREAK_EVERY     = 10        # pause for "go" after every 10 trials
BATCH_SIZE      = 128       # training batch size
EVAL_BATCH_SIZE = 512       # test-set batch size (affects speed only, not results)
LEARNING_RATE   = 0.001     # Adam
IMG_SIZE        = 128       # images are 128 x 128 greyscale
DATA_FILE       = "data/brain_mri_128_gray.npz"
DATA_INFO_FILE  = "data/dataset_info.json"
SANITY_MIN_ACC  = 0.35      # stop if trial 1 ends below this (chance = 25%)

# Dry run (--dry-run): a quick test of the whole script with tiny settings.
DRY_RUN_TRIALS      = 2
DRY_RUN_EPOCHS      = 2
DRY_RUN_BREAK_EVERY = 1
# =============================================================================

import argparse
import atexit
import csv
import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

# Everything is found relative to this file, so it works from any folder.
ROOT = Path(__file__).resolve().parent

NUM_CLASSES = 4
WARMUP_BATCHES = 5
PROGRESS_EVERY = 10  # print a progress line every 10 epochs

# Labels used in folder names, CSV columns and the model file name.
MODEL_LABELS = {"small": "Small(LeNet-5)", "large": "Large(AlexNet)"}
DEVICE_LABELS = {"cpu": "CPU", "gpu": "GPU"}
EXPECTED_PARAMS = {"small": 61_196, "large": 57_020_228}

# CSV columns (in order).
EPOCH_COLUMNS = ["machine", "model", "device", "trial", "seed", "epoch",
                 "epoch_start", "epoch_end", "train_time_s", "eval_time_s",
                 "train_loss", "test_acc"]
TRIAL_COLUMNS = ["machine", "model", "device", "trial", "seed",
                 "trial_start", "trial_end", "trial_start_unix", "trial_end_unix",
                 "total_time_s", "train_time_s", "eval_time_s",
                 "final_test_acc", "best_epoch_test_acc"]
SESSION_COLUMNS = ["session", "event", "timestamp", "unix_time",
                   "last_completed_trial", "note"]
INTERRUPTION_COLUMNS = ["trial", "trial_started_at", "detected_at"]


# =============================================================================
# Small helpers
# =============================================================================
def now():
    """Current local time as ('YYYY-MM-DD HH:MM:SS.mmm', Unix seconds).
    Both come from the same clock reading, so they always agree."""
    ms = int(time.time() * 1000)  # whole milliseconds since 1970
    text = f"{datetime.fromtimestamp(ms // 1000):%Y-%m-%d %H:%M:%S}.{ms % 1000:03d}"
    return text, ms / 1000


def stop(message, code=1):
    """Print a message and end the script."""
    print("\n" + message)
    sys.exit(code)


def ask(prompt):
    """Read one line from the keyboard. A closed input counts as 'q'."""
    try:
        return input(prompt).strip()
    except EOFError:
        print()
        return "q"


def wait_for_go(prompt):
    """Wait until the user types go (any case). Returns False if they type q."""
    answer = ask(prompt).lower()
    while answer not in ("go", "q"):
        answer = ask("Please type go (or q to quit): ").lower()
    if answer == "q":
        return False
    print(f"go typed at {datetime.now():%Y-%m-%d %H:%M:%S}")
    return True


def run_cmd(command, timeout=20):
    """Run a system command and return its output ('' if it fails)."""
    try:
        result = subprocess.run(command, capture_output=True, text=True,
                                errors="replace", timeout=timeout)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def when_not_open(path, action):
    """Do a file action. If the file is open in Excel, wait and try again,
    so a finished trial is never lost."""
    while True:
        try:
            return action()
        except PermissionError:
            print(f"{Path(path).name} is open in another program (Excel?). "
                  "Close it, retrying in 5 s...")
            time.sleep(5)


def file_sha256(path):
    """SHA-256 fingerprint of a file (same method as prepare_dataset.py)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    """Write JSON safely: write a temporary file, then swap it in.
    A crash mid-write can then never leave a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    when_not_open(path, lambda: os.replace(tmp, path))


def config_values():
    """All CONFIG values, as used in this run (dry-run values if --dry-run)."""
    return {
        "MACHINE": MACHINE, "TRIALS": TRIALS, "EPOCHS": EPOCHS,
        "BREAK_EVERY": BREAK_EVERY, "BATCH_SIZE": BATCH_SIZE,
        "EVAL_BATCH_SIZE": EVAL_BATCH_SIZE, "LEARNING_RATE": LEARNING_RATE,
        "IMG_SIZE": IMG_SIZE, "DATA_FILE": DATA_FILE,
        "DATA_INFO_FILE": DATA_INFO_FILE, "SANITY_MIN_ACC": SANITY_MIN_ACC,
    }


def software_versions():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }


# =============================================================================
# CSV files: append safely, and repair after a crash
# =============================================================================
def append_rows(path, columns, rows):
    """Append rows to a CSV (header added if the file is new), then force
    the data onto the disk so a power cut straight afterwards loses nothing."""
    new_file = not path.exists() or path.stat().st_size == 0
    if not new_file:
        # If a power cut left a half-written last line, start on a new line.
        with open(path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                with when_not_open(path, lambda: open(path, "a", encoding="utf-8")) as fa:
                    fa.write("\n")
    with when_not_open(path, lambda: open(path, "a", newline="", encoding="utf-8")) as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        if new_file:
            writer.writeheader()
        writer.writerows(rows)
        f.flush()
        os.fsync(f.fileno())


def read_rows(path, columns, keep=None):
    """Read a results CSV. Rows that are incomplete (half-written in a crash)
    or rejected by keep(row) are removed from the file and not returned."""
    if not path.exists() or path.stat().st_size == 0:
        return []
    with when_not_open(path, lambda: open(path, newline="", encoding="utf-8")) as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            stop(f"{path} has unexpected columns. Was it made by a different "
                 f"version of this script? Move it away and run again.")
        rows = list(reader)

    def complete(row):
        return all(row.get(c) not in (None, "") for c in columns) and row["trial"].isdigit()

    good = [r for r in rows if complete(r) and (keep is None or keep(r))]
    if len(good) != len(rows):
        print(f"  Tidied {path.name}: removed {len(rows) - len(good)} row(s) "
              f"from an unfinished trial.")
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(good)
        when_not_open(path, lambda: os.replace(tmp, path))
    return good


class SessionLog:
    """Writes sessions.csv: one row per event (session_start, go, warmup_done,
    break, finished, quit) with exact timestamps for lining up the power log."""

    def __init__(self, path):
        self.path = path
        earlier = 0
        if path.exists():
            with when_not_open(path, lambda: open(path, newline="", encoding="utf-8")) as f:
                earlier = sum(1 for r in csv.DictReader(f) if r.get("event") == "session_start")
        self.session = earlier + 1

    def write(self, event, last_completed_trial, note=""):
        timestamp, unix_time = now()
        append_rows(self.path, SESSION_COLUMNS, [{
            "session": self.session, "event": event, "timestamp": timestamp,
            "unix_time": f"{unix_time:.3f}",
            "last_completed_trial": last_completed_trial, "note": note,
        }])


class ResultsPaths:
    """All the files for one setup, e.g. results/WINDOWS_Small(LeNet-5)_GPU/."""

    def __init__(self, results_dir, models_dir):
        self.dir = results_dir
        self.models_dir = models_dir
        self.epochs = results_dir / "epochs.csv"
        self.trials = results_dir / "trials.csv"
        self.sessions = results_dir / "sessions.csv"
        self.interruptions = results_dir / "interruptions.csv"
        self.run_info = results_dir / "run_info.json"
        self.summary = results_dir / "summary.csv"
        self.marker = results_dir / "in_progress.json"
        self.best_pth = results_dir / "best_model_so_far.pth"
        self.best_json = results_dir / "best_model_so_far.json"
        # A new best model is first written to these, then swapped in.
        self.best_pth_tmp = results_dir / "best_model_so_far.pth.tmp"
        self.best_json_tmp = results_dir / "best_model_so_far.json.tmp"


# =============================================================================
# Windows-specific parts. train_mac.py differs only in these functions, in
# MACHINE, in the AlexNet avgpool test below, and in the small Windows file
# fixes (UTF-8, and waiting when a results file is open in Excel).
# =============================================================================
def get_device(device_key):
    """CPU, or the NVIDIA GPU through CUDA. Never falls back."""
    if device_key == "cpu":
        return torch.device("cpu")
    if not torch.cuda.is_available():
        stop("GPU was chosen, but PyTorch cannot use the NVIDIA GPU (CUDA not available).\n"
             "Nothing was run. This script never switches to the CPU by itself.\n"
             "Check that the project's .venv is active (.venv\\Scripts\\Activate.ps1)\n"
             f"and that the cu130 build of PyTorch is installed (this one is {torch.__version__}).")
    return torch.device("cuda")


def sync(device):
    """Wait for the GPU to finish all queued work, so the timer reading is exact.
    (GPU work runs in the background; without this the timer would stop early.)"""
    if device.type == "cuda":
        torch.cuda.synchronize()


ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def set_awake(flags):
    """Tell Windows whether this program needs the PC awake. False if it failed."""
    try:
        return ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(flags)) != 0
    except (AttributeError, OSError):
        return False


def keep_awake():
    """Stop the PC from sleeping. Undone however the script ends."""
    if set_awake(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        atexit.register(set_awake, ES_CONTINUOUS)
        print("Keeping the PC awake until this script ends (the screen may still turn off).")
    else:
        print("WARNING: could not keep the PC awake. It may sleep during training.")


def check_charger():
    """A desktop has no battery, so this only records the Windows power plan."""
    scheme = run_cmd(["powercfg", "/getactivescheme"])
    plan = scheme[scheme.find("(") + 1:scheme.rfind(")")] if "(" in scheme else "unknown"
    print(f"Power: mains (desktop). Windows power plan: {plan}.")
    return f"power: mains (desktop); plan: {plan}"


def cpu_name():
    try:
        import winreg
        key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return "unknown"


def memory_gb():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
             "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return round(status.ullTotalPhys / 1024**3, 1)
    except (AttributeError, OSError):
        pass
    return "unknown"


def cudnn_version():
    try:
        return torch.backends.cudnn.version() or "unknown"
    except RuntimeError:
        return "unknown"


def hardware_info():
    """CPU, GPU, memory and driver for run_info.json. The GPU details come from
    nvidia-smi rather than torch.cuda, so a CPU run never starts up the GPU."""
    cores = run_cmd(["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_Processor).NumberOfCores"], timeout=60)
    smi = run_cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                   "--format=csv,noheader,nounits"]).splitlines()
    gpu = [part.strip() for part in smi[0].split(",")] if smi else []
    if len(gpu) != 3:
        gpu = ["unknown", "unknown", "unknown"]
    cpu = cpu_name()
    return {
        "os": "Windows",
        "os_version": platform.version(),
        "os_build": platform.platform(),
        "chip": f"{cpu} + {gpu[0]}",  # used by the resume check
        "cpu": cpu,
        "cpu_cores": cores or "unknown",
        "cpu_threads": os.cpu_count(),
        "memory_gb": memory_gb(),
        "gpu": gpu[0],
        "gpu_vram_gb": round(int(gpu[1]) / 1024, 1) if gpu[1].isdigit() else "unknown",
        "nvidia_driver": gpu[2],
        "cuda": torch.version.cuda or "unknown",
        "cudnn": cudnn_version(),
    }


def device_name(device, hw):
    if device.type == "cuda":
        return f"{hw['gpu']} ({hw['gpu_vram_gb']} GB, CUDA {hw['cuda']})"
    return f"{hw['cpu']} ({hw['cpu_cores']} cores / {hw['cpu_threads']} threads)"


# =============================================================================
# AlexNet avgpool fallback (not needed on Windows)
#
# CUDA and the CPU both run AlexNet's AdaptiveAvgPool2d((6, 6)) natively, and the
# Mac ran it correctly too, so it is never replaced on either machine. This class
# is kept only so that the model code is identical to train_mac.py.
# =============================================================================
class RepeatTo6x6(nn.Module):
    """Stand-in for AdaptiveAvgPool2d((6, 6)) when the input is 3x3.

    With a 3x3 input, each of the 6x6 output cells of AdaptiveAvgPool2d
    averages exactly ONE input cell (output rows 0,1 <- row 0; 2,3 <- row 1;
    4,5 <- row 2; the same for columns). So the operation simply repeats each
    cell twice in height and width. This module does exactly that. It has no
    weights, and start-up proves it gives bit-for-bit the same output."""

    def forward(self, x):
        if tuple(x.shape[-2:]) != (3, 3):
            raise ValueError(f"RepeatTo6x6 expects a 3x3 input, got {tuple(x.shape[-2:])}")
        return x.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)


def decide_alexnet_avgpool():
    """Returns (replaced, note). Nothing needs replacing on Windows."""
    return False, ("Windows: CUDA and CPU run AdaptiveAvgPool2d((6, 6)) natively; "
                   "nothing replaced")


# =============================================================================
# Models
# =============================================================================
class LeNet5(nn.Module):
    """LeNet-5 (LeCun et al., 1998), with its original tanh and average pooling.
    The only change: a 4x4 average pool first, because LeNet-5 expects 32x32."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.net = nn.Sequential(
            nn.AvgPool2d(4),                                   # 1x128x128 -> 1x32x32
            nn.Conv2d(1, 6, 5), nn.Tanh(), nn.AvgPool2d(2),    # -> 6x28x28 -> 6x14x14
            nn.Conv2d(6, 16, 5), nn.Tanh(), nn.AvgPool2d(2),   # -> 16x10x10 -> 16x5x5
            nn.Conv2d(16, 120, 5), nn.Tanh(), nn.Flatten(),    # -> 120x1x1 -> 120
            nn.Linear(120, 84), nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class AlexNetGrey(nn.Module):
    """torchvision's AlexNet, unchanged, fed with greyscale images.
    The single grey channel is repeated to 3 channels with expand(), which
    does not copy any data."""

    def __init__(self, num_classes=NUM_CLASSES, replace_avgpool=False):
        super().__init__()
        self.alexnet = torchvision.models.alexnet(weights=None, num_classes=num_classes)
        if replace_avgpool:
            self.alexnet.avgpool = RepeatTo6x6()

    def forward(self, x):
        return self.alexnet(x.expand(-1, 3, -1, -1))


def build_model(model_key, replace_avgpool):
    """Builds the model on the CPU (move it to the device afterwards)."""
    if model_key == "small":
        return LeNet5()
    return AlexNetGrey(replace_avgpool=replace_avgpool)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# Data
# =============================================================================
def load_dataset(device):
    """Load the prepared dataset once, check it, and put it on the device."""
    data_path, info_path = ROOT / DATA_FILE, ROOT / DATA_INFO_FILE
    for path in (data_path, info_path):
        if not path.exists():
            stop(f"Missing {path}. Run prepare_dataset.py first.")
    info = json.loads(info_path.read_text(encoding="utf-8"))

    print(f"Checking the dataset fingerprint (SHA-256) of {DATA_FILE}...")
    sha = file_sha256(data_path)
    if sha != info["sha256"]:
        stop(f"The dataset copy is wrong: its SHA-256 does not match {DATA_INFO_FILE}.\n"
             f"  file     : {sha}\n  expected : {info['sha256']}\n"
             "Copy the correct file (or re-run prepare_dataset.py) and try again.")
    print("  OK: the dataset file matches dataset_info.json.")

    with np.load(data_path, allow_pickle=False) as d:
        X_train, y_train = d["X_train"], d["y_train"]
        X_test, y_test = d["X_test"], d["y_test"]
        class_names = [str(c) for c in d["class_names"]]

    if X_train.shape[1:] != (IMG_SIZE, IMG_SIZE) or X_test.shape[1:] != (IMG_SIZE, IMG_SIZE):
        stop(f"Images should be {IMG_SIZE}x{IMG_SIZE}, got {X_train.shape[1:]} and {X_test.shape[1:]}.")
    if len(class_names) != NUM_CLASSES or set(np.unique(np.concatenate([y_train, y_test]))) != set(range(NUM_CLASSES)):
        stop(f"Expected {NUM_CLASSES} classes (labels 0-3), got {class_names}.")

    def images(X):
        # uint8 -> float32 in [0, 1], shape N x 1 x 128 x 128. The division is
        # done on the CPU so both devices get bit-identical inputs. Then the
        # whole set moves to the device once (no per-batch copying).
        return torch.from_numpy(X).unsqueeze(1).float().div_(255.0).to(device)

    data = {
        "X_train": images(X_train), "y_train": torch.from_numpy(y_train).long().to(device),
        "X_test": images(X_test), "y_test": torch.from_numpy(y_test).long().to(device),
        "class_names": class_names, "sha256": info["sha256"],
        "pixel_sha256": info.get("pixel_sha256", ""),
    }
    print(f"  Train: {len(y_train)} images, test: {len(y_test)} images, "
          f"classes: {', '.join(class_names)}. Loaded onto {device.type.upper()} once.")
    return data


# =============================================================================
# Training and evaluation
# =============================================================================
def train_one_epoch(model, optimiser, loss_fn, X, y, generator, device):
    """One pass over the training set. Returns the summed loss as a tensor on
    the device (read once per epoch, so the GPU is never forced to wait)."""
    model.train()
    n = len(y)
    # Shuffle with a CPU generator seeded by the trial: the batch order is then
    # identical on every device and machine. The last partial batch is kept.
    order = torch.randperm(n, generator=generator).to(device)
    loss_sum = torch.zeros((), device=device)
    for start in range(0, n, BATCH_SIZE):
        idx = order[start:start + BATCH_SIZE]
        xb, yb = X[idx], y[idx]
        optimiser.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimiser.step()
        loss_sum += loss.detach() * len(idx)
    return loss_sum


@torch.no_grad()
def evaluate(model, X, y, device):
    """Number of correctly classified test images, as a tensor on the device."""
    model.eval()
    correct = torch.zeros((), dtype=torch.long, device=device)
    for start in range(0, len(y), EVAL_BATCH_SIZE):
        outputs = model(X[start:start + EVAL_BATCH_SIZE])
        correct += (outputs.argmax(dim=1) == y[start:start + EVAL_BATCH_SIZE]).sum()
    return correct


def check_model(model_key, replace_avgpool, data, device):
    """Check the parameter count, then run one test batch (forward + backward)."""
    model = build_model(model_key, replace_avgpool)
    params = count_parameters(model)
    expected = EXPECTED_PARAMS[model_key]
    print(f"Trainable parameters: {params:,} (expected {expected:,})")
    if params != expected:
        stop(f"Parameter count {params:,} does not match the expected {expected:,}. Stopping.")
    print("  OK: parameter count matches.")

    model = model.to(device).train()
    xb, yb = data["X_train"][:BATCH_SIZE], data["y_train"][:BATCH_SIZE]
    loss = nn.CrossEntropyLoss()(model(xb), yb)
    loss.backward()
    sync(device)
    if not torch.isfinite(loss):
        stop("The test batch gave a non-finite loss. Stopping.")
    print(f"  OK: one test batch (forward + backward) ran on {device.type.upper()} "
          f"(loss {loss.item():.4f}).")
    return params


def warm_up(model_key, replace_avgpool, data, device):
    """Untimed warm-up: a few training batches on a throwaway model, so GPU
    start-up costs never land in the first timed trial."""
    model = build_model(model_key, replace_avgpool).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for b in range(WARMUP_BATCHES):
        xb = data["X_train"][b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        yb = data["y_train"][b * BATCH_SIZE:(b + 1) * BATCH_SIZE]
        optimiser.zero_grad()
        loss_fn(model(xb), yb).backward()
        optimiser.step()
    sync(device)


def run_trial(trial, setup, data, device):
    """Train one trial from scratch. Returns (trial_row, epoch_rows, model)."""
    seed = trial
    labels = {"machine": MACHINE, "model": setup["model_label"], "device": setup["device_label"]}
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    sync(device)
    trial_t0 = time.perf_counter()
    trial_start, trial_start_unix = now()

    # Same seed -> same starting weights on every device (built on the CPU first).
    torch.manual_seed(seed)
    model = build_model(setup["model_key"], setup["replace_avgpool"]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    shuffle_generator = torch.Generator().manual_seed(seed)  # CPU generator

    epoch_rows = []
    train_total = eval_total = 0.0
    for epoch in range(1, EPOCHS + 1):
        sync(device)
        t0 = time.perf_counter()
        epoch_start, _ = now()

        loss_sum = train_one_epoch(model, optimiser, loss_fn, X_train, y_train,
                                   shuffle_generator, device)
        sync(device)
        t1 = time.perf_counter()

        correct = evaluate(model, X_test, y_test, device)
        sync(device)
        t2 = time.perf_counter()
        epoch_end, _ = now()

        # Read the results from the device once per epoch (outside the timers).
        train_loss = loss_sum.item() / len(y_train)
        test_acc = correct.item() / len(y_test)
        train_time, eval_time = t1 - t0, t2 - t1
        train_total += train_time
        eval_total += eval_time

        epoch_rows.append({**labels, "trial": trial, "seed": seed, "epoch": epoch,
                           "epoch_start": epoch_start, "epoch_end": epoch_end,
                           "train_time_s": f"{train_time:.6f}", "eval_time_s": f"{eval_time:.6f}",
                           "train_loss": f"{train_loss:.6f}", "test_acc": f"{test_acc:.6f}"})

        if epoch % PROGRESS_EVERY == 0 or epoch == EPOCHS:
            print(f"    epoch {epoch:3d}/{EPOCHS}  loss {train_loss:.4f}  "
                  f"test acc {test_acc * 100:6.2f}%  (train {train_time:.2f}s, eval {eval_time:.2f}s)")

    trial_t1 = time.perf_counter()
    trial_end, trial_end_unix = now()

    accuracies = [float(r["test_acc"]) for r in epoch_rows]
    trial_row = {**labels, "trial": trial, "seed": seed,
                 "trial_start": trial_start, "trial_end": trial_end,
                 "trial_start_unix": f"{trial_start_unix:.3f}",
                 "trial_end_unix": f"{trial_end_unix:.3f}",
                 "total_time_s": f"{trial_t1 - trial_t0:.6f}",
                 "train_time_s": f"{train_total:.6f}", "eval_time_s": f"{eval_total:.6f}",
                 "final_test_acc": f"{accuracies[-1]:.6f}",
                 "best_epoch_test_acc": f"{max(accuracies):.6f}"}
    return trial_row, epoch_rows, model


# =============================================================================
# Saving a finished trial (crash-safe) and recovering after a crash
# =============================================================================
def save_finished_trial(paths, setup, trial_row, epoch_rows, model, is_new_best):
    """Save a finished trial in an order that is safe at every step:
      1. a new best model is first written to .tmp files,
      2. the epoch rows, then the trial row, are appended (the trial row is
         the moment the trial counts as done),
      3. the .tmp files are swapped in as best_model_so_far.*,
      4. the in-progress marker is deleted.
    If the script dies at any point, the next start-up tidies up correctly."""
    if is_new_best:
        weights = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        torch.save(weights, paths.best_pth_tmp)
        paths.best_json_tmp.write_text(json.dumps({
            "trial": int(trial_row["trial"]), "seed": int(trial_row["seed"]),
            "final_test_acc": float(trial_row["final_test_acc"]),
            "setup_tag": setup["tag"], "model": setup["model_label"],
            "device": setup["device_label"], "trial_end": trial_row["trial_end"],
        }, indent=2), encoding="utf-8")
    append_rows(paths.epochs, EPOCH_COLUMNS, epoch_rows)
    append_rows(paths.trials, TRIAL_COLUMNS, [trial_row])
    promote_best_model(paths)
    paths.marker.unlink(missing_ok=True)


def promote_best_model(paths):
    """Swap a waiting new-best model (.tmp files) into place."""
    if paths.best_pth_tmp.exists():
        when_not_open(paths.best_pth, lambda: os.replace(paths.best_pth_tmp, paths.best_pth))
    if paths.best_json_tmp.exists():
        when_not_open(paths.best_json, lambda: os.replace(paths.best_json_tmp, paths.best_json))


def recover_and_load(paths):
    """Read the finished trials, and deal with a trial that was cut off."""
    append_rows(paths.interruptions, INTERRUPTION_COLUMNS, [])  # header only, so the file always exists
    trial_rows = read_rows(paths.trials, TRIAL_COLUMNS)
    done = {int(r["trial"]) for r in trial_rows}

    if paths.marker.exists():
        try:
            marker = json.loads(paths.marker.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            marker = {"trial": "unknown", "started_at": "unknown"}
        trial = marker.get("trial")
        if trial in done:
            # The trial was fully saved; only the last tidy-up step was missed.
            promote_best_model(paths)
        else:
            detected_at, _ = now()
            append_rows(paths.interruptions, INTERRUPTION_COLUMNS, [{
                "trial": trial, "trial_started_at": marker.get("started_at"),
                "detected_at": detected_at}])
            print(f"\nNOTE: trial {trial} (started {marker.get('started_at')}) was cut off "
                  "(power cut, crash or closed window).\n"
                  "  It is recorded in interruptions.csv and will be rerun from scratch.")
            for leftover in (paths.best_pth_tmp, paths.best_json_tmp):
                leftover.unlink(missing_ok=True)
        paths.marker.unlink()

    # Remove epoch rows that belong to a trial that never finished.
    read_rows(paths.epochs, EPOCH_COLUMNS, keep=lambda r: int(r["trial"]) in done)
    return sorted(trial_rows, key=lambda r: int(r["trial"]))


def write_marker(paths, trial):
    started_at, started_unix = now()
    write_json(paths.marker, {"trial": trial, "seed": trial,
                              "started_at": started_at, "started_unix": started_unix})


def load_best_so_far(paths):
    """Final test accuracy of the best model saved so far, or -1 if none yet."""
    if paths.best_json.exists() and paths.best_pth.exists():
        return json.loads(paths.best_json.read_text(encoding="utf-8"))["final_test_acc"]
    return -1.0


# =============================================================================
# run_info.json
# =============================================================================
def make_run_info(setup, device, hw, params, data):
    created_at, _ = now()
    return {
        "setup_tag": setup["tag"], "machine": MACHINE,
        "model": setup["model_label"], "device": setup["device_label"],
        "device_name": device_name(device, hw), "dry_run": setup["dry_run"],
        "created_at": created_at,
        "hardware": hw,
        "versions": software_versions(),
        "torch_num_threads": torch.get_num_threads(),
        "parameter_count": params,
        "dataset": {"file": DATA_FILE, "sha256": data["sha256"],
                    "pixel_sha256": data["pixel_sha256"], "class_names": data["class_names"]},
        "config": config_values(),
        "alexnet_avgpool_replaced": setup["replace_avgpool"] if setup["model_key"] == "large" else None,
        "alexnet_avgpool_note": setup["avgpool_note"],
        "resumed_after_changes": [],
    }


def save_or_check_run_info(paths, info):
    """First run: save run_info.json. Resume: warn if something important changed."""
    if not paths.run_info.exists():
        write_json(paths.run_info, info)
        return
    old = json.loads(paths.run_info.read_text(encoding="utf-8"))
    checks = [
        ("PyTorch version", old.get("versions", {}).get("torch"), info["versions"]["torch"]),
        ("chip", old.get("hardware", {}).get("chip"), info["hardware"]["chip"]),
        ("CONFIG values", old.get("config"), info["config"]),
        ("AlexNet avgpool replaced", old.get("alexnet_avgpool_replaced"), info["alexnet_avgpool_replaced"]),
    ]
    changes = [(name, a, b) for name, a, b in checks if a != b]
    if not changes:
        return
    print("\nWARNING: this results folder was started with different settings:")
    for name, before, after in changes:
        print(f"  {name}: before = {before}, now = {after}")
    print("Mixing them would make the trials not comparable.")
    if ask("Type yes to continue anyway: ").lower() != "yes":
        stop("Stopped. Nothing was changed.", 0)
    at, _ = now()
    old.setdefault("resumed_after_changes", []).append(
        {"at": at, "changes": [{"what": n, "before": a, "now": b} for n, a, b in changes]})
    write_json(paths.run_info, old)


# =============================================================================
# Checks, breaks and the end of training
# =============================================================================
def sanity_check(trial_row, dry_run):
    """Trial 1 must learn something. Returns False if training must stop."""
    acc = float(trial_row["final_test_acc"])
    if acc >= SANITY_MIN_ACC:
        print(f"  Sanity check passed: trial 1 reached {acc * 100:.2f}% "
              f"(minimum {SANITY_MIN_ACC * 100:.0f}%).")
        return True
    if dry_run:
        print(f"  [dry run] sanity check: trial 1 reached only {acc * 100:.2f}% after "
              f"{EPOCHS} epochs. A real run would stop here; the dry run carries on.")
        return True
    print(f"\nTrial 1 only reached {acc * 100:.2f}%. The model is not learning. Do not continue. "
          "Ask Claude about the learning rate (likely 0.0001 for BOTH models), "
          "then delete this results folder and restart.")
    return False


def format_duration(seconds):
    """Readable duration: '42.0 s', '4.2 min' or '3.3 h'."""
    if seconds < 60:
        return f"{seconds:.1f} s"
    if seconds < 3600:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def trial_summary_line(trial_row, trial_rows):
    """One line per finished trial, e.g.
        Trial 3/50 done (6%) | final acc 74.1% | 4.2 min | about 3.3 h left
    Time left = mean time of all trials finished so far x trials still to do
    (breaks not included). It is only printed, never saved."""
    done = len(trial_rows)
    left = TRIALS - done
    trial_time = float(trial_row["total_time_s"])
    mean_time = np.mean([float(r["total_time_s"]) for r in trial_rows])
    time_left = f"about {format_duration(mean_time * left)} left" if left else "no trials left"
    return (f"Trial {trial_row['trial']}/{TRIALS} done ({100 * done / TRIALS:.0f}%) | "
            f"final acc {float(trial_row['final_test_acc']) * 100:.1f}% | "
            f"{format_duration(trial_time)} | {time_left}")


def print_block_summary(trial_rows, last_trial):
    block = [r for r in trial_rows if last_trial - BREAK_EVERY < int(r["trial"]) <= last_trial]
    mean_acc = np.mean([float(r["final_test_acc"]) for r in block])
    mean_time = np.mean([float(r["total_time_s"]) for r in block])
    print(f"\n--- Block summary: trials done {last_trial}/{TRIALS} | "
          f"trials {last_trial - BREAK_EVERY + 1}-{last_trial}: "
          f"mean final accuracy {mean_acc * 100:.2f}%, mean trial time {mean_time:.1f}s ---")


def final_model_name(setup, trial_rows):
    """models/{setup tag}_{date training finished}, date from the last trial's end."""
    date = trial_rows[-1]["trial_end"][:10]
    return f"{setup['tag']}_{date}"


def write_summary(paths, setup):
    df = pd.read_csv(paths.trials).sort_values("trial").reset_index(drop=True)
    best = df.loc[df["final_test_acc"].idxmax()]  # first max = earlier trial on ties
    summary = pd.DataFrame([{
        "machine": MACHINE, "model": setup["model_label"], "device": setup["device_label"],
        "n_trials": len(df),
        "mean_total_time_s": df["total_time_s"].mean(),
        "std_total_time_s": df["total_time_s"].std(),       # sample std (n - 1)
        "mean_train_time_s": df["train_time_s"].mean(),
        "mean_eval_time_s": df["eval_time_s"].mean(),
        "mean_final_test_acc": df["final_test_acc"].mean(),
        "std_final_test_acc": df["final_test_acc"].std(),   # sample std (n - 1)
        "best_final_test_acc": best["final_test_acc"],
        "best_trial": int(best["trial"]),
    }])
    summary.to_csv(paths.summary, index=False, float_format="%.6f")


def finish_training(paths, setup, trial_rows, run_info, log):
    """After the last trial: final model file + its .json, summary.csv, log."""
    if not paths.best_pth.exists():
        stop(f"{paths.best_pth} is missing, so the final model cannot be saved.")
    name = final_model_name(setup, trial_rows)
    paths.models_dir.mkdir(parents=True, exist_ok=True)
    final_pth = paths.models_dir / f"{name}.pth"
    final_json = paths.models_dir / f"{name}.json"
    shutil.copy2(paths.best_pth, final_pth)

    best = json.loads(paths.best_json.read_text(encoding="utf-8"))
    write_json(final_json, {
        "file": final_pth.name,
        "trial": best["trial"], "seed": best["seed"],
        "final_test_acc": best["final_test_acc"],
        "setup_tag": setup["tag"], "machine": MACHINE,
        "model": setup["model_label"], "device": setup["device_label"],
        "training_finished": trial_rows[-1]["trial_end"],
        "parameter_count": run_info["parameter_count"],
        "alexnet_avgpool_replaced": run_info["alexnet_avgpool_replaced"],
        "config": config_values(),
        "versions": software_versions(),
        "hardware": run_info["hardware"],
        "dataset_sha256": run_info["dataset"]["sha256"],
        "how_to_load": ("from train_windows import build_model; "
                        f"model = build_model('{setup['model_key']}', "
                        f"replace_avgpool={bool(run_info['alexnet_avgpool_replaced'])}); "
                        f"model.load_state_dict(torch.load('{final_pth.name}'))"),
    })
    write_summary(paths, setup)
    log.write("finished", trial_rows[-1]["trial"])

    print("\n" + "=" * 70)
    print(f"Training finished: all {TRIALS} trials of {setup['tag']} are done.")
    print(f"  Best model : trial {best['trial']} (seed {best['seed']}), "
          f"final test accuracy {best['final_test_acc'] * 100:.2f}%")
    print(f"  Model file : {final_pth.relative_to(ROOT)}")
    print(f"  Model info : {final_json.relative_to(ROOT)}")
    print(f"  Results    : {paths.dir.relative_to(ROOT)}/  "
          "(epochs.csv, trials.csv, sessions.csv, summary.csv, run_info.json)")
    print("=" * 70)
    print("Stop your power logger now.")


# =============================================================================
# Start-up questions
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="Train LeNet-5 or AlexNet on CPU or GPU (NVIDIA CUDA).")
    parser.add_argument("--model", choices=["small", "large"], help="small = LeNet-5, large = AlexNet")
    parser.add_argument("--device", choices=["cpu", "gpu"], help="gpu = NVIDIA CUDA")
    parser.add_argument("--dry-run", action="store_true",
                        help=f"quick test: {DRY_RUN_TRIALS} trials x {DRY_RUN_EPOCHS} epochs, "
                             "results in results/_dryrun/, no waiting at breaks")
    parser.add_argument("--no-breaks", action="store_true",
                        help="do not wait for go at the breaks (they are still logged)")
    return parser.parse_args()


def choose(question, options):
    """Ask until the answer is 1 or 2 (or q). options = {'1': key, '2': key}."""
    while True:
        answer = ask(question + "\n> ").lower()
        if answer in options:
            return options[answer]
        if answer == "q":
            stop("Stopped.", 0)
        print("Please type 1 or 2.")


# =============================================================================
# Main
# =============================================================================
def main():
    sys.stdout.reconfigure(errors="replace")  # printing must never crash the run
    sys.stderr.reconfigure(errors="replace")
    global TRIALS, EPOCHS, BREAK_EVERY
    args = parse_args()
    if args.dry_run:
        TRIALS, EPOCHS, BREAK_EVERY = DRY_RUN_TRIALS, DRY_RUN_EPOCHS, DRY_RUN_BREAK_EVERY
        print(f"*** DRY RUN: {TRIALS} trials x {EPOCHS} epochs, break every {BREAK_EVERY}, "
              "results in results/_dryrun/ ***")

    model_key = args.model or choose("Model?  1 = Small (LeNet-5)   2 = Large (AlexNet)",
                                     {"1": "small", "2": "large"})
    device_key = args.device or choose("Device? 1 = CPU   2 = GPU (NVIDIA CUDA)",
                                       {"1": "cpu", "2": "gpu"})
    device = get_device(device_key)

    setup = {"model_key": model_key, "device_key": device_key, "dry_run": args.dry_run,
             "model_label": MODEL_LABELS[model_key], "device_label": DEVICE_LABELS[device_key]}
    setup["tag"] = f"{MACHINE}_{setup['model_label']}_{setup['device_label']}"
    print(f"\nSetup: {setup['tag']}")

    keep_awake()
    power_note = check_charger()

    # ---- Start-up checks: data, AlexNet avgpool, model ----
    print()
    data = load_dataset(device)
    if model_key == "large":
        setup["replace_avgpool"], setup["avgpool_note"] = decide_alexnet_avgpool()
    else:
        setup["replace_avgpool"], setup["avgpool_note"] = False, "not used (LeNet-5)"
    params = check_model(model_key, setup["replace_avgpool"], data, device)

    # ---- Results folder, resume and crash recovery ----
    base = ROOT / "results" / "_dryrun" if args.dry_run else ROOT / "results"
    models_dir = base / "models" if args.dry_run else ROOT / "models"
    paths = ResultsPaths(base / setup["tag"], models_dir)
    paths.dir.mkdir(parents=True, exist_ok=True)

    hw = hardware_info()
    run_info = make_run_info(setup, device, hw, params, data)
    save_or_check_run_info(paths, run_info)
    run_info = json.loads(paths.run_info.read_text(encoding="utf-8"))

    trial_rows = recover_and_load(paths)
    done = {int(r["trial"]) for r in trial_rows}
    remaining = [t for t in range(1, TRIALS + 1) if t not in done]
    last_done = max(done) if done else 0
    best_acc = load_best_so_far(paths)

    log = SessionLog(paths.sessions)
    log.write("session_start", last_done,
              note=f"{power_note}; dry run" if args.dry_run else power_note)

    # Trial 1 already failed the sanity check in an earlier session?
    first = next((r for r in trial_rows if int(r["trial"]) == 1), None)
    if first and not sanity_check(first, args.dry_run):
        log.write("quit", last_done, note="sanity check failed (trial 1)")
        sys.exit(1)

    # Every trial already done: just make sure the final files exist.
    if not remaining:
        name = final_model_name(setup, trial_rows)
        if (paths.models_dir / f"{name}.json").exists():
            stop(f"All {TRIALS} trials of {setup['tag']} are already done.\n"
                 f"Final model: {(paths.models_dir / (name + '.pth')).relative_to(ROOT)}", 0)
        finish_training(paths, setup, trial_rows, run_info, log)
        return

    # ---- Start screen ----
    print("\n" + "=" * 70)
    print(f"  Machine        : {MACHINE}")
    print(f"  Model          : {setup['model_label']}  ({params:,} trainable parameters)")
    print(f"  Device         : {setup['device_label']}  -  {device_name(device, hw)}")
    print(f"  PyTorch        : {torch.__version__}")
    print(f"  Trials done    : {len(done)} / {TRIALS}   (remaining: {len(remaining)}, "
          f"next: trial {remaining[0]})")
    print(f"  Results folder : {paths.dir.relative_to(ROOT)}")
    if setup["model_key"] == "large" and setup["replace_avgpool"]:
        print("  Note           : AlexNet avgpool replaced (identical maths), see run_info.json")
    print("=" * 70)

    current_trial = None
    try:
        if not wait_for_go("Start your power logger now. Type go to begin (q to quit): "):
            log.write("quit", last_done, note="q at start screen")
            stop("Stopped. Nothing was trained.", 0)
        log.write("go", last_done)

        print(f"Warming up ({WARMUP_BATCHES} untimed batches on a throwaway model)...")
        warm_up(model_key, setup["replace_avgpool"], data, device)
        log.write("warmup_done", last_done)
        print("Warm-up done.\n")

        for trial in remaining:
            current_trial = trial
            write_marker(paths, trial)
            print(f"Trial {trial}/{TRIALS} (seed {trial}) started at {datetime.now():%H:%M:%S}")
            trial_row, epoch_rows, model = run_trial(trial, setup, data, device)

            acc = float(trial_row["final_test_acc"])
            is_new_best = acc > best_acc  # ties keep the earlier trial
            save_finished_trial(paths, setup, trial_row, epoch_rows, model, is_new_best)
            del model
            current_trial = None
            if is_new_best:
                best_acc = acc
            trial_rows.append(trial_row)
            last_done = trial

            print("  " + trial_summary_line(trial_row, trial_rows))

            if trial == 1 and not sanity_check(trial_row, args.dry_run):
                log.write("quit", last_done, note="sanity check failed (trial 1)")
                sys.exit(1)

            # Break after every BREAK_EVERY trials (none after the last trial).
            if trial % BREAK_EVERY == 0 and trial < TRIALS:
                print_block_summary(trial_rows, trial)
                log.write("break", last_done)
                print(f"BREAK — type go to continue, or close this window to stop. "
                      f"Run the script again later and it continues from trial {trial + 1}.")
                if args.dry_run:
                    print("[dry run] would pause here")
                elif args.no_breaks:
                    print("Carrying on without a break (--no-breaks).")
                    log.write("go", last_done, note="auto-continue (--no-breaks)")
                elif not wait_for_go("> "):
                    log.write("quit", last_done, note="q at break")
                    stop(f"Stopped. Run the script again later to continue from trial {trial + 1}.", 0)
                else:
                    log.write("go", last_done)
                print()

        finish_training(paths, setup, trial_rows, run_info, log)

    except KeyboardInterrupt:
        if current_trial is None:
            log.write("quit", last_done, note="Ctrl+C")
            stop(f"Stopped with Ctrl+C. Run again later to continue from trial {last_done + 1}.", 0)
        log.write("quit", last_done, note=f"Ctrl+C during trial {current_trial}")
        stop(f"Stopped with Ctrl+C during trial {current_trial}. That trial was not saved; "
             "it will be recorded as an interruption and rerun from scratch next time.", 130)


if __name__ == "__main__":
    main()
