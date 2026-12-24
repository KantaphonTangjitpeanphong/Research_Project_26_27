"""
Keep only the power + temperature columns needed for the CPU vs GPU experiment.
Usage: set INPUT_FILE below, then run:  python filter_power_temp.py

Columns are picked by their Excel column LETTER, because the log has duplicate
header names (e.g. two "Total Power [W]" columns, one per RAM stick).
The script checks each header matches what's expected and warns if not.
"""

import pandas as pd

INPUT_FILE = "large_cpu_log.csv"        # <- change to your file name
OUTPUT_FILE = "power_temp_only.csv"

# Optional: keep every Nth row to shrink it further (1 = keep all rows)
EVERY_NTH_ROW = 1

# Excel letter -> (new short name, text the original header should contain)
COLUMNS = {
    "A":  ("date",              "Date"),
    "B":  ("time",              "Time"),
    "CL": ("cpu_temp_tctl_c",   "CPU (Tctl/Tdie)"),
    "CM": ("cpu_temp_die_avg_c","CPU Die (average)"),
    "DK": ("cpu_power_w",       "CPU Package Power"),
    "FE": ("ram_a2_temp_c",     "SPD Hub Temperature"),
    "FL": ("ram_a2_power_w",    "Total Power"),
    "FP": ("ram_b2_temp_c",     "SPD Hub Temperature"),
    "FW": ("ram_b2_power_w",    "Total Power"),
    "IO": ("gpu_temp_c",        "GPU Temperature"),
    "JH": ("gpu_power_w",       "GPU Power"),
}


def letter_to_index(letters):
    """Excel column letters -> 0-based index (A=0, Z=25, AA=26, ...)."""
    n = 0
    for ch in letters.upper():
        n = n * 26 + (ord(ch) - ord("A") + 1)
    return n - 1


def detect_encoding(path):
    # Sensor loggers often save in Windows encoding, not UTF-8
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            pd.read_csv(path, nrows=0, encoding=enc)
            return enc
        except UnicodeDecodeError:
            continue
    raise RuntimeError("Could not decode the file.")


encoding = detect_encoding(INPUT_FILE)
indices = [letter_to_index(l) for l in COLUMNS]

# Read with header=None so duplicate header names don't get mangled
df = pd.read_csv(INPUT_FILE, header=None, usecols=indices,
                 encoding=encoding, low_memory=False)
df = df[indices]  # keep the order defined above

# --- Check each header matches what we expect ---
header = df.iloc[0].astype(str)
print("Column check:")
ok = True
for (letter, (new_name, expected)), idx in zip(COLUMNS.items(), indices):
    actual = header[idx]
    match = expected.lower() in actual.lower()
    ok &= match
    print(f"  {'OK  ' if match else 'WARN'} {letter:>2} -> {new_name:<20} header: {actual}")
if not ok:
    print("\nWARNING: some headers don't match. Check the column letters before using the output.")

# Drop the header row, rename to short names
df = df.iloc[1:]
df.columns = [name for name, _ in COLUMNS.values()]

# Convert sensor columns to numbers; drop junk rows (loggers often repeat the
# header / add summary rows at the bottom)
sensor_cols = [c for c in df.columns if c not in ("date", "time")]
df[sensor_cols] = df[sensor_cols].apply(pd.to_numeric, errors="coerce")
df = df.dropna(subset=sensor_cols, how="all")

# Combined RAM power (both sticks)
df["ram_power_total_w"] = df["ram_a2_power_w"] + df["ram_b2_power_w"]

if EVERY_NTH_ROW > 1:
    df = df.iloc[::EVERY_NTH_ROW]

df.to_csv(OUTPUT_FILE, index=False)
print(f"\nSaved {len(df)} rows x {len(df.columns)} columns to {OUTPUT_FILE}")
print("\nAverages (quick sanity check vs your baseline table):")
print(df[sensor_cols + ["ram_power_total_w"]].mean().round(2).to_string())
