from pathlib import Path
import csv
import math
import matplotlib.pyplot as plt

# Plot range [s]
a = 33
b = 37

# Use the newest vibration_data*.csv in this folder.
base_dir = Path(__file__).resolve().parent
csv_files = sorted(base_dir.glob("vibration_data*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
if not csv_files:
    raise FileNotFoundError("vibration_data*.csv was not found in this folder")

csv_path = csv_files[0]

times = []
accel_magnitudes = []

with csv_path.open(newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)
    for row in reader:
        t = float(row["Time_s"])
        if a <= t <= b:
            x = float(row["Vib_X"])
            y = float(row["Vib_Y"])
            z = float(row["Vib_Z"])
            times.append(t)
            accel_magnitudes.append(math.sqrt(x * x + y * y + z * z))

if not times:
    raise ValueError(f"No data found between {a} s and {b} s in {csv_path.name}")

plt.figure(figsize=(10, 5))
plt.plot(times, accel_magnitudes)
plt.xlabel("Time [s]")
#plt.ylabel("Acceleration magnitude")
#plt.title(f"Acceleration magnitude from {a} s to {b} s ({csv_path.name})")
plt.grid(True)
plt.tight_layout()
plt.show()
