"""Run the authors' validation scripts on NYUv2 and compare the means with Tables I and II of the paper.

The commands come from the repository's own shell scripts; only paths, the dataset class and the
evaluation function are replaced (see replication_hooks.py). Finished images are skipped, so a
stopped run can be started again with the same output folder.

Environment variables:
  DATA     data folder made by fetch_data.sh        (/data)
  OUT      output folder                            (/out)
  SETS     comma-separated settings, see SETTINGS   (marigold,incomplete,uniform0.1)
  IMAGES   number of test images, evenly spaced     (327 of 654, every second one; 4.4 hours on an RTX 3090)
                                                    654: the complete test split, about 9 hours
  IDS      explicit image numbers instead of IMAGES
  SEED     base of the seed per image               (0)
  WORKERS  processes on the GPU, 7 GB each          (2)
  GPU_MEMORY_GB  limit for each process             (6.8)

A verdict is given only for the three default settings and at least 327 images. It asks for two things:
  1. each mean of the paper's tables is met within 5 % (delta1: 0.005) plus the half-width of the 95 %
     confidence interval of our subset, and that sum is at most 20 % of the paper's value (delta1: 0.015);
  2. with the central area erased, steering lowers REL, RMSE and MAE in the large and medium areas (for REL
     and MAE the 95 % interval of the paired differences is below zero), and no metric gets
     significantly worse in the small area.
The factors 0.2 to 0.4 are extra: SETS=uniform0.2,uniform0.3,uniform0.4 IMAGES=82 in the same output folder.
"""
import csv
import math
import os
import shlex
import subprocess
import sys
import time
from os.path import exists, join

from replication_hooks import rows_path

REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
DATA = os.environ.get("DATA", "/data")
OUT = os.environ.get("OUT", "/out")

# setting: script, --steering-factor of the command to take (None: no steering)
SETTINGS = {
    "marigold": ("validate_marigold", None),
    "incomplete": ("validate_steeredmarigold_incomplete", "0.1"),
    "uniform0.1": ("validate_steeredmarigold_uniform", "0.1"),
    "uniform0.2": ("validate_steeredmarigold_uniform", "0.2"),
    "uniform0.3": ("validate_steeredmarigold_uniform", "0.3"),
    "uniform0.4": ("validate_steeredmarigold_uniform", "0.4"),
}
DECIDING = ("marigold", "incomplete", "uniform0.1")
TEST_SIZE = 654
METRICS = ["abs_rel", "d1", "rms", "mae"]
NAMES = ["REL", "d1", "RMSE", "MAE"]
# (setting, table, area): REL, delta1, RMSE (m), MAE (m)
PAPER = {
    ("marigold", "I", "608x448"): (0.0615, 0.9548, 0.2478, 0.1555),
    ("uniform0.1", "I", "608x448"): (0.0196, 0.9965, 0.0969, 0.0524),
    ("uniform0.2", "I", "608x448"): (0.0144, 0.9979, 0.0777, 0.0392),
    ("uniform0.3", "I", "608x448"): (0.0124, 0.9982, 0.0714, 0.0342),
    ("uniform0.4", "I", "608x448"): (0.0114, 0.9983, 0.0687, 0.0317),
    ("marigold", "II", "608x448"): (0.0618, 0.9559, 0.2555, 0.1599),
    ("marigold", "II", "408x248"): (0.0610, 0.9570, 0.2794, 0.1799),
    ("marigold", "II", "358x198"): (0.0630, 0.9536, 0.2906, 0.1912),
    ("incomplete", "II", "608x448"): (0.0352, 0.9834, 0.1854, 0.0960),
    ("incomplete", "II", "408x248"): (0.0510, 0.9718, 0.2586, 0.1523),
    ("incomplete", "II", "358x198"): (0.0573, 0.9646, 0.2850, 0.1743),
}


def option(command, name):
    return command[command.index(name) + 1] if name in command else None


def authors_command(setting):
    """First command of the script with the wanted steering factor, as a list of arguments."""
    script, factor = SETTINGS[setting]
    with open(join(REPO, script)) as file:
        text = file.read().replace("\\\n", " ")
    for part in text.split("python3 -m ")[1:]:
        command = shlex.split(part)
        if option(command, "--steering-factor") == factor and \
                (factor is not None or "missing_area" in option(command, "--val-preprocessing")):
            return command
    raise ValueError(f"no command for {setting} in {script}")


def command_for(setting, output_dir):
    weights = join(DATA, "models", "marigold-depth-v1-0")
    command = authors_command(setting)
    for name, value in {
        "--pretrained-model-name-or-path": weights,
        "--checkpoint": weights,
        "--val-data-dir": join(DATA, "datasets", "nyu-v2"),
        "--output-dir": output_dir,
        "--val-dataset-name": "replication_hooks.SeededNyuv2",
        "--evaluation-function": "replication_hooks.all_areas",
    }.items():
        command[command.index(name) + 1] = value
    return [sys.executable, "-m"] + [c for c in command if c not in ("--store-raw", "--save-visualizations")]


def read_rows(setting):
    rows = {}
    folder = join(OUT, setting)
    if exists(folder):
        for worker in sorted(os.listdir(folder)):
            path = rows_path(join(folder, worker))
            if exists(path):
                with open(path, newline="") as file:
                    for row in csv.DictReader(file):
                        rows[(int(row["id"]), row["table"], row["area"])] = [float(row[m]) for m in METRICS]
    return rows


def run_setting(setting, ids, workers):
    # an image is complete when its last row (Table II small area, or Table I) is there
    last = {"marigold": ("I", "608x448"), "incomplete": ("II", "358x198")}.get(setting, ("I", "608x448"))
    done = {key[0] for key in read_rows(setting) if key[1:] == last}
    todo = [i for i in ids if i not in done]
    print(f"[demo] {setting}: {len(todo)} image(s) to run, {len(ids) - len(todo)} already done", flush=True)
    started = time.time()
    processes = []
    for worker in range(min(workers, len(todo))):
        output_dir = join(OUT, setting, f"worker{worker}")
        os.makedirs(output_dir, exist_ok=True)
        env = dict(os.environ, IMAGE_IDS=",".join(map(str, todo[worker::workers])))
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("GPU_MEMORY_GB", "6.8")
        with open(join(output_dir, "log.txt"), "a") as log:
            processes.append(subprocess.Popen(command_for(setting, output_dir), cwd=REPO, env=env,
                                              stdout=log, stderr=subprocess.STDOUT))
    codes = [p.wait() for p in processes]
    if any(codes):
        sys.exit(f"[demo] {setting}: exit codes {codes}, see log.txt in {join(OUT, setting)}")
    if todo:
        seconds = time.time() - started
        print(f"[demo] {setting}: {seconds:.0f} s, {seconds / len(todo):.1f} s per image", flush=True)


def mean_and_ci(values, population=None):
    """Mean and half-width of its 95 % confidence interval (normal approximation).

    With a population size: the interval for the mean of that finite set, of which the values are a part.
    """
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, float("nan")
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    part = len(values) / population if population else 0.0
    return mean, 1.96 * math.sqrt(variance / len(values) * (1.0 - part))


def check_paper(results):
    """Criterion 1. Prints every comparison with its limit and returns those outside."""
    failures = []
    for key, rows in results.items():
        paper = PAPER[key]
        for m, name in enumerate(NAMES):
            mean, ci = mean_and_ci([row[m] for row in rows], TEST_SIZE)
            margin, largest = (0.005, 0.015) if name == "d1" else (0.05 * paper[m], 0.2 * paper[m])
            text = f"{' '.join(key)} {name} {mean:.4f} (paper {paper[m]:.4f}, limit +-{margin + ci:.4f})"
            outside = abs(mean - paper[m]) > margin + ci or margin + ci > largest
            if margin + ci > largest:
                text += f", limit wider than the {largest:.4f} allowed"
            print(f"[demo] {'outside' if outside else 'ok'}: {text}", flush=True)
            if outside:
                failures.append(text)
    return failures


def check_steering(results):
    failures = []
    for area in ("608x448", "408x248", "358x198"):
        pairs = list(zip(results[("incomplete", "II", area)], results[("marigold", "II", area)]))
        text = []
        for name in ("REL", "RMSE", "MAE"):
            m = NAMES.index(name)
            mean, ci = mean_and_ci([steered[m] - plain[m] for steered, plain in pairs])
            text.append(f"{name} {mean:+.4f}+-{ci:.4f}")
            if area == "358x198":
                good = mean - ci <= 0
            else:
                good = mean < 0 and (name == "RMSE" or mean + ci < 0)
            wanted = "not significantly above 0" if area == "358x198" else \
                "below 0" if name == "RMSE" else "significantly below 0"
            line = f"steering, {area}: {name} {mean:+.4f}+-{ci:.4f} (wanted: {wanted})"
            print(f"[demo] {'ok' if good else 'outside'}: {line}", flush=True)
            if not good:
                failures.append(line)
        print(f"[demo] steered minus plain Marigold, area erased, {area}: " + "  ".join(text), flush=True)
    return failures


def compare_factors(setting, ids, rows):
    """Paired differences to the factor 0.1 on the same images, when those are in the output folder."""
    base = read_rows("uniform0.1")
    if setting in ("uniform0.2", "uniform0.3", "uniform0.4") and all((i, "I", "608x448") in base for i in ids):
        text = []
        for m, name in enumerate(NAMES):
            old = [base[(i, "I", "608x448")][m] for i in ids]
            mean, ci = mean_and_ci([rows[(i, "I", "608x448")][m] - o for i, o in zip(ids, old)])
            paper = PAPER[(setting, "I", "608x448")][m] - PAPER[("uniform0.1", "I", "608x448")][m]
            text.append(f"{name} {mean:+.4f}+-{ci:.4f} ({paper:+.4f})")
        print(f"[demo] {setting} minus uniform0.1, same images: " + "  ".join(text), flush=True)


def choose_images():
    with open(join(REPO, "steeredmarigold", "nyuv2-test.txt")) as file:
        test = [int(line) for line in file if line.strip()]
    if os.environ.get("IDS"):
        return [int(i) for i in os.environ["IDS"].split(",")]
    count = int(os.environ.get("IMAGES", "327"))
    # up to one half: evenly spaced within every second image, so that smaller lists are part of the default one
    pool = test[::2] if count <= len(test[::2]) else test
    return [pool[(2 * k + 1) * len(pool) // (2 * count)] for k in range(count)]


def main():
    ids = choose_images()
    sets = os.environ.get("SETS", ",".join(DECIDING)).split(",")

    results = {}
    for setting in sets:
        run_setting(setting, ids, int(os.environ.get("WORKERS", "2")))
        rows = read_rows(setting)
        for key, paper in PAPER.items():
            if key[0] == setting:
                results[key] = [rows[(i,) + key[1:]] for i in ids]
                text = []
                for m, name in enumerate(NAMES):
                    mean, ci = mean_and_ci([row[m] for row in results[key]], TEST_SIZE)
                    text.append(f"{name} {mean:.4f}+-{ci:.4f} ({paper[m]:.4f})")
                print(f"[demo] {setting:10s} Table {key[1]:2s} {key[2]}  " + "  ".join(text), flush=True)
        compare_factors(setting, ids, rows)
    print(f"[demo] {len(ids)} images; mean +- half-width of the 95 % interval (paper, {TEST_SIZE} images)")

    if set(sets) != set(DECIDING) or os.environ.get("IDS") or len(ids) < 327:
        print(f"[demo] no verdict: it needs {', '.join(DECIDING)} and at least 327 images")
        return 0
    failures = check_paper(results) + check_steering(results)
    print(f"[demo] {len(failures)} of the criteria not met")
    print(f"[demo] RESULT: {'FAIL' if failures else 'PASS'}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
