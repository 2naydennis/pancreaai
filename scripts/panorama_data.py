# panorama_data.py: picks the extra patients of paper/plan_more_patients.md, downloads each scan and turns it into a small volume.
# Run: python scripts/panorama_data.py pick     (needs data/panorama/clinical_information.xlsx, saves the list of patients)
#      python scripts/panorama_data.py known    (the overlap check must recognise 5 scans that are marked as MSD)
#      python scripts/panorama_data.py fetch    (downloads, checks and converts. Continues where it stopped)
# Saves: outputs/paper/panorama_patients.csv, data/panorama/volumes/ID.npz and data/panorama/overlap.csv

import io
import os
import re
import csv
import sys
import glob
import time
import zlib
import random
import struct
import zipfile
import tempfile
import threading
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import numpy as np
import requests
import SimpleITK as sitk
from scipy import ndimage

PLACE, LIST = "data/panorama", "outputs/paper/panorama_patients.csv"
PARTS = {1: 13715870, 2: 13742336, 3: 11034011, 4: 10999754}                 # The four zip files on Zenodo.
LABELS = "https://raw.githubusercontent.com/DIAGNijmegen/panorama_labels/main/"
TREE = "https://api.github.com/repos/DIAGNijmegen/panorama_labels/git/trees/main?recursive=1"
TEST, EXTRA, WORKERS = 100, 280, 3

def get(url, first=None, last=None):
    for wait in (5, 20, 60, 120, 300, None):
        try:
            head = {} if first is None else {"Range": f"bytes={first}-{last}"}
            r = requests.get(url, headers=head, timeout=120)
            r.raise_for_status()
            assert first is None or len(r.content) == last - first + 1, "a part is missing"
            return r.content
        except (requests.RequestException, AssertionError) as problem:
            if wait is None:
                raise
            print("   trying again in", wait, "seconds:", type(problem).__name__, flush=True)
            time.sleep(wait)

# A zip file on the internet that zipfile can read without downloading all of it.
class Remote(io.RawIOBase):
    def __init__(self, url):
        self.url, self.at = url, 0
        self.size = int(requests.head(url, allow_redirects=True, timeout=60).headers["Content-Length"])
    def seekable(self):
        return True
    def readable(self):
        return True
    def tell(self):
        return self.at
    def seek(self, to, start=0):
        self.at = to + (0, self.at, self.size)[start]
        return self.at
    def read(self, n=-1):
        end = self.size if n < 0 else min(self.size, self.at + n)
        out = get(self.url, self.at, end - 1) if end > self.at else b""
        self.at = end
        return out

# Where each scan sits: ID -> (zip address, entry).
def contents():
    where = {}
    for part, record in PARTS.items():
        url = f"https://zenodo.org/records/{record}/files/batch_{part}.zip?download=1"
        for entry in zipfile.ZipFile(Remote(url)).infolist():
            found = re.search(r"(\d{6}_\d{5})_0000\.nii\.gz$", entry.filename)
            if found:
                where[found[1]] = (url, entry)
    return where

def scan_bytes(url, entry):
    data = get(url, entry.header_offset, entry.header_offset + 29)
    skip = 30 + sum(struct.unpack("<HH", data[26:30]))
    data = get(url, entry.header_offset + skip, entry.header_offset + skip + entry.compress_size - 1)
    data = zlib.decompress(data, -15) if entry.compress_type == 8 else data
    assert zlib.crc32(data) == entry.CRC, "the download is damaged"
    return data

def read(data):
    with tempfile.NamedTemporaryFile(suffix=".nii.gz") as f:
        f.write(data)
        f.flush()
        return sitk.ReadImage(f.name)

def table():
    z, n = zipfile.ZipFile(PLACE + "/clinical_information.xlsx"), "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    words = ["".join(t.text or "" for t in s.iter(n + "t")) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(n + "row"):
        cells = {c.get("r").rstrip("0123456789"): c for c in row.iter(n + "c") if c.find(n + "v") is not None}
        rows.append({k: words[int(c.find(n + "v").text)] if c.get("t") == "s" else c.find(n + "v").text for k, c in cells.items()})
    names = rows[0]
    return [{names[k]: v for k, v in r.items()} for r in rows[1:]]

def pick():
    manual = set(re.findall(r"manual_labels/(\d{6}_\d{5})\.nii\.gz", get(TREE).decode()))
    rows, first = sorted(table(), key=lambda r: r["PANORAMA_study_id"]), {}
    for r in rows:
        if r["label"] == "PDAC" and r["PANORAMA_study_id"] in manual and r["level"] not in ("MSD_dataset", "NIH_dataset"):
            first.setdefault(r["PANORAMA_patient_id"], r["PANORAMA_study_id"])
    cancer = sorted(first.values())
    random.Random(42).shuffle(cancer)
    nih = [r["PANORAMA_study_id"] for r in rows if r["level"] == "NIH_dataset"]
    group = lambda i: "test_cancer" if i < TEST else "extra" if i < TEST + EXTRA else "spare"
    assert len(cancer) >= TEST + 200 and len({s[:6] for s in cancer + nih}) == len(cancer + nih)
    with open(LIST, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["study", "group"])
        w.writerows([[s, group(i)] for i, s in enumerate(cancer)] + [[s, "test_no_cancer"] for s in nih])
    print(len(cancer), "cancer patients with a manual outline,", len(nih), "NIH patients")

# What a scan looks like, whatever way it is turned: number of slices, pixel size and brightness histogram.
def print_of(scan):
    hu = sitk.GetArrayViewFromImage(scan)
    counts = np.histogram(hu[:, ::4, ::4], bins=80, range=(-200, 600))[0]
    return np.array([hu.shape[0], *scan.GetSpacing()]), counts / max(1, counts.sum())

def msd_print(path):
    return print_of(sitk.ReadImage(path))

def msd_prints():
    path, files = PLACE + "/msd_prints.npz", sorted(glob.glob("data/Task07_Pancreas/images*/pancreas_*.nii.gz"))
    if not os.path.exists(path):
        assert len(files) == 420
        with ProcessPoolExecutor(5) as pool:
            sizes, counts = zip(*pool.map(msd_print, files, chunksize=6))
        np.savez(path, names=[os.path.basename(f)[:-7] for f in files], sizes=sizes, counts=counts)
    d = np.load(path)
    return d["names"], d["sizes"], d["counts"]

# The most similar MSD scan. Difference 0 means the same histogram, 2 means nothing in common.
def nearest(scan, prints):
    names, sizes, counts = prints
    size, count = print_of(scan)
    difference = np.abs(counts - count).sum(axis=1)
    same_size = (sizes[:, 0] == size[0]) & (np.abs(sizes[:, 1:] - size[1:]).max(axis=1) < 0.01)
    i = int(np.argmin(difference))
    match = np.flatnonzero(same_size & (difference < 0.02))
    return (str(names[match[0]]) if len(match) else ""), str(names[i]), float(difference[i])

# The same steps as make_volumes.py. Test patients also keep the true mass on the original slices.
def convert(scan, label, study, test):
    scan = sitk.DICOMOrient(scan, "RAS")                                    # All MSD scans are stored this way.
    hu = sitk.GetArrayFromImage(scan)
    if label is None:
        mask = np.zeros(hu.shape, np.uint8)
    else:
        label = sitk.DICOMOrient(label, "RAS")
        assert label.GetSize() == scan.GetSize() and np.allclose(label.GetSpacing(), scan.GetSpacing(), atol=1e-3), "the label does not fit the scan"
        old = sitk.GetArrayFromImage(label)
        mask = np.where(old == 1, 2, np.isin(old, (4, 5))).astype(np.uint8)    # 1 is PDAC, 4 pancreas, 5 pancreatic duct.
    step = max(1, round(hu.shape[2] / 256))
    hu, mask = hu[:, ::step, ::step], mask[:, ::step, ::step]
    sx, sy, sz = scan.GetSpacing()
    more = {"truth": mask == 2, "spacing": np.array([sz, sy * step, sx * step])} if test else {}
    image = ndimage.zoom(hu.astype(np.float32), (sz / 2.5, 1, 1), order=1)
    image = ((image.clip(-100, 240) + 100) / 340 * 255).round().astype(np.uint8)
    path = f"{PLACE}/volumes/{study}.npz"
    np.savez_compressed(path + ".tmp.npz", image=image, mask=ndimage.zoom(mask, (sz / 2.5, 1, 1), order=0), **more)
    os.replace(path + ".tmp.npz", path)
    return image.shape

def known():
    marked = sorted(r["PANORAMA_study_id"] for r in table() if r["level"] == "MSD_dataset")
    where, prints = contents(), msd_prints()
    for study in random.Random(42).sample(marked, 5):
        start = time.time()
        data = scan_bytes(*where[study])
        print(study, "matches", nearest(read(data), prints), round(len(data) / 1e6), "MB in", round(time.time() - start), "seconds", flush=True)

def fetch():
    os.makedirs(PLACE + "/volumes", exist_ok=True)
    todo = [(r["study"], r["group"]) for r in csv.DictReader(open(LIST)) if r["group"] != "spare"]
    where, prints, lock = contents(), msd_prints(), threading.Lock()
    log, start = PLACE + "/overlap.csv", time.time()
    seen = {r["study"]: r["same_as"] for r in csv.DictReader(open(log))} if os.path.exists(log) else {}
    if not seen:
        open(log, "w").write("study,group,same_as,closest,difference\n")
    todo = [t for t in todo if t[0] not in seen]
    def one(item):
        study, group = item
        scan = read(scan_bytes(*where[study]))
        same, closest, difference = nearest(scan, prints)
        label = None if group == "test_no_cancer" else read(get(f"{LABELS}manual_labels/{study}.nii.gz"))
        shape = None if same else convert(scan, label, study, group != "extra")
        with lock:                                                            # Written last, so a line means a finished patient.
            open(log, "a").write(f"{study},{group},{same},{closest},{difference:.4f}\n")
            one.done += 1
            print(one.done, "of", len(todo), study, group, shape or "SAME AS " + same, round((time.time() - start) / 60, 1), "minutes", flush=True)
    one.done = 0
    failed = []
    def safe(item):
        try:
            one(item)
        except Exception as problem:
            failed.append(item[0])
            print("FAILED", item[0], repr(problem)[:200], flush=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(safe, todo))
    print("finished. Failed:", failed or "none", flush=True)

if __name__ == "__main__":
    {"pick": pick, "known": known, "fetch": fetch}[sys.argv[1]]()
