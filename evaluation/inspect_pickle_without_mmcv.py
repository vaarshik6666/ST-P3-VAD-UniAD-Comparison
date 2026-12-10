import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(os.environ.get("COMPARISON_RESULTS_DIR", str(REPO_ROOT / "results"))).expanduser().resolve()
RUN_OUTPUT = Path(os.environ.get("COMPARISON_OUTPUT_DIR", str(REPO_ROOT / "generated_results"))).expanduser().resolve()
import re
import zipfile

path = Path(os.environ.get("UNIAD_PICKLE", str(RESULTS / "uniad/e2e_results.pkl"))).expanduser()
limit = 128 * 1024 * 1024

print("UNIAD PICKLE INSPECTION")
print("File:", path)
print("Size: %.2f GB" % (os.path.getsize(path) / 1e9))

def inspect_bytes(data):
    strings = re.findall(rb"[A-Za-z_][A-Za-z0-9_]{2,}", data)
    words = sorted(set(s.decode("utf-8", "ignore") for s in strings))

    keywords = [
        "bbox_results", "pts_bbox", "boxes_3d",
        "scores_3d", "labels_3d", "pred_instances",
        "detection", "planning_traj", "token",
        "gt_bboxes_3d", "bboxes_3d", "img_bbox"
    ]

    print("\nRelevant field names found:")
    found = False
    for word in words:
        if any(k.lower() in word.lower() for k in keywords):
            print(" ", word)
            found = True

    if not found:
        print("No matching field names found in inspected section.")

print("\nChecking file format...")

if zipfile.is_zipfile(path):
    print("Format: ZIP-based PyTorch/Pickle archive")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        print("Archive entries:", names[:20])

        candidates = [n for n in names if n.endswith("data.pkl")]
        if candidates:
            name = candidates[0]
            print("Inspecting:", name)
            with z.open(name) as f:
                inspect_bytes(f.read(limit))
        else:
            print("No data.pkl entry found.")
else:
    print("Format: Raw pickle or another binary format")
    with open(path, "rb") as f:
        inspect_bytes(f.read(limit))

print("\nInspection finished. Original file unchanged.")
