"""Check pairing and 8-bit pixel differences for the archived test images."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from models import CLASSES, EPS, ROOT, labeled_files, rgb224


def saved_index(path):
    found = re.fullmatch(r"adv_(\d+)_(\d+)", path.stem)
    if not found or int(found[2]) >= 64:
        raise ValueError(f"Invalid submission sample ID: {path}")
    return 64 * int(found[1]) + int(found[2])


def audit(data, clean_dir):
    groups = {}
    for eps in EPS:
        files = labeled_files(data / f"eps_{eps}-255")
        indexed = {saved_index(path): (path, label) for path, label in files}
        if set(indexed) != set(range(len(files))):
            raise ValueError(f"Duplicate, missing or non-contiguous sample IDs at {eps}")
        groups[eps] = indexed
    clean = labeled_files(clean_dir)
    if any(len(group) != len(clean) for group in groups.values()):
        raise ValueError("Clean and archived test set sizes differ.")
    counts = {e: dict(identical_images=0, changed_images=0, max_rgb_level_change=0) for e in EPS}
    same_as_lowest = {e: 0 for e in EPS}
    for i, (source, label) in enumerate(clean):
        original = np.asarray(rgb224(source), dtype=np.int16)
        reference = groups[EPS[0]][i][0].read_bytes()
        for eps, indexed in groups.items():
            path, saved_label = indexed[i]
            if saved_label != label:
                raise ValueError(f"Class mismatch at sample {i}: expected {CLASSES[label]}")
            same_as_lowest[eps] += int(eps == EPS[0] or path.read_bytes() == reference)
            with Image.open(path) as img:
                if img.size != (224, 224) or img.mode != "RGB":
                    raise ValueError(f"Expected 224x224 RGB PNG: {path}")
                delta = int(np.abs(np.asarray(img, dtype=np.int16) - original).max())
            entry = counts[eps]
            entry["identical_images" if delta == 0 else "changed_images"] += 1
            entry["max_rgb_level_change"] = max(entry["max_rgb_level_change"], delta)
    return dict(clean_images=len(clean), saved_images=sum(map(len, groups.values())),
                png_files_byte_identical_to_lowest=same_as_lowest, by_epsilon=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--clean-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "saved_png" / "pixel_audit.json")
    args = parser.parse_args()
    result = json.dumps(audit(args.data, args.clean_dir), indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(result + "\n", encoding="utf-8")
    print(result)
