"""Evaluate both checkpoints on the same supplied files and record their predictions."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.utils.data import Dataset, DataLoader

from models import CLASSES, EPS, MODELS, NORMALIZE, ROOT, labeled_files, load_models, rgb224


class Images(Dataset):
    def __init__(self, folder):
        self.folder = Path(folder)
        self.samples = labeled_files(folder)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return NORMALIZE(rgb224(path)), label, path.relative_to(self.folder).as_posix()


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate_group(condition, folder, models, device, batch_size, writer):
    ds = Images(folder)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    totals = torch.zeros(len(CLASSES), dtype=torch.long)
    correct = {name: torch.zeros_like(totals) for name in MODELS}
    disagreements = 0
    for images, labels, paths in loader:
        images = images.to(device)
        predicted = {name: model(images).argmax(1).cpu() for name, model in models.items()}
        totals += torch.bincount(labels, minlength=len(CLASSES))
        for name, values in predicted.items():
            correct[name] += torch.bincount(labels[labels == values], minlength=len(CLASSES))
        disagreements += int((predicted["clean"] != predicted["robust"]).sum())
        for path, label, clean, robust in zip(paths, labels.tolist(), predicted["clean"].tolist(),
                                              predicted["robust"].tolist(), strict=True):
            writer.writerow([condition, path, CLASSES[label], CLASSES[clean], CLASSES[robust]])
    details, summary = [], []
    for name in MODELS:
        for i, label in enumerate(CLASSES):
            count, hits = int(totals[i]), int(correct[name][i])
            details.append(dict(condition=condition, model=name, label=label, total=count,
                                correct=hits, accuracy_pct=round(100 * hits / count, 4)))
        hits = int(correct[name].sum())
        summary.append(dict(condition=condition, model=name, total=len(ds), correct=hits,
                            accuracy_pct=round(100 * hits / len(ds), 4), disagreements=disagreements))
    print(f"{condition:>10}  n={len(ds)}  clean={summary[0]['accuracy_pct']:.2f}%  "
          f"robust={summary[1]['accuracy_pct']:.2f}%  disagree={disagreements}", flush=True)
    return summary, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--clean-dir", type=Path, help="optional unperturbed PBC Test folder")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "saved_png")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    models = load_models(args.weights, args.device)
    groups = [(f"{e}/255", args.data / f"eps_{e}-255") for e in EPS]
    if args.clean_dir:
        groups.insert(0, ("clean", args.clean_dir))
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as temp:
        stage = Path(temp)
        summary, details = [], []
        with (stage / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["condition", "file", "truth", "clean_prediction", "robust_prediction"])
            for condition, folder in groups:
                scores, classes = evaluate_group(condition, folder, models, args.device, args.batch_size, writer)
                summary.extend(scores)
                details.extend(classes)
        write_table(stage / "class_accuracy.csv", list(details[0]), details)
        write_table(stage / "accuracy.csv", list(summary[0]), summary)
        for filename in ("predictions.csv", "class_accuracy.csv", "accuracy.csv"):
            (stage / filename).replace(args.out / filename)


if __name__ == "__main__":
    main()
