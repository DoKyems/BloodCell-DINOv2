"""Train a classifier on clean images, or fine-tune on online FGSM or precomputed pairs."""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from models import CellClassifier, NORMALIZE, labeled_files, rgb224


class TrainingImages(Dataset):
    def __init__(self, clean, perturbed=None):
        self.samples = labeled_files(clean)
        self.pairs = None
        if perturbed is not None:
            clean_keys = [p.relative_to(clean).with_suffix("").as_posix() for p, _ in self.samples]
            pairs = labeled_files(perturbed)
            by_key = {p.relative_to(perturbed).with_suffix("").as_posix(): p for p, _ in pairs}
            if (len(set(clean_keys)) != len(clean_keys) or len(by_key) != len(pairs)
                    or set(clean_keys) != set(by_key)):
                raise ValueError(f"Provide one counterpart per class and file stem: {perturbed}")
            self.pairs = [by_key[k] for k in clean_keys]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        views = [NORMALIZE(rgb224(path))]
        if self.pairs is not None:
            views.append(NORMALIZE(rgb224(self.pairs[i])))
        return views, label


def fgsm_view(model, images, labels, epsilon):
    """One step on the normalized tensor, following the course implementation."""
    with torch.enable_grad():
        inputs = images.detach().requires_grad_(True)
        loss = nn.functional.cross_entropy(model(inputs), labels)
        gradient, = torch.autograd.grad(loss, inputs)
        return (inputs + epsilon * gradient.sign()).detach()


def epoch(model, loader, device, optimizer=None, online=False):
    training = optimizer is not None
    model.train(training)
    hits = [0] * (2 if online or loader.dataset.pairs is not None else 1)
    total_loss, count = 0.0, 0
    with torch.set_grad_enabled(training):
        for views, labels in loader:
            labels = labels.to(device)
            if online:
                model.eval()
                views = [views[0], fgsm_view(model, views[0].to(device), labels, 1/255)]
                model.train(training)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = [model(images.to(device)) for images in views]
            loss = torch.stack([nn.functional.cross_entropy(out, labels) for out in logits]).mean()
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            count += len(labels)
            for i, out in enumerate(logits):
                hits[i] += int((out.argmax(1) == labels).sum())
    return total_loss / count, [100 * n / count for n in hits]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-root", required=True, type=Path, help="root containing Train and Val")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--fgsm", action="store_true", help="online FGSM fine-tuning at 1/255")
    modes.add_argument("--paired-root", type=Path, help="optional matched precomputed Train/Val views")
    parser.add_argument("--init", type=Path, help="local classifier checkpoint")
    parser.add_argument("--out", required=True, type=Path, help="new run directory")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (args.fgsm or args.paired_root is not None) and args.init is None:
        parser.error("Adversarial fine-tuning requires a clean starting checkpoint with --init.")
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epoch and batch counts must be positive.")
    torch.manual_seed(0)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    paired = args.paired_root is not None or args.fgsm
    datasets = {s: TrainingImages(args.clean_root / s, args.paired_root / s if args.paired_root else None)
                for s in ("Train", "Val")}
    args.out.mkdir(parents=True, exist_ok=False)
    model = CellClassifier(pretrained=args.init is None)
    if args.init:
        state = torch.load(args.init, weights_only=True, map_location="cpu")
        model.load_state_dict(state.get("model_state_dict", state))
    model.backbone.requires_grad_(False)
    if paired:
        model.backbone.blocks[-2:].requires_grad_(True)
        model.backbone.norm.requires_grad_(True)
    model.to(args.device)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.001)
    loaders = {s: DataLoader(ds, batch_size=args.batch_size, shuffle=s == "Train")
               for s, ds in datasets.items()}
    best_score, stale = float("-inf"), 0
    with (args.out / "history.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_clean_pct", "val_clean_pct"]
                        + (["train_paired_pct", "val_paired_pct"] if paired else []))
        for step in range(1, args.epochs + 1):
            train_loss, train_acc = epoch(model, loaders["Train"], args.device, optimizer, online=args.fgsm)
            val_loss, val_acc = epoch(model, loaders["Val"], args.device, online=args.fgsm)
            writer.writerow([step, train_loss, val_loss, train_acc[0], val_acc[0]]
                            + ([train_acc[1], val_acc[1]] if paired else []))
            log.flush()
            print(f"Epoch {step}  validation loss={val_loss:.4f}  accuracy={val_acc}", flush=True)
            score = val_acc[1] if paired else -val_loss
            if score > best_score:
                best_score, stale = score, 0
                temp = args.out / "best.tmp"
                torch.save(model.state_dict(), temp)
                temp.replace(args.out / "best.pth")
            else:
                stale += 1
                if stale >= (5 if paired else 3):
                    break


if __name__ == "__main__":
    main()
