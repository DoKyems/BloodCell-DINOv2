"""Compare submitted model predictions for an existing image."""

import argparse
from pathlib import Path

import torch

from models import CLASSES, NORMALIZE, ROOT, load_models, rgb224


@torch.inference_mode()
def compare(models, image, device):
    tensor = NORMALIZE(rgb224(image)).unsqueeze(0).to(device)
    predictions = {}
    for name, model in models.items():
        prob, index = model(tensor).softmax(dim=1)[0].max(dim=0)
        predictions[name] = (CLASSES[int(index)], float(prob))
    return predictions


def show_dialog(models, device):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    root = tk.Tk()
    root.title("PBC cell classification | Compare two models")
    frame = ttk.Frame(root, padding=16)
    frame.pack(fill="both", expand=True)
    panel = ttk.Label(frame, anchor="center")
    panel.pack(pady=(0, 8))
    status = tk.StringVar(value="Choose a cell image.")
    ttk.Label(frame, textvariable=status, justify="left").pack(pady=6)

    def choose():
        path = filedialog.askopenfilename(parent=root, filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        try:
            predictions = compare(models, path, device)
            panel.photo = ImageTk.PhotoImage(rgb224(path), master=root)
            panel.configure(image=panel.photo)
            clean, robust = predictions["clean"], predictions["robust"]
            agreement = "Same prediction" if clean[0] == robust[0] else "Different predictions"
            status.set(f"{Path(path).name}\nBaseline   {clean[0]} ({clean[1]:.1%})\n"
                       f"Adversarial training   {robust[0]} ({robust[1]:.1%})\n{agreement}")
        except (ValueError, RuntimeError, OSError) as exc:
            messagebox.showerror("Could not compare image", str(exc), parent=root)

    ttk.Button(frame, text="Select image", command=choose).pack(pady=6)
    root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", nargs="?", type=Path, help="omit to open the comparison window")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    models = load_models(args.weights, args.device)
    if args.image is None:
        show_dialog(models, args.device)
    else:
        result = compare(models, args.image, args.device)
        for name, (label, score) in result.items():
            print(f"{name:<7} {label:<16} {score:.2%}")
        print("Models agree" if result["clean"][0] == result["robust"][0] else "Models disagree")
