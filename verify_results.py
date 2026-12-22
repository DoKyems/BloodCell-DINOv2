"""Reconcile aggregate tables without downloading models or images."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results"
GROUPS = ["clean", "0.5/255", "1/255", "2/255", "4/255", "8/255"]
LABELS = set("basophil eosinophil erythroblast ig lymphocyte monocyte neutrophil platelet".split())


def rows(filename):
    with (ROOT / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    overall = rows("accuracy.csv")
    classes = rows("class_accuracy.csv")
    report = rows("reported_accuracy.csv")
    audit = json.loads((ROOT / "pixel_audit.json").read_text(encoding="utf-8"))
    check(len(overall) == 12 and len(classes) == 96, "Unexpected row count")
    check([r["condition"] for r in report] == GROUPS, "Unexpected report conditions")
    for r in overall + classes:
        n, k = int(r["total"]), int(r["correct"])
        check(0 <= k <= n and n > 0 and abs(100*k/n - float(r["accuracy_pct"])) <= 0.000051, r)
    for group in GROUPS:
        pair = [r for r in overall if r["condition"] == group]
        check({r["model"] for r in pair} == {"clean", "robust"}, group)
        check(len({r["disagreements"] for r in pair}) == 1, group)
        for r in pair:
            subset = [c for c in classes if c["model"] == r["model"] and c["condition"] == group]
            check({c["label"] for c in subset} == LABELS, group)
            check(int(r["total"]) == audit["clean_images"] == 2048, group)
            for field in ("total", "correct"):
                check(sum(int(c[field]) for c in subset) == int(r[field]), (group, field))
        print(f"{group:>8}  " + "  ".join(f"{r['model']}: {r['correct']}/{r['total']}" for r in pair))
    check(audit["saved_images"] == 5 * audit["clean_images"], "PNG count")
    for eps in ("0.5", "1", "2", "4", "8"):
        entry = audit["by_epsilon"][eps]
        check(entry["identical_images"] + entry["changed_images"] == 2048, eps)
        check(audit["png_files_byte_identical_to_lowest"][eps] == (2048 if eps in ("0.5", "1", "2") else 0), eps)
    print("Checked 12 model totals, 96 class rows and 5 PNG audit summaries.")


if __name__ == "__main__":
    main()
