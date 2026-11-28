"""Fill the README results tables from results/metrics_all_runs.csv.

    python deploy/update_readme_results.py
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
ORDER = ["custom_cnn", "resnet18_frozen", "resnet18_finetuned", "resnet18_finetuned_unweighted"]
PCT = [("accuracy", "Accuracy"), ("sensitivity", "Sensitivity"), ("specificity", "Specificity"),
       ("f1", "F1"), ("roc_auc", "ROC-AUC")]
COUNTS = [("missed_pneumonia", "Missed pneumonia"), ("false_alarms", "False alarms")]


def table(df):
    g = df.groupby("setup")
    mean, std = g.mean(numeric_only=True), g.std(numeric_only=True).fillna(0)
    lines = ["| Setup | Threshold | " + " | ".join(n for _, n in PCT + COUNTS) + " |",
             "|---|---:|" + "---:|" * (len(PCT) + len(COUNTS))]
    for s in [s for s in ORDER if s in mean.index]:
        cells = [f"{mean.loc[s, 'threshold']:.2f}"]
        cells += [f"{mean.loc[s, c] * 100:.1f} ± {std.loc[s, c] * 100:.1f}" for c, _ in PCT]
        cells += [f"{mean.loc[s, c]:.0f} ± {std.loc[s, c]:.0f}" for c, _ in COUNTS]
        lines.append(f"| `{s}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    df = pd.read_csv(ROOT / "results" / "metrics_all_runs.csv")
    seeds = sorted(df.seed.unique())
    text = (f"Official test set: 624 X-rays (234 NORMAL, 390 PNEUMONIA). Mean ± std over "
            f"{len(seeds)} seed{'s' if len(seeds) != 1 else ''}. Percentages except the last two "
            "columns, which count test images.\n\n"
            "**Threshold tuned on the patient-level validation set** (sensitivity ≥ 95%):\n\n"
            + table(df[df.threshold_rule == "val_tuned"])
            + "\n\n**Default threshold 0.5:**\n\n"
            + table(df[df.threshold_rule == "0.5"]))
    readme = ROOT / "README.md"
    r = readme.read_text()
    a, b = r.index(START) + len(START), r.index(END)
    readme.write_text(r[:a] + "\n" + text + "\n" + r[b:])
    print(text)


if __name__ == "__main__":
    main()
