"""Rebuild the exported table and six-task curves without Minecraft or /scratch."""

import argparse
import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_LABELS = {
    "bucket": "Bucket", "iron_nugget": "Iron Nugget",
    "shield_tree_routes8": "Shield", "tripwire_hook_tree8": "Tripwire Hook",
    "jukebox_tree_routes8": "Jukebox", "crossbow_combat16": "Crossbow",
}


def plain_label(label):
    return re.sub(r"\$.*?\$|~\\citep\{[^}]+\}", "", label).strip()


def table(output):
    data = json.loads((ROOT / "table_inputs.json").read_text())
    with (output / "main_table.csv").open("w", newline="") as stream:
        fields = ["method"] + [field for col in data["columns"]
                               for field in (col + "_percent", col + "_task_population_sd")]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in data["rows"]:
            record = {"method": plain_label(row["label_latex"])}
            for name, cell in zip(data["columns"], row["cells"]):
                record[name + "_percent"] = "" if cell is None else f'{cell["mean"]:.1f}'
                sd = None if cell is None else cell["population_sd_across_tasks"]
                record[name + "_task_population_sd"] = "" if sd is None else f"{sd:.1f}"
            writer.writerow(record)
    original = (ROOT / "paper/table/minecraft_main_table_u00_u25.tex").read_text()
    rendered = []
    for row in data["rows"]:
        cells = []
        for cell in row["cells"]:
            if cell is None:
                cells.append("--")
            elif cell["population_sd_across_tasks"] is None:
                cells.append(f'{cell["mean"]:.1f}')
            else:
                cells.append(f'${cell["mean"]:.1f}^{{\\pm {cell["population_sd_across_tasks"]:.1f}}}$')
        rendered.append(row["label_latex"] + "\n    & " + "\n    & ".join(cells) + r" \\")
    start, end = original.index("GPT-5.6"), original.index(r"\bottomrule")
    # Retain the original protocol caveats and icon references; rebuild only measured rows.
    text = original[:start] + "\n\n".join(rendered) + "\n" + original[end:]
    text = text.replace("Bold and underlined values denote the best and second-best mean\nresults, respectively. ", "")
    text = text.replace("{minecraft/", "{../paper/minecraft/")
    (output / "main_table.tex").write_text(text)


def curves(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for task, label in TASK_LABELS.items():
        with (ROOT / "curves" / f"{task}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for ax, series, scale in zip(axes, ("train_reward", "dev_success"), (1, 100)):
            points = [r for r in rows if r["series"] == series]
            ax.plot([int(r["update"]) for r in points],
                    [float(r["value"]) * scale for r in points],
                    marker="o" if series == "dev_success" else None,
                    linewidth=1.5, markersize=3, label=label)
    axes[0].set(title="Training phase reward", ylabel="Mean phase reward")
    axes[1].set(title="Development success (32 cases per point)", ylabel="Success rate (%)", ylim=(0, 105))
    for ax in axes:
        ax.set_xlabel("Cumulative PPO update")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8, ncol=2)
    fig.suptitle("October Minecraft: single-run development curves; not seed uncertainty", fontsize=11)
    fig.savefig(output / "minecraft_representative_rl.png", dpi=180)
    fig.savefig(output / "minecraft_representative_rl.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "exports")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table(args.output)
    curves(args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
