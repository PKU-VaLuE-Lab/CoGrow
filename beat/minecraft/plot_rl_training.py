"""Plot completed BEAT PPO rounds without mixing training and evaluation."""

import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


TASK_LABELS = {
    "bucket": "Bucket", "iron_nugget": "Iron Nugget",
    "shield_tree_routes8": "Shield", "tripwire_hook_tree8": "Tripwire Hook",
    "jukebox_tree_routes8": "Jukebox", "crossbow_combat16": "Crossbow",
}
FOCUS_VARIANTS = {"bucket": ("vein",), "iron_nugget": ("ore", "block")}


def percent_text(value):
    return str(Decimal(str(value)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def focused_cases(directory, focus):
    rows = [json.loads(path.read_text()) for path in sorted(directory.glob("*/result.json"))]
    if focus:
        rows = [row for row in rows if row["case"]["start_variant"] in focus]
    success = sum(row["success"] for row in rows)
    mining = sum(any("mine" in event.get("phase", "") and event.get("result") == "success"
                     for event in row["events"]) for row in rows)
    return len(rows), success, mining


def evaluation_directories(run, history, evaluation_control=None):
    controls = list(dict.fromkeys(record["evaluation_control"] for record in history
                                 if "evaluation_control" in record))
    if evaluation_control is not None and str(evaluation_control) not in controls:
        controls.append(str(evaluation_control))
    splits = {None: "eval_previous_executor" if controls else "eval"}
    splits.update({control: "eval" if index == len(controls) - 1 else f"eval_previous_executor_{index + 1}"
                   for index, control in enumerate(controls)})
    entries = [(splits[None], 0, run / "eval_u000")]
    for record in history:
        if "evaluation" in record:
            split = splits[record.get("evaluation_control")]
            entries.append((split, record["update"], run / f"eval_u{record['update']:03d}"))
    for control in controls:
        # Each repair's paired controls remain in their own executor group.
        for summary in sorted(Path(control).glob("eval_u*/summary.json")):
            entries.append((splits[control], int(summary.parent.name.removeprefix("eval_u")), summary.parent))
    return sorted(entries, key=lambda entry: (entry[0], entry[1]))


def plot_run(run, output, evaluation_control=None):
    run, output = Path(run), Path(output)
    settings = json.loads((run / "setting.json").read_text())
    task = settings["task"]
    title = TASK_LABELS[task]
    focus = FOCUS_VARIANTS.get(task)
    history = json.loads((run / "history.json").read_text())
    latest = history[-1]["update"]
    rows = []
    for record in history:
        update = record["update"]
        n, success, mining = focused_cases(run / f"train_u{update:03d}", focus)
        rows.append(dict(split="train", update=update, focus_n=n,
                         focus_success=success, mining_success=mining if task == "bucket" else "",
                         overall_n=record["rollout"]["episodes"],
                         overall_success=record["rollout"]["successes"],
                         phase_reward=record["collection"]["ppo_episode_score_mean"],
                         reward_sequences=record["collection"]["ppo_sequence_count"],
                         reward_mode=record.get("reward_mode", "positive_inventory_delta"),
                         gae_lambda=record["ppo"].get("ppo_gae_lambda", ""),
                         optimizer_steps=record["ppo"].get("optimizer_steps", ""),
                         variant_counts=json.dumps({name: group["episodes"] for name, group in
                                                    record["rollout"]["by_variant"].items()}, sort_keys=True)))
    for split, update, directory in evaluation_directories(run, history, evaluation_control):
        summary = json.loads((directory / "summary.json").read_text())
        n, success, mining = focused_cases(directory, focus)
        rows.append(dict(split=split, update=update, focus_n=n,
                         focus_success=success, mining_success=mining if task == "bucket" else "",
                         overall_n=summary["episodes"], overall_success=summary["successes"],
                         phase_reward="", reward_sequences="", reward_mode="",
                         gae_lambda="", optimizer_steps="",
                         variant_counts=json.dumps({name: group["episodes"] for name, group in
                                                    summary["by_variant"].items()}, sort_keys=True)))

    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"{task}_training_u{latest:03d}"
    with stem.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11,
                         "axes.unicode_minus": False, "svg.fonttype": "path",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.7))
    fig.subplots_adjust(left=.055, right=.975, bottom=.235, top=.73, wspace=.30)
    fig.suptitle(f"{title} · BEAT + PPO 训练曲线", fontsize=22, fontweight="bold", y=.975)
    fig.text(.5, .865, f"截至已保存模型 u{latest:03d}  |  {settings['workers']} 环境 · 每轮 {settings['episodes']} 局 · backbone 与 phase heads 联合微调",
             ha="center", color="#526174", fontsize=12)
    blue, orange, green = "#2463B3", "#D48224", "#278575"
    train = [row for row in rows if row["split"] == "train"]
    evaluation = [row for row in rows if row["split"] == "eval"]
    previous_evaluation = [row for row in rows if row["split"].startswith("eval_previous_executor")]
    executor_boundaries = {}
    for record in history:
        if "evaluation_control" in record:
            executor_boundaries.setdefault(record["evaluation_control"], record["update"])
    reward_fixed_updates = [record["update"] for record in history
                            if record.get("reward_mode") == "best_progress_delta"]
    shield_focus_updates = [record["update"] for record in history
                            if task == "shield_tree_routes8" and
                            record["rollout"]["by_variant"]["iron_ingot__tree_near"]["episodes"] >
                            record["rollout"]["by_variant"]["iron_world__tree_near"]["episodes"]]
    shield_joint_updates = [record["update"] for record in history
                            if task == "shield_tree_routes8" and
                            record["rollout"]["by_variant"]["iron_world__tree_near"]["episodes"] >
                            record["rollout"]["by_variant"]["iron_ingot__tree_near"]["episodes"]]
    purple = "#8854A8"
    updates = [row["update"] for row in train]
    ticks = [u for u in updates if latest <= 10 or u == 1 or u % 2 == 0]
    if latest not in ticks:
        ticks.append(latest)

    def mark_focus_change(ax):
        for update in executor_boundaries.values():
            ax.axvline(update - .5, color="#7B8795", linestyle=":", linewidth=1.5)
        if reward_fixed_updates:
            ax.axvline(reward_fixed_updates[0] - .5, color=orange, linestyle="--", linewidth=1.5)
        if shield_joint_updates:
            ax.axvline(shield_joint_updates[0] - .5, color=purple, linestyle=":", linewidth=1.5)
        if focus and train[0]["focus_n"] < train[0]["overall_n"]:
            first_full = next((row["update"] for row in train if row["focus_n"] == row["overall_n"]), latest + 1)
            ax.axvspan(.6, first_full - .5, color="#F0F2F5", zorder=0)
            ax.axvline(first_full - .5, color="#A7B0BB", linestyle=":", linewidth=1)

    for ax in axes:
        ax.grid(axis="y", color="#E4E9EF", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=7)
        ax.spines["left"].set_color("#CDD5DF")
        ax.spines["bottom"].set_color("#CDD5DF")

    ax = axes[0]
    ax.set_title("训练：仅比较采矿起点" if focus else "训练：最终任务成功率",
                 loc="left", pad=18, fontweight="bold")
    mark_focus_change(ax)
    task_rates = [100 * row["focus_success"] / row["focus_n"] for row in train]
    if task == "bucket":
        mining_rates = [100 * row["mining_success"] / row["focus_n"] for row in train]
        ax.plot(updates, mining_rates, "o-", color=orange, label="采够 3 个铁矿", lw=2, ms=5)
        ax.annotate(f"{percent_text(mining_rates[-1])}%", (latest, mining_rates[-1]),
                    xytext=(-4, 10), textcoords="offset points", ha="right", color=orange)
    if shield_focus_updates or shield_joint_updates:
        original = [u for u in updates if u not in shield_focus_updates and u not in shield_joint_updates]
        for selected_updates, color, label in ((original, "#929AA5", "原分布"),
                                              (shield_focus_updates, blue, "采木加权分布"),
                                              (shield_joint_updates, purple, "采铁＋远树重点分布")):
            selected = [(update, rate) for update, rate in zip(updates, task_rates)
                        if update in selected_updates]
            if selected:
                ax.plot([u for u, _ in selected], [rate for _, rate in selected],
                        "o-", color=color, label=label, lw=2.3, ms=5)
    else:
        ax.plot(updates, task_rates, "o-", color=blue, label=f"最终做出 {title}", lw=2.3, ms=5)
    task_label_offset = 10 if task != "bucket" or mining_rates[-1] - task_rates[-1] > 10 else -20
    ax.annotate(f"{percent_text(task_rates[-1])}%", (latest, task_rates[-1]),
                xytext=(-4, task_label_offset), textcoords="offset points", ha="right",
                color=purple if latest in shield_joint_updates else blue)
    ax.set(xlim=(.6, latest + .5), ylim=(0, 112), xticks=ticks,
           xlabel="采样轮次（第 t 轮使用 u[t−1] 模型）")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(loc="lower left", frameon=False, fontsize=10)

    ax = axes[1]
    ax.set_title("固定评测：相同种子与原始分布", loc="left", pad=18, fontweight="bold")
    if reward_fixed_updates:
        ax.axvline(reward_fixed_updates[0] - .5, color=orange, linestyle="--", linewidth=1.5)
    if shield_joint_updates:
        ax.axvline(shield_joint_updates[0] - .5, color=purple, linestyle=":", linewidth=1.5)
    previous_splits = list(dict.fromkeys(row["split"] for row in previous_evaluation))
    for index, split in enumerate(previous_splits):
        selected = [row for row in previous_evaluation if row["split"] == split]
        label = "修复前（独立对照）" if len(previous_splits) == 1 else f"旧执行器 {index + 1}（独立对照）"
        ax.plot([row["update"] for row in selected],
                [100 * row["overall_success"] / row["overall_n"] for row in selected],
                "s:" if index == 0 else "^:", color="#929AA5", lw=1.5, ms=5, label=label)
    eval_updates = [row["update"] for row in evaluation]
    eval_series = [("overall_success", "overall_n", blue,
                    f"{'修复后' if previous_evaluation else '整体'}：{evaluation[0]['overall_n']} 局", 14)]
    if focus:
        eval_series.append(("focus_success", "focus_n", orange,
                            f"其中采矿起点：{evaluation[0]['focus_n']} 局", -24))
    for key, n_key, color, label, offset in eval_series:
        values = [100 * row[key] / row[n_key] for row in evaluation]
        ax.plot(eval_updates, values, "o--", color=color, lw=2, ms=7, label=label)
        for index, (row, value) in enumerate(zip(evaluation, values)):
            alignment = "left" if index == 0 else "right" if index == len(evaluation) - 1 else "center"
            label_offset = (14 if index % 2 == 0 else -24) if key == "overall_success" else (12 if value < 20 or index % 2 else offset)
            if previous_evaluation and index == 0:
                previous_start = [100 * old["overall_success"] / old["overall_n"]
                                  for old in previous_evaluation if old["update"] == row["update"]]
                label_offset = 14 if value > max(previous_start) else -24
            ax.annotate(f"{percent_text(value)}% ({row[key]}/{row[n_key]})", (row["update"], value),
                        xytext=(0, label_offset), textcoords="offset points", ha=alignment,
                        fontsize=10, color=color)
    if eval_updates[-1] < latest:
        ax.axvspan(eval_updates[-1] + .5, latest + .6, color="#F0F2F5", zorder=0)
        ax.text((eval_updates[-1] + .5 + latest + .6) / 2, 83 if previous_evaluation else 60,
                "尚未\n评测",
                ha="center", color="#7B8795", fontsize=10)
    ax.set(xlim=(-1.3, latest + 1.3), ylim=(0, 112),
           xticks=sorted(set([0, *eval_updates, *[row['update'] for row in previous_evaluation], latest])),
           xlabel="已训练模型的更新轮次")
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.legend(loc="best", frameon=False, fontsize=10)

    ax = axes[2]
    ax.set_title("训练：RL 阶段平均回报", loc="left", pad=18, fontweight="bold")
    mark_focus_change(ax)
    rewards = [row["phase_reward"] for row in train]
    if reward_fixed_updates:
        for color, label, selected in (
                ("#929AA5", "旧奖励", [r for r in train if r["reward_mode"] != "best_progress_delta"]),
                (green, "历史最高进度奖励", [r for r in train if r["reward_mode"] == "best_progress_delta"
                                             and r["update"] not in shield_joint_updates]),
                (purple, "历史最高进度奖励·新采样", [r for r in train if r["update"] in shield_joint_updates])):
            if selected:
                ax.plot([row["update"] for row in selected], [row["phase_reward"] for row in selected],
                        "o-", color=color, lw=2.3, ms=5, label=label)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    else:
        ax.plot(updates, rewards, "o-", color=green, lw=2.3, ms=5)
    ax.annotate(f"{rewards[-1]:.3f}", (latest, rewards[-1]),
                xytext=(-4, -20), textcoords="offset points", ha="right",
                color=purple if latest in shield_joint_updates else green)
    ax.text(.05, .08, "阶段回报 ≠ 最终任务成功率", transform=ax.transAxes,
            fontsize=10, color="#526174")
    ax.set(xlim=(.6, latest + .5), ylim=(0, max(1.12, max(rewards) * 1.12)), xticks=ticks,
           xlabel="采样轮次", ylabel="未折扣的阶段奖励之和（均值）")

    if task == "bucket":
        training_note = "u001–u002：每轮仅 8 局采矿；u003 起集中采矿，每轮 32 局。训练成功率均只统计采矿起点。"
    elif focus:
        training_note = f"训练仅使用 {' / '.join(focus)} 采矿起点；评测保留原始全部起点。阶段回报按实际 RL 轨迹平均。"
    elif shield_joint_updates:
        training_note = (f"训练 u006–u010：采木24局；u{shield_joint_updates[0]:03d}起：采铁16局＋持铁采木16局（远树12局）。"
                         "评测始终8起点×4局，跨采样分布不可直接比较。")
    elif shield_focus_updates:
        training_note = (f"u{shield_focus_updates[0]:03d} 起：训练采木起点 24/32，其余 8/32；评测仍为八种起点各 4 局。"
                         "训练曲线跨采样分布不可直接比较。")
    else:
        training_note = "训练与评测均保留原始起点分布。阶段回报按实际 RL 阶段轨迹平均，不是整局奖励之和。"
    fig.text(.055, .105, training_note,
             color="#526174", fontsize=11)
    eval_names = " / ".join(f"u{update:03d}" for update in eval_updates)
    eval_scope = "修复后固定评测" if previous_evaluation else "固定评测"
    fig.text(.055, .055,
             f"训练每轮使用新种子；已完成{eval_scope}：{eval_names}。展示原始观测，无平滑、不补画未评测点。",
             color="#526174", fontsize=11)
    if reward_fixed_updates:
        prefix = "灰竖线：执行器修复；" if executor_boundaries else ""
        joint_note = " 紫线：采样/PPO配方调整。" if shield_joint_updates else ""
        fig.text(.055, .015,
                 f"{prefix}橙虚线：奖励记账修复（u{reward_fixed_updates[0]:03d}起）；修复前后阶段回报不可直接比较。{joint_note}",
                 color="#526174", fontsize=10)
    elif executor_boundaries:
        fig.text(.055, .015, "竖线为执行器修复；评测蓝线只比较修复后的结果，灰线为旧记录。",
                 color="#526174", fontsize=10)
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(stem.with_suffix(suffix), dpi=180, facecolor="white")
    plt.close(fig)
    return {"latest_update": latest, "figure": str(stem.with_suffix('.png')),
            "pdf": str(stem.with_suffix('.pdf')), "data": str(stem.with_suffix('.csv'))}


def plot_split_run(run, output):
    """Plot independent experts without joining them to the old mixed sampler."""
    run, output = Path(run), Path(output)
    settings = json.loads((run / "setting.json").read_text())
    source = Path(settings["source_run"])
    control = Path(settings["evaluation_control"])
    rows = []
    for expert in ("wood", "iron"):
        for report in sorted((run / expert).glob("update_u*.json")):
            record = json.loads(report.read_text())
            rollout = record["rollout"]
            phase = rollout["by_phase"][settings["expert_phases"][expert]]
            rows.append(dict(split="train", expert=expert, update=record["update"],
                             episodes=rollout["episodes"],
                             successes=rollout["phase_completions"][expert],
                             task_successes=rollout["successes"],
                             phase_reward=phase["reward_mean"], sequences=phase["sequences"],
                             transitions=phase["transitions"], epochs=record["ppo_epochs"],
                             optimizer_steps=record["ppo"]["optimizer_steps"]))
    for update, directory in ((0, control / "eval_u000"),
                              (settings["source_update"], source / f"eval_u{settings['source_update']:03d}")):
        summary = json.loads((directory / "summary.json").read_text())
        rows.append(dict(split="eval", expert="combined", update=update, episodes=summary["episodes"],
                         successes=summary["successes"], task_successes=summary["successes"],
                         phase_reward="", sequences="", transitions="", epochs="", optimizer_steps=""))
    for summary_path in sorted(run.glob("eval_u*/summary.json")):
        summary = json.loads(summary_path.read_text())
        rows.append(dict(split="eval", expert="combined", update=int(summary_path.parent.name[6:]),
                         episodes=summary["episodes"], successes=summary["successes"],
                         task_successes=summary["successes"], phase_reward="", sequences="",
                         transitions="", epochs="", optimizer_steps=""))
    latest = max(row["update"] for row in rows)
    output.mkdir(parents=True, exist_ok=True)
    stem = output / f"shield_independent_experts_u{latest:03d}"
    with stem.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11,
                         "axes.unicode_minus": False, "svg.fonttype": "path",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    fig.subplots_adjust(left=.055, right=.97, bottom=.22, top=.75, wspace=.30)
    fig.suptitle("Shield · 独立采木 / 采铁模型", fontsize=22, fontweight="bold", y=.97)
    fig.text(.5, .85, f"从 u{settings['source_update']:03d} model＋optimizer 分叉续训 · "
             f"32 环境 · 每个模型每批 {settings['episodes']} 局 · {settings['ppo']['ppo_epochs']} PPO epochs",
             ha="center", color="#526174")
    for expert, title, color in (("wood", "采木", "#278575"), ("iron", "采铁", "#D48224")):
        selected = [row for row in rows if row["split"] == "train" and row["expert"] == expert]
        if not selected:
            continue
        xs = [row["update"] for row in selected]
        rates = [100 * row["successes"] / row["episodes"] for row in selected]
        rewards = [row["phase_reward"] for row in selected]
        axes[0].plot(xs, rates, "o-", color=color, label=title, lw=2)
        axes[1].plot(xs, rewards, "o-", color=color, label=title, lw=2)
        axes[0].annotate(f"{percent_text(rates[-1])}% ({selected[-1]['successes']}/{selected[-1]['episodes']})",
                         (xs[-1], rates[-1]), xytext=(0, 10), textcoords="offset points",
                         color=color, ha="center")
    axes[0].set_title("训练：目标 phase 完成率", loc="left", fontweight="bold")
    axes[1].set_title("训练：目标 phase 平均回报", loc="left", fontweight="bold")
    train_updates = sorted({row["update"] for row in rows if row["split"] == "train"})
    for ax in axes[:2]:
        ax.set(xlim=(min(train_updates) - .6, latest + .6), xticks=train_updates,
               xlabel="采样轮次（更新前模型）")
        ax.legend(frameon=False, loc="lower left")
    axes[1].set_ylim(0, 1.12)
    evaluation = [row for row in rows if row["split"] == "eval"]
    axes[2].plot([row["update"] for row in evaluation],
                 [100 * row["successes"] / row["episodes"] for row in evaluation],
                 "o--", color="#2463B3", lw=2)
    for index, row in enumerate(evaluation):
        rate = 100 * row["successes"] / row["episodes"]
        axes[2].annotate(f"{percent_text(rate)}% ({row['successes']}/{row['episodes']})", (row["update"], rate),
                         xytext=(0, 12 if index % 2 == 0 else -23), textcoords="offset points",
                         ha="left" if index == 0 else "right", color="#2463B3")
    axes[2].axvline(settings["source_update"] + .5, color="#929AA5", linestyle=":")
    axes[2].set(title="固定评测：原始 Shield 任务", xlabel="模型更新轮次",
                xticks=[row["update"] for row in evaluation], xlim=(-1, latest + 1))
    for ax in (axes[0], axes[2]):
        ax.set_ylim(0, 112)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    for ax in axes:
        ax.grid(axis="y", color="#E4E9EF")
        ax.set_axisbelow(True)
    fig.text(.055, .105, "训练分开采样：采木保留持铁起点（远树 75%）；采铁为野外铁块 near/wide 各半。失败轨迹照常参与 PPO。",
             color="#526174")
    fig.text(.055, .05, "任务/spec、奖励、成功判定不变；固定评测仍为原始 8 起点×4 局。训练 phase 完成率不是整局 Shield 成功率。",
             color="#526174")
    for suffix in (".png", ".pdf", ".svg"):
        fig.savefig(stem.with_suffix(suffix), dpi=180, facecolor="white")
    plt.close(fig)
    return {"figure": str(stem.with_suffix(".png")), "data": str(stem.with_suffix(".csv"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evaluation-control", type=Path,
                        help="include a completed repair comparison before further training")
    args = parser.parse_args()
    print(json.dumps(plot_run(args.run, args.output, args.evaluation_control)))


if __name__ == "__main__":
    main()
