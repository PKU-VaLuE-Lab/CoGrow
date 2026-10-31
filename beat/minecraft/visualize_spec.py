"""Render a BEAT tree spec as a compact case-study PDF."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import textwrap
from pathlib import Path


COLORS = {
    "seqand": ("#DCEBFA", "#3973A9"),
    "xor": ("#FFF0C2", "#B7791F"),
    "script": ("#DDF3E4", "#39845A"),
    "rl": ("#FADDE1", "#B64E62"),
}


def words(value: str) -> str:
    value = re.sub(r"[_-]+", " ", value).strip()
    return value[:1].upper() + value[1:]


def wrapped(value: str, width: int = 28) -> str:
    return "\n".join(textwrap.wrap(value, width=width, break_long_words=False))


def condition_text(selector: dict) -> str:
    condition = selector.get("condition", selector)
    kind = condition.get("type", "condition")
    if kind == "inventory_count_at_least":
        items = condition.get("items", [])
        item = " or ".join(words(str(x)).lower() for x in items) or "target item"
        return f"At least {condition.get('count', 1)} {item} in inventory?"
    if kind == "block_visible":
        items = condition.get("items", condition.get("blocks", []))
        item = " or ".join(words(str(x)).lower() for x in items) or "target block"
        return f"Is {item} visible?"
    if kind == "mob_in_range":
        items = condition.get("items", condition.get("mobs", []))
        mob = " or ".join(words(str(x)).lower() for x in items) or "target mob"
        return f"Is {mob} nearby?"
    if kind in {"all", "any"}:
        parts = [condition_text(x) for x in condition.get("conditions", [])]
        joiner = " and " if kind == "all" else " or "
        return joiner.join(x.rstrip("?") for x in parts) + "?"
    if kind == "not":
        child = condition.get("condition", {})
        return "Not: " + condition_text(child)
    return words(kind) + "?"


def leaf_label(node: dict, phases: dict[str, dict]) -> tuple[str, str]:
    phase = phases[node["phase"]]
    action = words(phase.get("name", node["phase"]))
    executor = node.get("executor", {})
    executor_type = executor.get("type", "rl")
    if executor_type == "script":
        skill = words(executor.get("skill", phase.get("kind", "script"))).lower()
        return f"{wrapped(action)}\nGUI script: {skill}", "script"
    return f"{wrapped(action)}\nSTEVE-1 / RL skill", "rl"


def build_dot(spec: dict, title: str | None = None) -> str:
    phases = {phase["name"]: phase for phase in spec["phases"]}
    title = title or words(spec.get("curriculum_id", "BEAT skill tree"))
    lines = [
        "digraph Spec {",
        "  graph [rankdir=TB, bgcolor=white, pad=0.25, nodesep=0.35, ranksep=0.55,",
        f"         labelloc=t, label={json.dumps(title)},",
        '         fontname="Helvetica-Bold", fontsize=18];',
        '  node [fontname="Helvetica", fontsize=11, penwidth=1.4, margin="0.13,0.09"];',
        '  edge [fontname="Helvetica", fontsize=10, color="#667085", arrowsize=0.7, penwidth=1.2];',
    ]
    serial = 0

    def visit(node: dict) -> str:
        nonlocal serial
        node_name = f"n{serial}"
        serial += 1
        kind = node["type"]
        if kind == "phase":
            label, color_key = leaf_label(node, phases)
            fill, border = COLORS[color_key]
            lines.append(
                f"  {node_name} [label={json.dumps(label)}, shape=box, style=\"rounded,filled\", "
                f"fillcolor=\"{fill}\", color=\"{border}\"];"
            )
            return node_name

        fill, border = COLORS[kind]
        if kind == "seqand":
            label = "SEQ-AND\n" + wrapped(words(node.get("name", node["node_id"])), 24)
            shape, style = "box", "rounded,filled"
        else:
            label = "XOR\n" + wrapped(condition_text(node.get("selector", {})), 25)
            shape, style = "diamond", "filled"
        lines.append(
            f"  {node_name} [label={json.dumps(label)}, shape={shape}, style=\"{style}\", "
            f"fillcolor=\"{fill}\", color=\"{border}\"];"
        )
        children = node.get("children", [])
        for index, child in enumerate(children):
            child_name = visit(child)
            if kind == "seqand":
                edge_label = str(index + 1)
            elif index == 0:
                edge_label = "yes"
            elif index == 1:
                edge_label = "otherwise"
            else:
                edge_label = f"option {index + 1}"
            lines.append(f"  {node_name} -> {child_name} [label={json.dumps(edge_label)}];")
        return node_name

    visit(spec["tree"])
    lines.append("}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument("--title")
    args = parser.parse_args()

    spec = json.loads(args.spec.read_text())
    output = args.output or args.spec.with_name(args.spec.stem + "_tree.pdf")
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["dot", "-Tpdf", "-o", str(output)],
        input=build_dot(spec, args.title),
        text=True,
        check=True,
    )
    print(output)


if __name__ == "__main__":
    main()
