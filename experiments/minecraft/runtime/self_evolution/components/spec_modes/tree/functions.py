"""Materialize and load Codex-generated tree functions."""

from __future__ import annotations

import ast
import builtins
import hashlib
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, Mapping


_SAFE_BUILTINS = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "len",
    "list",
    "max",
    "min",
    "range",
    "set",
    "str",
    "sum",
    "tuple",
    "zip",
)


def _generated_entry(source: str, function: str) -> ast.FunctionDef:
    syntax = ast.parse(source)
    forbidden = (
        ast.AsyncFunctionDef,
        ast.ClassDef,
        ast.Global,
        ast.Import,
        ast.ImportFrom,
        ast.Nonlocal,
    )
    if any(isinstance(node, forbidden) for node in ast.walk(syntax)):
        raise ValueError(
            "generated source may contain only pure synchronous functions"
        )
    if any(
        isinstance(node, (ast.Name, ast.Attribute))
        and str(
            node.id if isinstance(node, ast.Name) else node.attr
        ).startswith("__")
        for node in ast.walk(syntax)
    ):
        raise ValueError("generated source may not access dunder names")
    body = list(syntax.body)
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    functions = [
        node
        for node in body
        if isinstance(node, ast.FunctionDef)
    ]
    if len(functions) != len(body):
        raise ValueError(
            "generated source may contain only function definitions"
        )
    for node in functions:
        arguments = [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
        ]
        if (
            node.decorator_list
            or node.returns is not None
            or any(argument.annotation is not None for argument in arguments)
        ):
            raise ValueError(
                "generated functions may not use decorators or annotations"
            )
    entry = next(
        (node for node in functions if node.name == function),
        None,
    )
    if entry is None:
        raise ValueError(
            f"generated source does not define {function!r}"
        )
    return entry


def materialize_generated_functions(
    decision: Mapping[str, Any],
    *,
    output_dir: str | Path,
) -> Dict[str, Any]:
    copied = dict(decision)
    if "new_spec" not in copied and "replacement" not in copied:
        return copied

    refs: Dict[str, Dict[str, str]] = {}
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for item in copied.get("generated_functions", []):
        function_id = str(item["id"])
        function = str(item["function"])
        if not function_id.isidentifier() or not function.isidentifier():
            raise ValueError(
                "generated function id and entry point must be identifiers"
            )
        if function_id in refs:
            raise ValueError(
                f"duplicate generated function id: {function_id!r}"
            )
        source = str(item["source"])
        _generated_entry(source, function)
        digest = hashlib.sha256(source.encode()).hexdigest()
        path = output / f"{function_id}_{digest[:12]}.py"
        path.write_text(source, encoding="utf-8")
        refs[function_id] = {
            "path": str(path.resolve()),
            "function": function,
            "sha256": digest,
        }

    used_ids: set[str] = set()

    def replace(value: Any) -> Any:
        if isinstance(value, list):
            return [replace(item) for item in value]
        if not isinstance(value, Mapping):
            return value
        data = {str(key): replace(item) for key, item in value.items()}
        function_id = data.pop("generated_function", None)
        if function_id is None:
            return data
        function_id = str(function_id)
        if function_id not in refs:
            raise ValueError(
                f"missing generated function source for id: "
                f"{function_id!r}"
            )
        used_ids.add(function_id)
        return {**data, **refs[function_id]}

    for key in ("new_spec", "replacement", "episode_memory"):
        if key in copied:
            copied[key] = replace(copied[key])
    unused_ids = sorted(set(refs) - used_ids)
    if unused_ids:
        raise ValueError(
            f"unused generated function ids: {unused_ids}"
        )
    copied.pop("generated_functions", None)
    return copied


def validate_generated_function(
    reference: Mapping[str, Any],
    *,
    parameter_count: int | None = None,
) -> str:
    path = Path(str(reference["path"]))
    source = path.read_text(encoding="utf-8")
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != str(reference["sha256"]):
        raise ValueError(f"generated function hash mismatch: {path}")
    entry = _generated_entry(source, str(reference["function"]))
    if parameter_count is not None:
        positional = len(entry.args.posonlyargs) + len(entry.args.args)
        if (
            positional != parameter_count
            or entry.args.vararg is not None
            or entry.args.kwarg is not None
            or entry.args.kwonlyargs
        ):
            raise ValueError(
                f"generated entry point must accept exactly "
                f"{parameter_count} positional arguments"
            )
    return source


def load_generated_function(
    reference: Mapping[str, Any],
    *,
    globals: Mapping[str, Any] | None = None,
) -> Callable[..., Any]:
    path = Path(str(reference["path"]))
    source = validate_generated_function(reference)
    namespace: Dict[str, Any] = {
        "__builtins__": MappingProxyType(
            {name: getattr(builtins, name) for name in _SAFE_BUILTINS}
        ),
        **dict(globals or {}),
    }
    exec(compile(source, str(path), "exec"), namespace, namespace)
    function = namespace[str(reference["function"])]
    if not callable(function):
        raise TypeError(
            f"generated entry point is not callable: "
            f"{reference['function']!r}"
        )
    return function


class FunctionRegistry:
    def __init__(self) -> None:
        self._cache: Dict[tuple[str, str], Callable[..., Any]] = {}

    def load(self, reference: Mapping[str, Any]) -> Callable[..., Any]:
        path = Path(str(reference["path"]))
        function = str(reference["function"])
        key = (str(path.resolve()), function)
        if key not in self._cache:
            self._cache[key] = load_generated_function(reference)
        return self._cache[key]


def selector_decision(value: Any) -> tuple[str, str]:
    return str(value["child"]), str(value["reason"])
