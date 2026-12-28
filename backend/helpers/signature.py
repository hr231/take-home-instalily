"""Writes a tool on one line:

    slack_send_message(text: string, channel: string, thread_ts?: string): Sends a new channel message or thread reply.
    refund(amount?: integer /* In cents */, currency: string = "usd"): Pays money back.

This says nearly the same as the definition in JSON, with less than half of the tokens.
"""

from __future__ import annotations

import inspect
import json
import re
from textwrap import shorten
from typing import Any

from backend.tooling import ToolSpec

LONGEST_DESCRIPTION = 200  # characters, because some tools have pages of text
LONGEST_LINE = 2_000  # characters. A longer line leaves out what the arguments mean
MOST_VALUES = 12  # allowed values that are shown for one argument
DEEPEST = 6  # types inside of each other, because a type can contain itself
# A description that only repeats the name of the argument, such as "Owner. Required.", is left out.
ONLY_THE_NAME = re.compile(r"[\w ]+\. (Required|Optional; .*)\.")


def definition(tool: ToolSpec) -> dict:
    """Return the arguments of a tool as JSON schema.

    Entries that are null are left out, because some servers send null in the place of an empty list.
    """
    return {key: value for key, value in tool.args_model.model_json_schema().items() if value is not None}


def signature(tool: ToolSpec) -> str:
    """Return the line for a tool: its name, its arguments and what it does."""
    schema = definition(tool)
    types = {**schema.get("definitions", {}), **schema.get("$defs", {})}
    arguments = schema.get("properties", {})
    values = {
        name: {**arguments[name], "enum": found}
        for name, found in values_in_code(tool).items()
        if name in arguments
    }
    written = fields({**schema, "properties": {**arguments, **values}}, types)
    line = f"{tool.name}({written}): {shorten(tool.description, LONGEST_DESCRIPTION, placeholder=' ...')}"
    return line if len(line) <= LONGEST_LINE else re.sub(r" /\*.*?\*/", "", line)


def fields(schema: dict, types: dict, depth: int = 0) -> str:
    """Return the arguments of a tool, or the fields of an object, separated by commas."""
    written = []
    for name, details in schema["properties"].items():
        # In JSON schema, a definition can also be just `true`, which allows anything.
        details = details if isinstance(details, dict) else {}
        default, meaning = details.get("default"), details.get("description") or ""
        # An empty default only says that the argument is optional.
        has_default = default not in (None, "", [], {})
        optional = "" if has_default or name in (schema.get("required") or []) else "?"
        text = f"{name}{optional}: {kind(details, types, depth)}"
        if has_default:
            text += f" = {json.dumps(default)}"
        if meaning and not ONLY_THE_NAME.fullmatch(meaning):
            text += f" /* {shorten(meaning, LONGEST_DESCRIPTION, placeholder=' ...')} */"
        written.append(text)
    return ", ".join(written)


def kind(schema: Any, types: dict, depth: int = 0) -> str:
    """Return a type in short, such as string, [string], {path: string} or "open" | "closed".

    A definition can leave out anything. If it doesn't say what the type is, this returns "any".
    """
    if not isinstance(schema, dict) or depth > DEEPEST:
        return "any"
    if "$ref" in schema:
        return kind(types.get(schema["$ref"].split("/")[-1]), types, depth + 1)
    if schema.get("enum") or "const" in schema:
        values = [json.dumps(value) for value in schema.get("enum") or [schema["const"]]]
        return " | ".join(values[:MOST_VALUES] + ["..."] * (len(values) > MOST_VALUES))
    choices = schema.get("anyOf") or schema.get("oneOf") or schema.get("allOf") or []
    if isinstance(schema.get("type"), list):
        choices = [{**schema, "type": one} for one in schema["type"]]
    kinds = dict.fromkeys(kind(choice, types, depth + 1) for choice in choices)
    if known := [k for k in kinds if k not in ("null", "any")]:
        return " | ".join(known)
    if schema.get("type") == "array":
        return f"[{kind(schema.get('items'), types, depth + 1)}]"
    if schema.get("properties"):
        return "{" + fields(schema, types, depth + 1) + "}"
    return schema.get("type", "any")


def values_in_code(tool: ToolSpec) -> dict[str, list[str]]:
    """Return the allowed values of arguments that are only in the code of a tool, as in: if method == "create".

    Most tools list these values in their definition, but the mock tools don't.
    """
    try:
        code = inspect.getsource(tool.callable)
    except (OSError, TypeError):
        # There is no code to read.
        return {}
    found = {}
    for name, rest in re.findall(r"\b(\w+) (?:==|in|not in) (?=(.*))", code):
        found.setdefault(name, []).extend(re.findall(r'"(\w+)"', rest))
    return {name: list(dict.fromkeys(values)) for name, values in found.items() if len(set(values)) > 1}
