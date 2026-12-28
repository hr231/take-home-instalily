"""Runs what the model asks for: searches for tools, and calls of tools.

If something goes wrong, the model gets the reason and can try again. Three things are not left to the model: a change
that was already made is stopped once, changes wait if something before them in the same step failed, and a result that
is too long is cut.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from backend.chat_schema import ToolCallLog
from backend.helpers.catalog import Catalog, is_lookup
from backend.helpers.signature import definition
from pydantic import ValidationError

logger = logging.getLogger("chat")

LONGEST_RESULT = 20_000  # characters, about 5,000 tokens
AT_ONCE = 8  # lookups at the same time

SECOND_LOOK = (
    "Not done yet, nor anything else in this step, because this makes the same change twice. Look at the results "
    "above: is it done already? Even a call with an error can have worked. If it isn't done, or if the user wants it "
    "twice, make the same calls again."
)


class Executor:
    """Runs the calls of one turn."""

    def __init__(self, catalog: Catalog, log: list[ToolCallLog], known: list[str], guardrails=None):
        self.catalog, self.log, self.guardrails = catalog, log, guardrails
        # The tools that the model has seen, at first those in the prompt. A search shows each tool only once.
        self.shown: set[str] = set(known)
        # Repeated changes that were stopped, so that the model looks again. The next time, they are carried out.
        self.stopped: set[str] = set()

    def run(self, items: list[dict]) -> list[dict]:
        """Run the calls of one step, and return their results in the form in which the model gets them.

        Lookups run at the same time. If one of the calls is a change, all of them run one after the other.
        """
        calls = [read(item["name"], item["arguments"]) for item in items]
        repeated = {key(call) for call in calls if self.is_repeated(call)}
        if not repeated <= self.stopped:
            # The whole step waits, because the other calls can depend on the repeated one.
            self.stopped |= repeated
            results = [SECOND_LOOK] * len(calls)
        elif all(is_lookup(call.name) for call in calls):
            # They are logged before they run, so the log has them in the order of the step.
            self.log += [call for call in calls if call.name in self.catalog.tools]
            with ThreadPoolExecutor(AT_ONCE) as pool:
                results = list(pool.map(self.do, calls))
        elif any(texts := self.guardrails.check(calls) if self.guardrails else []):
            results = [self.hold(call, text) for call, text in zip(calls, texts)]
        else:
            results = [self.do_in_order(call, calls) for call in calls]
        return [
            {"type": "function_call_output", "call_id": item["call_id"], "output": result}
            for item, result in zip(items, results)
        ]

    def is_repeated(self, call: ToolCallLog) -> bool:
        """Check whether a call makes the same change as one in an earlier step.

        It doesn't matter if the earlier one returned an error, because it can have worked all the same.
        """
        return call.name in self.catalog.tools and not is_lookup(call.name) and key(call) in map(key, self.log)

    def hold(self, call: ToolCallLog, text: str | None) -> str:
        """Return the result of a call in a step that the guardrails have stopped.

        Nothing is changed in such a step. Lookups run as usual, and a call that is a mistake gets its error. `text` is
        what the guardrails say about this call, if anything.
        """
        if call.name in self.catalog.tools and not is_lookup(call.name):
            return text or "Not done yet, because another call in this step has to wait."
        return self.do_in_order(call, [])

    def do_in_order(self, call: ToolCallLog, step: list[ToolCallLog]) -> str:
        """Run a call, unless it is a change and another call in the step has failed.

        A change can depend on what comes before it: "It's merged!" must not be posted if the merge failed.
        """
        if any(other.error for other in step) and not call.error and not is_lookup(call.name):
            return "Not done yet, because another call in this step failed."
        if call.name in self.catalog.tools:
            self.log.append(call)
            self.stopped.discard(key(call))
        return self.do(call)

    def do(self, call: ToolCallLog) -> str:
        """Run a call, store its result or its error in it, and return the text that the model gets."""
        if call.error:
            return f"error: {call.error}"
        if call.name == "find_tools":
            return self.find(call.arguments.get("queries"))
        if call.name not in self.catalog.tools:
            call.error = f"There is no tool {call.name}."
            return f"error: {call.error} These are like it:\n{self.find([call.name])}"
        tool = self.catalog.tools[call.name]
        try:
            shown = call.result = clean(tool.invoke(**call.arguments).model_dump(mode="json")["result"])
        except Exception as error:
            # With all that is known about the tool, the model can correct its call without another search.
            call.error = clean(reason(error))
            shown = {
                "error": call.error,
                "tool": self.catalog.lines[call.name],
                "arguments": definition(tool).get("properties", {}),
            }
        text = json.dumps(shown, ensure_ascii=False)
        if len(text) > LONGEST_RESULT:
            return (
                f"{text[:LONGEST_RESULT]}\n"
                f"(This was cut: it has {len(text):,} characters. Ask for less, or for the next part.)"
            )
        return text

    def find(self, queries: list[str] | str | None) -> str:
        """Return the tools that fit the queries, one on each line. Tools that the model has seen are only named."""
        queries = [queries] if isinstance(queries, str) else queries
        if not isinstance(queries, list) or not queries:
            return "error: queries must be a list of short texts."
        found = self.catalog.find([str(query) for query in queries], self.shown)
        logger.info(f"searched for {', '.join(map(str, queries))}: {len(found)} tools")
        if not found:
            return "Nothing fits. Try other words, or another service."
        new = [name for name in found if name not in self.shown]
        seen = ", ".join(name for name in found if name in self.shown)
        self.shown.update(new)
        lines = [self.catalog.lines[name] for name in new] or ["Nothing new."]
        return "\n".join(lines + [f"You have already seen these, which fit too: {seen}"] * bool(seen))


def read(function: str, arguments: str) -> ToolCallLog:
    """Return the call that the model wants to make.

    It should write {"name": ..., "arguments": {...}}. Other forms are accepted if they can only mean one thing. If the
    call can't be read, it has an error, which the model gets as the result.
    """
    try:
        given = clean(json.loads(arguments))
        # This is find_tools, or a tool that the model calls directly by its name.
        if function != "call_tool":
            return ToolCallLog(name=function, arguments=given)
        name = given.pop("name")
        # A change needs arguments, even if they are empty. Without them, it is unclear what the model wants to change.
        if not given and not is_lookup(name):
            raise KeyError("arguments")
        inner = given.pop("arguments", {})
        # The arguments can also be a text with JSON in it.
        inner = clean(json.loads(inner)) if isinstance(inner, str) else inner
        # What is left in `given` are arguments that stand next to the name.
        return ToolCallLog(name=name, arguments={**given, **inner})
    except (AttributeError, KeyError, TypeError, ValueError):
        return ToolCallLog(name=function, error=f"This call can't be read, or it has no arguments: {arguments[:200]}")


def key(call: ToolCallLog) -> str:
    """Return a text that is the same for all calls that do the same.

    An argument that is null does the same as one that is left out.
    """
    return json.dumps(
        [call.name, {name: value for name, value in call.arguments.items() if value is not None}], sort_keys=True
    )


def clean(value: Any) -> Any:
    """Return the value with a question mark in the place of every half emoji.

    Some programs cut a text in the middle of an emoji, and the half that is left can't be sent anywhere.
    """
    return json.loads(json.dumps(value, ensure_ascii=False).encode(errors="replace"))


def reason(error: Exception) -> str:
    """Return what went wrong, as a text for the model."""
    # The text of Pydantic itself is long, and has links for developers.
    if isinstance(error, ValidationError):
        return "; ".join(f"{'.'.join(map(str, part['loc']))}: {part['msg']}" for part in error.errors())
    return f"{type(error).__name__}: {error}"
