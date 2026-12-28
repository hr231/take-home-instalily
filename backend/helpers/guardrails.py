"""Two checks right before something is changed.

Rule A: only change what was found. An ID that is in no result may be made up, so a change with such an ID is refused.
Rule B: look in the other place first. "Our launch doc" can be in Drive or in Linear, but a model that has found one
often doesn't look for the other. So the program does, and if something else fits too, the change waits once.
"""

from __future__ import annotations

import json
import logging
import re
from typing import NamedTuple

from backend.chat_schema import ToolCallLog
from backend.helpers.catalog import CHANGES, Catalog, is_lookup, split, stems
from backend.helpers.executor import Executor

logger = logging.getLogger("chat")

# Rule A: arguments that hold an ID.
ID = re.compile(r"(^|_)id$|Id$|ID$|^channel$")
# These can't be found in a result, because they are made up for something new, or stand for a color or a theme.
NOT_TO_BE_FOUND = re.compile(r"\.requestId$|_WATCH\.id$|\.themeId$|\.color_?[Ii]d$")
# Words that work in the place of an ID.
ALIASES = {"me", "primary", "root"}
# Results that start like this only repeat the ID that the model has used, so they don't prove that it exists.
NO_PROOF = ("Not done. ", "error: ", '{"error": ')

# Rule B: the lookups that find documents and tickets. For each one: what it finds, its service as users call it, its
# arguments, the list in its result, and where the title is in there. WORD stands for the word to search for.
WORD = "(the word)"
PLACES = {
    "GOOGLEDRIVE_FIND_FILE": ("document", "Drive", {"q": WORD, "includeItemsFromAllDrives": True}, "files", "name"),
    "linear_list_documents": ("document", "Linear", {"query": WORD}, "documents", "title"),
    "linear_list_issues": ("ticket", "Linear", {"query": WORD}, "issues", "title"),
    "github_search_issues": ("ticket", "GitHub", {"query": WORD}, "items", "title"),
}
# Words that don't tell which document or ticket is meant: its kind, what to do with it, and little words.
KINDS = set(stems("document doc file page ticket issue task bug"))
LITTLE_WORDS = CHANGES | set(
    "the and for with from about into our this that not all you your how why what when who are can has have will its "
    "one".split()
)
MOST = 5  # other things that the model is told about, at most


class Thing(NamedTuple):
    """A document or a ticket that one of the lookups in PLACES has found."""

    kind: str
    service: str
    title: str
    id: str
    state: str  # empty for documents

    def __str__(self) -> str:
        """Return the title and what tells it apart from others, as the model gets to see it."""
        return (
            f"{json.dumps(self.title, ensure_ascii=False)} "
            f"({', '.join(filter(None, [self.service, self.id, self.state]))})"
        )

    def is_closed(self) -> bool:
        """Check whether this is a ticket that is done or canceled."""
        return bool(re.search("closed|done|cancel", self.state))

    def is_named(self, request: str) -> bool:
        """Check whether the user has said which one it is, with its service or its ID.

        An issue on GitHub only has a number, which needs a word or a # in front of it: "April 2" is not issue 2.
        """
        service = "drive|google docs?" if self.service == "Drive" else self.service
        name, _, number = self.id.partition("#")
        return bool(
            re.search(
                rf"(?<!\w)({service}|{f'(#|issue |ticket |number ){number}' if number else re.escape(name)})(?!\w)",
                request,
                re.IGNORECASE,
            )
        )


class Guardrails:
    """The checks for all changes of one turn.

    The prompt doesn't mention them. The model only hears of them when they stop a change.
    """

    def __init__(self, catalog: Catalog, log: list[ToolCallLog], conversation: list[dict]):
        # These are the lists that agent.run adds to, so they are always up to date.
        self.catalog, self.log, self.conversation = catalog, log, conversation
        # The IDs of the things for which the other places were already searched.
        self.looked: set[str] = set()
        # The lookups that this class has made itself.
        self.own: list[ToolCallLog] = []

    def check(self, calls: list[ToolCallLog]) -> list[str | None]:
        """Return for each call of a step what the model is told instead of a result, or None if the call is fine."""
        return [
            self.objection(call) if call.name in self.catalog.tools and not is_lookup(call.name) else None
            for call in calls
        ]

    def objection(self, call: ToolCallLog) -> str | None:
        """Return what speaks against a change, or None.

        If a check itself fails, the change goes through: a mistake in here must not stop the request.
        """
        try:
            return self.made_up(call) or self.others_fit(call)
        except Exception:
            logger.exception("a guardrail failed, so the request goes on without it")
            return None

    def made_up(self, call: ToolCallLog) -> str | None:
        """Apply rule A: return an objection if an ID may be made up.

        An ID is fine if it is in a result, in a message or in the line of the tool, such as a default. In messages, it
        only counts with a digit or an @: "#timelines" can be just a name there, unlike "ENG-4".
        """
        for name, value in call.arguments.items():
            if (
                ID.search(name)
                and isinstance(value, str)
                and value
                and not NOT_TO_BE_FOUND.search(f"{call.name}.{name}")
            ):
                was_said = re.search(r"[\d@]", value) and value.lower() in " ".join(self.said()).lower()
                if not (was_said or value in ALIASES or value in self.catalog.lines[call.name] or self.has_seen(value)):
                    return (
                        f'Not done. {name} = "{value}" is in no result, so it may not exist. Look it up first. '
                        "If it doesn't exist, tell the user."
                    )
        return None

    def others_fit(self, call: ToolCallLog) -> str | None:
        """Apply rule B: return an objection if the user may mean something else than what this call would change.

        This happens only once for each thing in a turn, so the same call goes through when the model repeats it. The
        others have to fit as well as this one: "the Q1 summary" is not "Q2 Summary".
        """
        target, request = self.target(call), self.said()[-1]
        if not target or target.id in self.looked or target.is_named(request):
            return None
        self.looked.add(target.id)
        said, title = set(stems(request)), set(stems(target.title)) - KINDS
        # The words that the request and the title have in common. Numbers alone don't tell what is meant.
        shared = [
            stem
            for stem, word in zip(stems(target.title), split(target.title))
            if stem in said - KINDS and word not in LITTLE_WORDS and (len(word) > 2 or word.isdigit())
        ]
        if not any(stem.isalpha() for stem in shared):
            return None
        must_have = set(shared)
        # If the user has said the whole title, a longer one is not meant.
        may_have = said | KINDS if len(title) > 1 and title <= said else None
        others = []
        for thing in self.look(target.kind, max(shared, key=len)):
            words = set(stems(thing.title))
            # A closed ticket is only meant if this one is closed as well.
            fits = (
                must_have <= words
                and (may_have is None or words <= may_have)
                and (target.is_closed() or not thing.is_closed())
            )
            if fits and not self.has_seen(thing.title, *thing.id.split("#")):
                others.append(str(thing))
        if not others:
            return None
        return (
            f"Not done yet. This would change {target}. There is more that fits, and that you haven't seen: "
            f"{'; '.join(others[:MOST])}. If the user may mean one of these, change nothing and ask which one. "
            "If it is clear that they don't, make the same call again."
        )

    def target(self, call: ToolCallLog) -> Thing | None:
        """Return the document or ticket that a call would change, if a lookup in PLACES has found it in this turn."""
        # An issue on GitHub has no single argument for its ID, but its repository and its number.
        given = {"owner": "", "repo": "", "issue_number": "", **call.arguments}
        values = [*map(str, call.arguments.values()), f"{given['owner']}/{given['repo']}#{given['issue_number']}"]
        found = {thing.id: thing for earlier in self.log for thing in things(earlier)}
        return next((found[value] for value in values if value in found), None)

    def look(self, kind: str, word: str) -> list[Thing]:
        """Return everything of this kind that the lookups in PLACES find for a word.

        They are logged like the lookups of the model. One that fails has found nothing.
        """
        found = []
        for lookup, (finds, _, arguments, _, _) in PLACES.items():
            if finds == kind and lookup in self.catalog.tools:
                call = ToolCallLog(
                    name=lookup,
                    arguments={name: word if value == WORD else value for name, value in arguments.items()},
                )
                self.log.append(call)
                self.own.append(call)
                Executor(self.catalog, self.log, []).do(call)
                found += things(call)
        return found

    def calls_of_the_model(self) -> list[ToolCallLog]:
        """Return the log without the lookups of the guardrails."""
        return [call for call in self.log if call not in self.own]

    def has_seen(self, *parts: str) -> bool:
        """Check whether the model has got all of these texts in one result, in this turn or in an earlier one."""
        results = [
            item["output"]
            for item in self.conversation
            if item.get("type") == "function_call_output" and not item["output"].startswith(NO_PROOF)
        ]
        # The results are JSON, so the texts are compared in the form that they have in there.
        return any(all(json.dumps(part, ensure_ascii=False)[1:-1] in result for part in parts) for result in results)

    def said(self) -> list[str]:
        """Return what the user and the assistant have said, up to the request, which is the last one.

        What the model writes after the request doesn't count, or it could prove its own IDs.
        """
        last = max(number for number, item in enumerate(self.conversation) if item.get("role") == "user")
        contents = [
            item["content"] for item in self.conversation[: last + 1] if item.get("role") in ("user", "assistant")
        ]
        # A message can be a text or, if it comes from the model, a list of parts.
        return [
            content if isinstance(content, str) else " ".join(part.get("text") or "" for part in content)
            for content in contents
        ]


def things(call: ToolCallLog) -> list[Thing]:
    """Return the documents or tickets that a lookup in PLACES has found, without folders and what is in the trash."""
    if call.name not in PLACES or not call.result:
        return []
    kind, service, _, items, title = PLACES[call.name]
    return [
        Thing(
            kind,
            service,
            item[title],
            # On GitHub, the number is not enough, because every repository has an issue 1.
            item.get("id") or f"{item['repository']}#{item['number']}",
            item.get("state") or "",
        )
        for item in call.result[items]
        if item.get(title) and not item.get("trashed") and not str(item.get("mimeType")).endswith("folder")
    ]
