"""The catalog of tools: what the model sees of them, and how it finds the right ones.

Thousands of tools would make the prompt too long, even with one line for each. So the model gets an overview of the
services and, if they are few enough, the lookups that most requests begin with. It searches for everything else and
writes the queries itself, because users rarely use the words of the tools: "let the team know" is slack_send_message.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from collections.abc import Collection

from backend.helpers.signature import definition, signature
from backend.tooling import ToolSpec

logger = logging.getLogger("chat")

# Each query brings this many of the best tools, and as many of the best that the model has not seen.
BEST = 8
# Each query also brings the lookups of its service that need no ID, at most this many.
WAYS_IN = 12
# In characters, about 3,000 tokens. If the lookups that need no ID are longer than this, the prompt leaves them out.
LONGEST_START = 12_000
# Words in the overview, shared by all services.
TOPICS = 500

# Words in the names of tools. A tool with a word from both groups counts as a change, such as "get_or_create".
LOOKUPS = set(
    "browse check describe download fetch find get history info list lookup ls query read retrieve search show "
    "status view".split()
)
DELETIONS = set("cancel clear delete destroy drop empty erase purge remove revoke trash wipe".split())
CHANGES = DELETIONS | set(
    "add archive assign create edit insert manage mark modify move rename replace save send set transition update "
    "write".split()
)
# Arguments that can be filled in right away, unlike an ID, which has to be found first.
SEARCH_WORDS = {"q", "query", "search", "text", "term", "keyword", "keywords", "name", "method", "action"}


def split(text: str) -> list[str]:
    """Return the words of a text or a name in lower case.

    list_calendars, listCalendars and LIST-CALENDARS all have the words "list" and "calendars".
    """
    return re.findall(r"[^\W\d_]+|\d+", re.sub(r"([a-z])([A-Z])", r"\1 \2", text).lower())


def stems(text: str) -> list[str]:
    """Return the words of a text without their endings, so that all forms of a word are the same.

    "repositories" matches "repository", and "branches" matches "branch". Three to seven letters of a word stay.
    """
    return [re.sub(r"(?<=...)[esiy]+$", "", word)[:7] for word in split(text)]


def is_lookup(name: str) -> bool:
    """Check whether a tool only looks something up.

    Only its name can tell, because the definitions of tools don't say it. In doubt, it counts as a change.
    """
    words = set(split(name))
    return bool(words & LOOKUPS) and not words & CHANGES


class Catalog:
    """The tools of one user.

    Users with other tools need another catalog. It takes a moment to build, so keep it between requests.
    """

    def __init__(self, tools: dict[str, ToolSpec]):
        self.tools: dict[str, ToolSpec] = {}
        # Each tool on one line, as the model sees it.
        self.lines: dict[str, str] = {}
        # The words of each tool, and how much they count in a search.
        self.words: dict[str, Counter] = {}
        # The lookups of each service that need no ID. They are where the IDs for the other tools come from.
        self.ways_in: dict[str, list[str]] = {}
        for name, tool in tools.items():
            try:
                self.add(name, tool)
            except Exception:
                # One tool with a broken definition must not stop all the others.
                logger.exception(f"{name} is left out")
        self.average = sum(words.total() for words in self.words.values()) / max(1, len(self.tools))

    def add(self, name: str, tool: ToolSpec) -> None:
        """Add a tool, with everything that the prompt and the search need of it."""
        line, schema = signature(tool), definition(tool)
        words = Counter(stems(f"{tool.description} {' '.join(schema.get('properties', {}))}"))
        # The name says the most about a tool, so its words count three times.
        words.update(dict.fromkeys(stems(name), 3))
        if is_lookup(name) and SEARCH_WORDS.issuperset(schema.get("required", [])):
            self.ways_in.setdefault(tool.service, []).append(name)
        self.tools[name], self.lines[name], self.words[name] = tool, line, words

    def overview(self) -> str:
        """Return one line for each service, with the number of its tools and what they are about.

        For example: "slack (10): conversations, messages, users, token, health, full, thread".
        """
        services: dict[str, list[str]] = {}
        for tool in self.tools.values():
            services.setdefault(tool.service, []).append(tool.name)
        lines = []
        for service, names in sorted(services.items()):
            topics, spelling = Counter(), {}
            for word in split(" ".join(names)):
                if len(word) > 2 and word not in LOOKUPS | CHANGES and word not in service.lower():
                    # "issue" and "issues" are one topic, in the spelling that comes first.
                    topics[spelling.setdefault(stems(word)[0], word)] += 1
            most = max(3, min(10, TOPICS // len(services)))
            lines.append(
                f"{service} ({len(names)}): {', '.join(word for word, _ in topics.most_common(most)) or 'search'}"
            )
        return "\n".join(lines)

    def start(self) -> list[str]:
        """Return the lookups that are in the prompt from the start: all that need no ID, or none if they are too long.

        With them, many requests need no search at all.
        """
        names = [name for ways_in in self.ways_in.values() for name in ways_in]
        return names if sum(len(self.lines[name]) for name in names) <= LONGEST_START else []

    def find(self, queries: list[str], seen: Collection[str] = ()) -> list[str]:
        """Return the names of the tools that fit the queries.

        The lookups that need no ID come along with them: most tools need an ID from there, but no query asks for them.
        `seen` are the tools that the model knows already. They can be found again, but they never push out new ones.
        """
        found = []
        for query in queries:
            ranking = self.search(query)
            if ranking:
                place = {name: number for number, name in enumerate(ranking)}
                # Without spaces, so that "Google Calendar" names the service googlecalendar.
                text = "".join(split(query))
                services = [service for service in self.ways_in if len(service) > 2 and "".join(split(service)) in text]
                # If the query names no service, that of the best tool counts.
                ways_in = [
                    name
                    for service in services or [self.tools[ranking[0]].service]
                    for name in self.ways_in.get(service, [])
                ]
                new = [name for name in ranking if name not in seen]
                found += (
                    ranking[:BEST]
                    + new[:BEST]
                    + sorted(ways_in, key=lambda name: place.get(name, len(place)))[:WAYS_IN]
                )
        return list(dict.fromkeys(found))

    def search(self, query: str) -> list[str]:
        """Return all tools that share a word with the query, best first.

        The score is BM25, the usual formula for text search, with its usual parameters (k1 = 1.2, b = 0.75). A word
        counts more if few tools have it, and less if a tool has many other words.
        """
        score = Counter()
        for word in dict.fromkeys(stems(query)):
            found = {}
            for name, words in self.words.items():
                # A part of the service counts as much as a word in the name: "calendar" means googlecalendar.
                in_service = len(word) > 2 and word in self.tools[name].service.lower()
                if count := max(words[word], 3 * in_service):
                    found[name] = count
            rarity = math.log(1 + (len(self.tools) - len(found) + 0.5) / (len(found) + 0.5))
            for name, count in found.items():
                length = self.words[name].total() / self.average
                score[name] += rarity * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * length))
        # The exact name of a tool always comes first.
        if query in self.tools:
            score[query] = math.inf
        return [name for name, _ in score.most_common()]
