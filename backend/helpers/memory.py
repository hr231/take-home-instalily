"""The memory of a conversation: the tools, calls and results that the model has seen in earlier turns.

It stays on the server. From the client, only the messages of the user and the assistant are used, so nobody can make up
results of tools. If a conversation is not in the memory, for example after a restart, the model goes on with what the
user can see, and looks things up again. Several servers would need a store that they share.
"""

from __future__ import annotations

import json
from collections import OrderedDict

from backend.chat_schema import ChatMessage

MOST_TURNS = 1_000  # that are kept, of all conversations together
LONGEST_CONVERSATION = 400_000  # bytes, about 100,000 tokens. A longer one is not kept

# A request has no ID for its conversation, so the user and the visible messages are the key.
conversations: OrderedDict[str, list[dict]] = OrderedDict()


def recall(user: str, messages: list[ChatMessage]) -> list[dict]:
    """Return the conversation as the model has seen it, followed by the new message, which is the last one."""
    *earlier, new = visible(messages)
    return [*conversations.get(key(user, earlier), earlier), new]


def remember(user: str, messages: list[ChatMessage], conversation: list[dict]) -> None:
    """Keep what the model has seen for the next turn. The last message is the answer that the user got."""
    name, seen = key(user, visible(messages)), [*conversation, *visible(messages)[-1:]]
    # Two chats look the same, and nobody can tell which one goes on. So only what they have in common is kept.
    if conversations.get(name, seen) != seen:
        seen = visible(messages)
    if len(json.dumps(seen, ensure_ascii=False).encode()) <= LONGEST_CONVERSATION:
        conversations[name] = seen
    if len(conversations) > MOST_TURNS:
        # This removes the oldest turn.
        conversations.popitem(last=False)


def visible(messages: list[ChatMessage]) -> list[dict]:
    """Return only what the user and the assistant said. A client has no reason to send anything else."""
    return [message.model_dump() for message in messages if message.role in ("user", "assistant")]


def key(user: str, messages: list[dict]) -> str:
    """Return the key of a conversation. It has the user in it, so nobody gets the memory of somebody else."""
    return json.dumps([user, messages])
