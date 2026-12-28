"""The chat endpoint: who is asking, what was said before, and what goes back to the client.

The work itself happens in helpers/: agent.py is the loop, catalog.py finds tools, and executor.py runs them.
"""

from __future__ import annotations

import logging
import time
from functools import lru_cache

from backend.chat_schema import ChatMessage, ChatRequest, ChatResponse
from backend.googlecalendar_mock.state import BASE_NOW
from backend.helpers import memory
from backend.helpers.agent import done_so_far, run
from backend.helpers.catalog import Catalog
from backend.helpers.executor import clean
from fastapi import HTTPException

# This has no effect if the server has set up its own logging.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chat")

# The owner of the mock accounts. In production, this is whoever is signed in.
USER = "Avery Quinn (avery@corp.com)"


@lru_cache
def catalog() -> Catalog:
    """Return the catalog of all tools.

    In production, each user gets a catalog with only the tools that they are allowed to use.
    """
    # Imported here and not at the top of the file, because main.py imports this module.
    from backend.main import get_all_tool_specs

    return Catalog(get_all_tool_specs())


def chat(request: ChatRequest) -> ChatResponse:
    """Answer the last message of a conversation, and list the tool calls that were made for it.

    If something goes wrong on the way, the answer says so, and which changes were already made.
    """
    if request.messages[-1].role != "user":
        raise HTTPException(status_code=422, detail="The last message must come from the user.")
    messages = [ChatMessage(**clean(message.model_dump())) for message in request.messages]
    # The mock accounts have a clock of their own, so the real time would not fit their events and emails.
    who = f"The user is {USER}. It is now {BASE_NOW:%A, %d %B %Y, %H:%M}, {BASE_NOW.tzinfo}."
    conversation, calls, begin = memory.recall(USER, messages), [], time.perf_counter()
    try:
        answer = run(conversation, catalog(), who, calls)
    except Exception as error:
        logger.exception("the request failed")
        answer = (
            f"Sorry, I couldn't finish this, because something went wrong ({type(error).__name__}). "
            f"{done_so_far(calls)}"
        )
        # The error can come from something that the model has seen, so the next turn starts without that.
        conversation = memory.visible(messages)
    failed = sum(call.error is not None for call in calls)
    logger.info(
        f"answered after {time.perf_counter() - begin:.1f} s and {len(calls)} tool calls, {failed} of them failed"
    )
    messages.append(ChatMessage(role="assistant", content=answer))
    memory.remember(USER, messages, conversation)
    return ChatResponse(messages=messages, tool_calls=calls)
