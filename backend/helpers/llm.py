"""The connection to OpenAI.

This is the only file that talks to the provider. The others only know the format of its messages.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

logger = logging.getLogger("chat")
# OPENAI_API_KEY and OPENAI_MODEL can be in this file. Variables that are already set keep their values.
load_dotenv(Path(__file__).parents[2] / ".env")


@lru_cache
def client() -> OpenAI:
    """Return the OpenAI client. The first request creates it, so the server can start without an API key."""
    # In seconds, for each attempt. By default, the client tries twice more if one fails.
    return OpenAI(timeout=45)


def ask_openai(conversation: list[dict], tools: list[dict]) -> tuple[list[dict], str]:
    """Send the conversation to the model. Return its reply as new items for the conversation, and as text.

    The items are its thoughts, followed by tool calls or an answer. If the model says nothing, the text is empty.
    """
    request = {
        "model": os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
        "input": conversation,
        "tools": tools,
        # OpenAI keeps no copy. So everything is sent each time, also the thoughts of the model, which are encrypted.
        "store": False,
    }
    try:
        response = client().responses.create(**request)
    except BadRequestError as error:
        if error.code != "invalid_prompt":
            raise
        logger.warning("OpenAI's filter refused this. Now and then it does so by mistake, so it gets a second try")
        response = client().responses.create(**request)
    if usage := response.usage:
        logger.info(
            f"the model read {usage.input_tokens} tokens ({usage.input_tokens_details.cached_tokens} from the cache) "
            f"and wrote {usage.output_tokens}"
        )
    # A call in an unfinished reply can have only half of its arguments.
    if response.status != "completed":
        raise RuntimeError(f"the reply of the model is {response.status}")
    output = [item.model_dump(exclude_none=True) for item in response.output]
    messages = [item["content"] for item in output if item["type"] == "message"] or [[]]
    # The last message is the answer. The model can write a remark before it.
    answer = "".join(part.get("text") or part.get("refusal", "") for part in messages[-1])
    return output, answer
