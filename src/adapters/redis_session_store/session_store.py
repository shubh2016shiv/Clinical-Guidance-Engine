"""Save and load chat conversations in Redis.

Each conversation is a "session" with an ID you choose. Redis keeps two things
for it, each under its own name (a "key"):

    what                key                              example
    ------------------  -------------------------------  -----------------
    notes about chat    <prefix>:session:<id>            {"user": "alex"}
    the messages        <prefix>:history:<id>:messages   "Hello", "Hi!"

The notes are called ``metadata`` in the code.

Redis deletes a chat when nothing has been written to it for a while (the
"expiry time"), so abandoned chats do not pile up. Every write restarts that
countdown for the whole chat. Reading does not.

A chat uses the methods in this order:

    save_session      start a chat, or change its notes
    append_message    store what was said
    get_messages      read the conversation back
    get_session       read the notes
    delete_session    the user ends the chat

How each method is written:
    1. Define a small inner function that talks to Redis.
    2. Pass it to ``self._connection.run``, which handles retries and errors.

A "pipeline" inside those functions sends several commands together. Redis then
runs them all as one step, so a chat is never left half-saved.
"""

import json
import logging
from typing import Any

from .connection import RedisConnection
from .settings import RedisConfig

logger = logging.getLogger(__name__)


class SessionStore:
    """Save and load chats, so the rest of the app never deals with Redis keys.

    Create one when the app starts and share it between all users.
    """

    def __init__(self, connection: RedisConnection) -> None:
        self._connection = connection
        self._config: RedisConfig = connection.config

    # ------------------------------------------------------------------
    # Start a chat, or update its notes
    # ------------------------------------------------------------------

    async def save_session(self, session_id: str, metadata: dict[str, Any]) -> None:
        """Start a chat, or change some of its notes.

        Only the notes you pass are changed; the others stay. So you never need
        to read them all first just to change one.
        """
        session_key = self._session_key(session_id)
        client = self._connection.client

        async def save() -> None:
            # Redis stores only text, so turn each value into JSON text.
            # That way a number comes back as a number and a list as a list.
            fields = {name: json.dumps(value) for name, value in metadata.items()}
            async with client.pipeline(transaction=True) as pipe:
                pipe.hset(session_key, mapping=fields)  # write the notes
                for key in self._all_keys(session_id):
                    pipe.expire(key, self._config.session_ttl)  # restart the countdown
                await pipe.execute()

        await self._connection.run("save session", save)

    async def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Return the chat's notes, or ``None`` if there is no such chat."""
        key = self._session_key(session_id)
        client = self._connection.client

        async def read() -> dict[str, str]:
            return await client.hgetall(key)  # every field of the notes

        fields = await self._connection.run("get session", read)
        return _from_json_fields(fields) if fields else None

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    async def append_message(self, session_id: str, message: dict[str, Any]) -> None:
        """Add one message to the chat.

        Only the newest ``max_messages`` are kept. Without a limit, a long chat
        would keep using more memory and make every request to the model bigger.
        """
        messages_key = self._messages_key(session_id)
        client = self._connection.client

        async def add() -> None:
            text = json.dumps(message)
            async with client.pipeline(transaction=True) as pipe:
                pipe.lpush(messages_key, text)  # put it at the front of the list
                pipe.ltrim(messages_key, 0, self._config.max_messages - 1)  # drop the oldest
                for key in self._all_keys(session_id):
                    pipe.expire(key, self._config.session_ttl)  # restart the countdown
                await pipe.execute()

        await self._connection.run("append message", add)

    async def get_messages(self, session_id: str) -> list[dict[str, Any]]:
        """Return the chat's messages, oldest first. Empty if there are none."""
        key = self._messages_key(session_id)
        client = self._connection.client

        async def read() -> list[dict[str, Any]]:
            newest_first = await client.lrange(key, 0, -1)  # 0 to -1 means all of them
            # Reverse them, because a chat is read from the oldest message down.
            return [json.loads(text) for text in reversed(newest_first)]

        return await self._connection.run("get messages", read)

    # ------------------------------------------------------------------
    # End a chat
    # ------------------------------------------------------------------

    async def delete_session(self, session_id: str) -> bool:
        """Delete everything about a chat. Returns ``False`` if nothing was there.

        A chat may contain health information, so delete it as soon as the user
        ends it instead of waiting for it to expire.
        """
        client = self._connection.client

        async def delete() -> int:
            return await client.delete(*self._all_keys(session_id))

        deleted = await self._connection.run("delete session", delete)
        logger.info("Deleted session %s (%d keys)", session_id, deleted)
        return deleted > 0

    # ------------------------------------------------------------------
    # Key names, written once so they cannot differ
    # ------------------------------------------------------------------

    def _session_key(self, session_id: str) -> str:
        return f"{self._config.key_prefix}:session:{session_id}"

    def _messages_key(self, session_id: str) -> str:
        return f"{self._config.key_prefix}:history:{session_id}:messages"

    def _all_keys(self, session_id: str) -> list[str]:
        return [self._session_key(session_id), self._messages_key(session_id)]


def _from_json_fields(fields: dict[str, str]) -> dict[str, Any]:
    """Turn the stored JSON text back into Python values."""
    values: dict[str, Any] = {}
    for name, text in fields.items():
        try:
            values[name] = json.loads(text)
        except json.JSONDecodeError:
            # Written by hand or by other code: keep the text, so one odd
            # value does not make the whole chat unreadable.
            values[name] = text
    return values
