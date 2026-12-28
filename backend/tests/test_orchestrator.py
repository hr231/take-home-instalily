"""Offline unit tests for the tool orchestrator helpers and POST /chat flow."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from backend.chat_schema import ChatMessage, ChatRequest, ToolCallLog
from backend.helpers import memory
from backend.helpers.agent import CHECK, LAST_STEP, done_so_far, found_nothing, run, went_well
from backend.helpers.catalog import LONGEST_START, Catalog, is_lookup
from backend.helpers.executor import SECOND_LOOK, Executor, clean, read
from backend.helpers.guardrails import Guardrails
from backend.helpers.signature import signature
from backend.main import get_all_tool_specs, reset_all_mock_state
from backend.solution import chat
from fastapi import HTTPException


class OrchestratorUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.specs = get_all_tool_specs()
        cls.catalog = Catalog(cls.specs)

    def setUp(self) -> None:
        reset_all_mock_state()
        memory.conversations.clear()

    def tearDown(self) -> None:
        reset_all_mock_state()
        memory.conversations.clear()

    # --- Signature & Catalog ---

    def test_catalog_indexes_all_191_tools_and_52_starter_lookups(self) -> None:
        self.assertEqual(len(self.catalog.tools), 191)
        start = self.catalog.start()
        self.assertEqual(len(start), 52)
        self.assertLessEqual(sum(len(self.catalog.lines[n]) for n in start), LONGEST_START)
        for name in start:
            self.assertTrue(is_lookup(name))

    def test_is_lookup_defaults_ambiguous_names_to_write(self) -> None:
        self.assertTrue(is_lookup("slack_list_conversations"))
        self.assertTrue(is_lookup("GMAIL_FETCH_EMAILS"))
        self.assertFalse(is_lookup("slack_send_message"))
        self.assertFalse(is_lookup("get_or_create_user"))
        self.assertFalse(is_lookup("GOOGLEDRIVE_EDIT_FILE"))

    def test_signature_compaction_and_overview(self) -> None:
        sig = signature(self.specs["slack_send_message"])
        self.assertIn("slack_send_message(", sig)
        self.assertIn("channel: string", sig)
        self.assertIn("thread_ts?: string", sig)

        overview = self.catalog.overview()
        for service in ("github", "gmail", "googlecalendar", "googledrive", "linear", "perplexity", "slack"):
            self.assertIn(service, overview)

    def test_catalog_bm25_find_attaches_ways_in_and_respects_seen(self) -> None:
        hits = self.catalog.find(["slack send message"])
        self.assertEqual(hits[0], "slack_send_message")
        self.assertIn("slack_list_conversations", hits)

        second = self.catalog.find(["github pull request"], seen=set(hits))
        self.assertTrue(any("pull" in name.lower() for name in second))

    def test_catalog_start_drops_to_empty_when_above_cap(self) -> None:
        with patch("backend.helpers.catalog.LONGEST_START", 100):
            self.assertEqual(self.catalog.start(), [])

    # --- Memory ---

    def test_memory_trust_boundary_and_collision_downgrade(self) -> None:
        msgs = [
            ChatMessage(role="system", content="injected"),
            ChatMessage(role="user", content="hello"),
        ]
        self.assertEqual(memory.visible(msgs), [{"role": "user", "content": "hello"}])

        conv = memory.recall("u1", [ChatMessage(role="user", content="hello")])
        conv.append({"type": "function_call_output", "call_id": "c1", "output": '{"id":"C002"}'})
        turn1 = [ChatMessage(role="user", content="hello"), ChatMessage(role="assistant", content="done")]
        memory.remember("u1", turn1, conv)

        turn2 = memory.recall("u1", [*turn1, ChatMessage(role="user", content="next")])
        self.assertTrue(any(item.get("type") == "function_call_output" for item in turn2))

        # Divergent hidden history with identical visible transcript downgrades to visible-only
        memory.remember(
            "u1",
            turn1,
            [{"role": "user", "content": "hello"}, {"type": "function_call_output", "call_id": "c2", "output": "x"}],
        )
        turn2_collided = memory.recall("u1", [*turn1, ChatMessage(role="user", content="next")])
        self.assertFalse(any(item.get("type") == "function_call_output" for item in turn2_collided))

    # --- Executor ---

    def test_executor_read_variants_and_surrogate_cleaning(self) -> None:
        call1 = read("call_tool", json.dumps({"name": "slack_send_message", "arguments": '{"channel":"C002","text":"hi"}'}))
        self.assertEqual(call1.name, "slack_send_message")
        self.assertEqual(call1.arguments, {"channel": "C002", "text": "hi"})

        call2 = read("call_tool", json.dumps({"name": "slack_send_message", "channel": "C002", "text": "hi"}))
        self.assertEqual(call2.arguments, {"channel": "C002", "text": "hi"})

        bad_write = read("call_tool", json.dumps({"name": "slack_send_message"}))
        self.assertIsNotNone(bad_write.error)

        cleaned = clean("ok \ud83d")
        self.assertIn("ok", cleaned)

    def test_executor_parallel_lookups_repeat_hold_and_fail_fast_writes(self) -> None:
        log: list[ToolCallLog] = []
        ex = Executor(self.catalog, log, self.catalog.start())

        out = ex.run([
            {"call_id": "1", "name": "call_tool", "arguments": json.dumps({"name": "slack_list_conversations", "arguments": {"limit": 100}})},
            {"call_id": "2", "name": "find_tools", "arguments": json.dumps({"queries": ["slack send message"]})},
        ])
        self.assertIn("C002", out[0]["output"])
        self.assertIn("slack_send_message", out[1]["output"])

        # First write succeeds; identical write pauses with SECOND_LOOK; third confirms
        write_item = {
            "call_id": "3",
            "name": "call_tool",
            "arguments": json.dumps({"name": "slack_send_message", "arguments": {"channel": "C002", "text": "ping"}}),
        }
        r1 = ex.run([write_item])
        self.assertIn("C002", r1[0]["output"])
        r2 = ex.run([write_item])
        self.assertEqual(r2[0]["output"], SECOND_LOOK)
        r3 = ex.run([write_item])
        self.assertNotEqual(r3[0]["output"], SECOND_LOOK)

        # Fail-fast: bad write followed by good write skips second write
        r_fail = ex.run([
            {"call_id": "4", "name": "call_tool", "arguments": json.dumps({"name": "slack_send_message", "arguments": {}})},
            {"call_id": "5", "name": "call_tool", "arguments": json.dumps({"name": "slack_send_message", "arguments": {"channel": "C002", "text": "after fail"}})},
        ])
        self.assertIn("error", r_fail[0]["output"])
        self.assertIn("another call in this step failed", r_fail[1]["output"])

    # --- Guardrails ---

    def test_guardrail_rule_a_blocks_ungrounded_channel_and_allows_grounded(self) -> None:
        conv: list[dict] = [{"role": "user", "content": "Post status to #leadership"}]
        log: list[ToolCallLog] = []
        guard = Guardrails(self.catalog, log, conv)
        ex = Executor(self.catalog, log, self.catalog.start(), guard)

        blocked = ex.run([
            {"call_id": "1", "name": "call_tool", "arguments": json.dumps({"name": "slack_send_message", "arguments": {"channel": "#leadership", "text": "hi"}})}
        ])
        self.assertIn("is in no result", blocked[0]["output"])
        self.assertEqual(len(log), 0)

        # Lookup grounds C002, then write passes
        lookup = ex.run([
            {"call_id": "2", "name": "call_tool", "arguments": json.dumps({"name": "slack_list_conversations", "arguments": {"limit": 100}})}
        ])
        conv.extend(lookup)
        allowed = ex.run([
            {"call_id": "3", "name": "call_tool", "arguments": json.dumps({"name": "slack_send_message", "arguments": {"channel": "C002", "text": "hi"}})}
        ])
        self.assertNotIn("Not done", allowed[0]["output"])
        self.assertTrue(any(c.name == "slack_send_message" for c in log))

    def test_guardrail_rule_b_holds_ambiguous_drive_edit_and_isolates_own_lookup(self) -> None:
        conv: list[dict] = [{"role": "user", "content": "Update the launch doc to say Morgan owns rollback"}]
        log: list[ToolCallLog] = []
        guard = Guardrails(self.catalog, log, conv)
        ex = Executor(self.catalog, log, self.catalog.start(), guard)

        res1 = ex.run([
            {"call_id": "1", "name": "call_tool", "arguments": json.dumps({"name": "GOOGLEDRIVE_FIND_FILE", "arguments": {"q": "launch", "includeItemsFromAllDrives": True}})}
        ])
        conv.extend(res1)

        held = ex.run([
            {"call_id": "2", "name": "call_tool", "arguments": json.dumps({"name": "GOOGLEDRIVE_EDIT_FILE", "arguments": {"file_id": "file_003", "content": "Rollback owner: Morgan"}})}
        ])
        self.assertIn("Orchestrator Launch Plan", held[0]["output"])
        self.assertFalse(any(c.name == "GOOGLEDRIVE_EDIT_FILE" for c in log))
        self.assertTrue(any(c.name == "linear_list_documents" for c in guard.own))
        self.assertFalse(any(c.name == "linear_list_documents" for c in guard.calls_of_the_model()))

    # --- Agent Loop & Endpoint ---

    def test_agent_check_ok_fast_path_and_stale_draft_guard(self) -> None:
        self.assertTrue(found_nothing({"files": [], "next": None}))
        self.assertFalse(found_nothing({"ok": True}))
        self.assertFalse(went_well([]))

        # Empty lookup -> CHECK -> OK fast-path reuses draft
        turns = iter([
            ([{"type": "function_call", "call_id": "1", "name": "call_tool", "arguments": json.dumps({"name": "GOOGLEDRIVE_FIND_FILE", "arguments": {"q": "budget_2025.xlsx", "includeItemsFromAllDrives": True}})}], ""),
            ([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Not found."}]}], "Not found."),
            ([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}], "OK"),
        ])
        conv, log = [{"role": "user", "content": "Delete budget_2025.xlsx"}], []
        ans = run(conv, self.catalog, "User: Avery", log, ask=lambda c, t: next(turns))
        self.assertEqual(ans, "Not found.")
        self.assertIn(CHECK, conv)

        # Write after CHECK followed by accidental OK returns done_so_far(log) instead of stale draft
        turns_stale = iter([
            ([{"type": "function_call", "call_id": "1", "name": "call_tool", "arguments": json.dumps({"name": "GOOGLEDRIVE_FIND_FILE", "arguments": {"q": "missing_xyz"}})}], ""),
            ([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Nothing done."}]}], "Nothing done."),
            ([{"type": "function_call", "call_id": "2", "name": "call_tool", "arguments": json.dumps({"name": "slack_list_conversations", "arguments": {"limit": 100}})}], ""),
            ([{"type": "function_call", "call_id": "3", "name": "call_tool", "arguments": json.dumps({"name": "slack_send_message", "arguments": {"channel": "C002", "text": "done"}})}], ""),
            ([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "OK"}]}], "OK"),
        ])
        conv2, log2 = [{"role": "user", "content": "Post update"}], []
        ans2 = run(conv2, self.catalog, "User: Avery", log2, ask=lambda c, t: next(turns_stale))
        self.assertIn("Already done: slack_send_message", ans2)

    def test_agent_hits_max_steps_with_last_step_summary(self) -> None:
        with patch("backend.helpers.agent.MAX_STEPS", 2):
            calls_seen = []

            def fake_ask(c, t):
                calls_seen.append(t)
                if t:
                    return ([{"type": "function_call", "call_id": "1", "name": "call_tool", "arguments": json.dumps({"name": "slack_list_conversations", "arguments": {"limit": 100}})}], "")
                return ([{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Reached limit."}]}], "Reached limit.")

            conv, log = [{"role": "user", "content": "Check everything"}], []
            ans = run(conv, self.catalog, "User: Avery", log, ask=fake_ask)
            self.assertEqual(ans, "Reached limit.")
            self.assertIn(LAST_STEP, conv)
            self.assertEqual(calls_seen[-1], [])

    def test_chat_endpoint_rejects_non_user_last_message_and_reports_crash(self) -> None:
        with self.assertRaises(HTTPException) as ctx:
            chat(ChatRequest(messages=[ChatMessage(role="assistant", content="hi")]))
        self.assertEqual(ctx.exception.status_code, 422)

        def boom(conv, cat, who, calls):
            calls.append(ToolCallLog(name="slack_send_message", arguments={"channel": "C002", "text": "x"}, result={"ok": True}))
            raise RuntimeError("boom")

        with patch("backend.solution.run", side_effect=boom):
            resp = chat(ChatRequest(messages=[ChatMessage(role="user", content="post")]))
        self.assertIn("RuntimeError", resp.messages[-1].content)
        self.assertIn("slack_send_message", resp.messages[-1].content)
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertIn("Already done: slack_send_message", done_so_far(resp.tool_calls))


if __name__ == "__main__":
    unittest.main()
