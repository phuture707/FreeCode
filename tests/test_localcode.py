"""Unit tests for localcode memory management, file tools, and tool-call parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import localcode.config as cfg_mod
from localcode.agent import LocalAgent, _looks_like_tool_failure
from localcode.config import Config, canonical_model_key
from localcode.memory import ContextManager, PersistentMemory, truncate_tool_output
from localcode.model_manager import ChatResponse, GenerationCancelled, ModelManager, parse_fallback_tool_calls
from localcode.repomap import brief_summary_line, get_or_refresh_project_brief
from localcode.tools import ToolExecutor
from localcode.updater import apply_update, get_app_repo_dir


class TestLocalCode(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmp.name)
        self.cfg = Config(auto_approve=True, ctx_size=500, compact_threshold=0.5, keep_recent_turns=1)
        self.mem = PersistentMemory(self.ws)
        self.tools = ToolExecutor(self.ws, self.cfg, self.mem)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_file_tools_write_read_edit_grep_find(self) -> None:
        res_w = self.tools.execute("write_file", {"path": "src/hello.py", "content": "def greet():\n    return 'hi'\n"})
        self.assertIn("Wrote", res_w)

        res_r = self.tools.execute("read_file", {"path": "src/hello.py", "start_line": 1, "end_line": 10})
        self.assertIn("1: def greet():", res_r)
        self.assertIn("2:     return 'hi'", res_r)

        res_e = self.tools.execute(
            "edit_file",
            {"path": "src/hello.py", "old_text": "return 'hi'", "new_text": "return 'hello'"},
        )
        self.assertIn("successfully", res_e)

        res_g = self.tools.execute("grep_search", {"pattern": "hello", "path": "src"})
        self.assertIn("hello.py:2:", res_g)

        res_f = self.tools.execute("find_files", {"pattern": "*.py"})
        self.assertIn("hello.py", res_f)

        res_l = self.tools.execute("list_dir", {"path": "."})
        self.assertIn("src/", res_l)

    def test_edit_file_errors_on_missing_or_duplicate(self) -> None:
        self.tools.execute("write_file", {"path": "dup.txt", "content": "abc\nabc\n"})
        res_dup = self.tools.execute("edit_file", {"path": "dup.txt", "old_text": "abc", "new_text": "xyz"})
        self.assertIn("matched 2 times", res_dup)

        res_miss = self.tools.execute("edit_file", {"path": "dup.txt", "old_text": "nope", "new_text": "xyz"})
        self.assertIn("not found", res_miss)

    def test_persistent_memory(self) -> None:
        self.tools.execute("memory_write", {"note": "Always run pytest after edits", "scope": "project"})
        read_back = self.tools.execute("memory_read", {"scope": "project"})
        self.assertIn("Always run pytest after edits", read_back)
        self.assertIn("Persistent Memory", self.mem.format_for_system_prompt())

    def test_context_compaction(self) -> None:
        cm = ContextManager(self.cfg)
        messages = [{"role": "system", "content": "You are helpful."}]
        for i in range(6):
            messages.append({"role": "user", "content": f"Turn {i}: " + ("word " * 40)})
            messages.append({"role": "assistant", "content": f"Reply {i}: " + ("answer " * 40)})

        res = cm.maybe_compact(messages, model_manager=None, force=False)
        self.assertTrue(res.compacted)
        self.assertLess(res.after_tokens, res.before_tokens)
        self.assertEqual(messages[0]["role"], "system")
        self.assertIn("<compacted_context>", messages[1]["content"])
        # Last user turn preserved
        self.assertIn("Turn 5:", messages[-2]["content"])

    def test_truncate_tool_output(self) -> None:
        big = "A" * 500
        out = truncate_tool_output(big, max_chars=200)
        self.assertIn("truncated 300 characters", out)

    def test_fallback_tool_call_parser(self) -> None:
        raw = 'Let me check.\n<tool_call>{"name": "read_file", "arguments": {"path": "a.txt"}}</tool_call>'
        cleaned, calls = parse_fallback_tool_calls(raw)
        self.assertEqual(cleaned, "Let me check.")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "read_file")

    def test_intra_turn_tool_output_trimming(self) -> None:
        cm = ContextManager(Config(ctx_size=1200, max_tokens=200, compact_threshold=0.5))
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "inspect files"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "name": "read_file", "content": "X" * 3000},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "2", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "2", "name": "read_file", "content": "Y" * 300},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "3", "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "3", "name": "read_file", "content": "Z" * 300},
        ]
        res = cm.maybe_compact(messages, model_manager=None, force=False)
        self.assertTrue(res.compacted)
        self.assertIn("Earlier read_file output trimmed", messages[3]["content"])

    def test_per_model_config_store_switch_and_reset(self) -> None:
        self.assertEqual(canonical_model_key(r"C:\models\Qwen3.8-27B.gguf"), "Qwen3.8-27B.gguf")
        self.assertEqual(canonical_model_key("qwen2.5-coder:7b"), "qwen2.5-coder:7b")

        fake_global_dir = self.ws / "global_cfg"
        fake_global_path = fake_global_dir / "config.json"
        with mock.patch.object(cfg_mod, "GLOBAL_DIR", fake_global_dir), mock.patch.object(
            cfg_mod, "GLOBAL_CONFIG_PATH", fake_global_path
        ):
            cfg = Config(gguf_path=r"C:\models\ModelA.gguf", ctx_size=16384, temperature=0.2)
            ok, _ = cfg.set_model_setting("ModelA.gguf", "ctx_size", "32768")
            self.assertTrue(ok)
            ok, _ = cfg.set_model_setting("ModelA.gguf", "temperature", "0.6")
            self.assertTrue(ok)
            ok, _ = cfg.set_model_setting("ModelB.gguf", "ctx_size", "8192")
            self.assertTrue(ok)

            # Reload from disk and verify isolation between ModelA and ModelB
            reloaded = Config.load(self.ws)
            reloaded.apply_model_settings("ModelA.gguf")
            self.assertEqual(reloaded.ctx_size, 32768)
            self.assertEqual(reloaded.temperature, 0.6)

            reloaded.apply_model_settings("ModelB.gguf")
            self.assertEqual(reloaded.ctx_size, 8192)
            self.assertEqual(reloaded.temperature, 0.2)

            ok, _ = reloaded.reset_model_settings("ModelA.gguf", "temperature")
            self.assertTrue(ok)
            reloaded.apply_model_settings("ModelA.gguf")
            self.assertEqual(reloaded.ctx_size, 32768)
            self.assertEqual(reloaded.temperature, 0.2)

    def test_looks_like_tool_failure(self) -> None:
        self.assertTrue(_looks_like_tool_failure("Error reading file: not found"))
        self.assertTrue(_looks_like_tool_failure("Exit code: 1\nboom"))
        self.assertTrue(_looks_like_tool_failure("Output (timed out after 120s)"))
        self.assertFalse(_looks_like_tool_failure("Exit code: 0\nok"))
        self.assertFalse(_looks_like_tool_failure("Wrote 12 lines to foo.py"))

    def test_agent_invalid_json_args_returns_error_without_executing(self) -> None:
        mm = mock.MagicMock()
        mm.chat_completion.side_effect = [
            ChatResponse(
                content="",
                tool_calls=[
                    {"id": "c1", "function": {"name": "write_file", "arguments": '{"path": "a.py", "content": "x'}}
                ],
            ),
            ChatResponse(content="Fixed and done."),
            ChatResponse(content="Verified invalid JSON was rejected without executing."),
        ]
        agent = LocalAgent(self.ws, Config(auto_approve=True, ctx_size=4096), mm, mock.MagicMock())
        agent.tools.execute = mock.MagicMock(side_effect=AssertionError("should not execute on invalid JSON"))
        out = agent.run_turn("write a.py")
        self.assertEqual(out, "Verified invalid JSON was rejected without executing.")
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("invalid JSON arguments", tool_msgs[0]["content"])

    def test_agent_nudges_on_empty_and_failed_stop(self) -> None:
        mm = mock.MagicMock()
        mm.chat_completion.side_effect = [
            ChatResponse(
                content="",
                tool_calls=[{"id": "c1", "function": {"name": "read_file", "arguments": '{"path": "missing.txt"}'}}],
            ),
            ChatResponse(content=""),
            ChatResponse(content="Sorry, that file doesn't exist."),
            ChatResponse(content="Checked the workspace and summarized what is actually here."),
        ]
        agent = LocalAgent(self.ws, Config(auto_approve=True, ctx_size=4096), mm, mock.MagicMock())
        out = agent.run_turn("read missing.txt")
        self.assertEqual(out, "Checked the workspace and summarized what is actually here.")
        self.assertEqual(mm.chat_completion.call_count, 4)

    def test_updater_helpers(self) -> None:
        self.assertTrue((get_app_repo_dir() / "localcode" / "updater.py").exists())
        ok, msg = apply_update(self.ws)
        self.assertFalse(ok)
        self.assertIn("not a git repo", msg)

    def test_agent_max_steps_reports_visible_message(self) -> None:
        mm = mock.MagicMock()
        mm.chat_completion.side_effect = [
            ChatResponse(
                content="",
                tool_calls=[{"id": f"c{i}", "function": {"name": "list_dir", "arguments": '{"path": "."}'}}],
            )
            for i in range(2)
        ]
        agent = LocalAgent(self.ws, Config(auto_approve=True, ctx_size=4096, max_agent_steps=2), mm, mock.MagicMock())
        out = agent.run_turn("keep listing")
        self.assertIn("reached max agent steps (2)", out)

    def test_agent_detects_alternating_tool_cycle(self) -> None:
        mm = mock.MagicMock()
        responses = []
        for i in range(10):
            target = "a.txt" if i % 2 == 0 else "b.txt"
            responses.append(
                ChatResponse(
                    content="",
                    tool_calls=[
                        {"id": f"c{i}", "function": {"name": "read_file", "arguments": f'{{"path": "{target}"}}'}}
                    ],
                )
            )
        mm.chat_completion.side_effect = responses
        agent = LocalAgent(self.ws, Config(auto_approve=True, ctx_size=4096, max_agent_steps=10), mm, mock.MagicMock())
        out = agent.run_turn("check files")
        self.assertIn("repeating tool-call loop", out)

    def test_project_brief_auto_caches_and_refreshes(self) -> None:
        (self.ws / "Cargo.toml").write_text(
            '[package]\nname = "demo_game"\n[dependencies]\nbevy = "0.16"\n', encoding="utf-8"
        )
        src = self.ws / "src"
        src.mkdir()
        (src / "main.rs").write_text("pub struct AppState {}\npub fn main() {}\n", encoding="utf-8")
        (self.ws / "AGENTS.md").write_text("Run cargo check before done.", encoding="utf-8")

        brief = get_or_refresh_project_brief(self.ws)
        self.assertIn("Rust/Cargo (demo_game)", brief)
        self.assertIn("bevy 0.16", brief)
        self.assertIn("Run cargo check before done.", brief)
        self.assertIn("src/main.rs: struct AppState, fn main", brief)
        self.assertTrue((self.ws / ".localcode" / "project_brief.md").is_file())
        self.assertIn("demo_game", brief_summary_line(brief))

        # Adding a new file invalidates the fingerprint and auto-refreshes
        (src / "player.rs").write_text("pub fn move_player() {}\n", encoding="utf-8")
        refreshed = get_or_refresh_project_brief(self.ws)
        self.assertIn("src/player.rs: fn move_player", refreshed)

    def test_edit_file_normalized_and_closest_match(self) -> None:
        self.tools.execute(
            "write_file",
            {"path": "sample.py", "content": "def calc():\n    x = 1   \n    y = 2\n    return x + y\n"},
        )
        # 1) Line-number prefixes copied from read_file
        res1 = self.tools.execute(
            "edit_file",
            {"path": "sample.py", "old_text": "2:     x = 1\n3:     y = 2", "new_text": "2:     x = 10\n3:     y = 2"},
        )
        self.assertIn("successfully", res1)
        self.assertIn("stripped line-number prefixes", res1)

        # 2) Indent-flexible match
        res2 = self.tools.execute(
            "edit_file",
            {"path": "sample.py", "old_text": "x = 10\ny = 2", "new_text": "x = 20\ny = 3"},
        )
        self.assertIn("successfully", res2)
        self.assertIn("adjusted indentation", res2)
        content = (self.ws / "sample.py").read_text(encoding="utf-8")
        self.assertIn("    x = 20\n    y = 3", content)

        # 3) Missing block returns closest-match lines with line numbers
        res3 = self.tools.execute(
            "edit_file",
            {"path": "sample.py", "old_text": "    x = 999\n    y = 3\n    return x + y", "new_text": "    return 0"},
        )
        self.assertIn("Closest match is lines", res3)
        self.assertIn("2:", res3)

    def test_agent_stops_on_repeated_edit_failures_same_file(self) -> None:
        (self.ws / "app.py").write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
        mm = mock.MagicMock()
        mm.chat_completion.side_effect = [
            ChatResponse(
                content="",
                tool_calls=[
                    {
                        "id": f"c{i}",
                        "function": {
                            "name": "edit_file",
                            "arguments": f'{{"path": "app.py", "old_text": "wrong_{i}", "new_text": "ok"}}',
                        },
                    }
                ],
            )
            for i in range(6)
        ]
        agent = LocalAgent(self.ws, Config(auto_approve=True, ctx_size=4096, max_agent_steps=10), mm, mock.MagicMock())
        out = agent.run_turn("fix app.py")
        self.assertIn("failed 4 times on `app.py`", out)

    def test_agent_interrupt_and_steer(self) -> None:
        mm = mock.MagicMock()
        agent = LocalAgent(self.ws, Config(auto_approve=True, ctx_size=4096, max_agent_steps=5), mm, mock.MagicMock())

        def fake_chat(messages, **_kwargs):
            if mm.chat_completion.call_count == 1:
                agent.interrupt_with_note("Stop editing A and check B instead")
                raise GenerationCancelled("Stopped by user.")
            return ChatResponse(content="Switched to B as requested.")

        mm.chat_completion.side_effect = fake_chat
        out = agent.run_turn("edit A")
        self.assertEqual(out, "Switched to B as requested.")
        self.assertTrue(
            any("URGENT USER INTERRUPT" in str(m.get("content", "")) for m in agent.messages)
        )

    def test_prepare_messages_alternates_after_tool_before_user(self) -> None:
        msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "do task"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "list_dir", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "list_dir", "content": "a.py"},
            {"role": "user", "content": "[URGENT USER INTERRUPT] ok?"},
            {"role": "user", "content": "and check b.py"},
        ]
        out = ModelManager._prepare_messages(msgs, fallback_tools=None)
        roles = [m["role"] for m in out]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant", "user"])
        self.assertIn("ok?", out[-1]["content"])
        self.assertIn("and check b.py", out[-1]["content"])


if __name__ == "__main__":
    unittest.main()
