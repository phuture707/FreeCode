"""Unit tests for localcode memory management, file tools, and tool-call parsing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import localcode.config as cfg_mod
from localcode.config import Config, canonical_model_key
from localcode.memory import ContextManager, PersistentMemory, truncate_tool_output
from localcode.model_manager import parse_fallback_tool_calls
from localcode.tools import ToolExecutor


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


if __name__ == "__main__":
    unittest.main()
