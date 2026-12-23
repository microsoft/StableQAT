"""Offline response parsing checks for the Anthropic SDK and HTTP adapters."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from anthropic.types import TextBlock, ToolUseBlock

from lm_eval.models.anthropic_llms import AnthropicChat, anthropic_chat


class AnthropicChatTests(unittest.TestCase):
    def test_sdk_response_content(self):
        text = TextBlock(type="text", text="answer")
        tool = ToolUseBlock(type="tool_use", id="tool_1", name="lookup", input={})
        for content, expected in [
            ([], ""),
            ([tool], ""),
            ([text], "answer"),
            ([SimpleNamespace(text="plain")], "plain"),
            ([tool, text], "answer"),
            ([text, tool, TextBlock(type="text", text=" two")], "answer two"),
        ]:
            with self.subTest(content=content):
                client = Mock()
                client.messages.create.return_value.content = content
                result = anthropic_chat(client, "model", "question", 10, 0, [])
                self.assertEqual(result, expected)
                client.messages.create.assert_called_once()

    def test_http_keeps_one_generation_per_response(self):
        model = AnthropicChat(model="model")
        tool = {"type": "tool_use", "id": "tool_1", "name": "lookup", "input": {}}
        first = {"type": "text", "text": "first"}
        last = {"type": "text", "text": " last"}
        outputs = [
            {"content": []},
            {"content": [{"text": "first"}]},
            {"content": [tool]},
            {"content": [first, tool, last]},
        ]
        self.assertEqual(model.parse_generations(outputs[0]), [""])
        self.assertEqual(
            model.parse_generations(outputs), ["", "first", "", "first last"]
        )
