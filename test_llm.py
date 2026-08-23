import os
import unittest
from llm import GeminiLLM, AnthropicLLM, MockLLM, get_llm_client, reset_llm_client
from utils import parse_json_list, parse_json_object


class TestLLM(unittest.TestCase):
    def setUp(self):
        reset_llm_client()
        self.orig_env = dict(os.environ)

    def tearDown(self):
        reset_llm_client()
        os.environ.clear()
        os.environ.update(self.orig_env)

    def test_mock_llm(self):
        os.environ.pop("GEMINI_API_KEY", None)
        os.environ.pop("GOOGLE_API_KEY", None)
        os.environ.pop("ANTHROPIC_API_KEY", None)
        os.environ.pop("LLM_PROVIDER", None)

        client = get_llm_client()
        self.assertIsInstance(client, MockLLM)

    def test_gemini_llm_selection(self):
        os.environ["GEMINI_API_KEY"] = "fake_gemini_key"
        os.environ["LLM_PROVIDER"] = "gemini"

        client = get_llm_client()
        self.assertIsInstance(client, GeminiLLM)
        self.assertEqual(client.model, "gemini-3.6-flash")

    def test_groq_llm_selection(self):
        from llm import GroqLLM
        os.environ["GROQ_API_KEY"] = "fake_groq_key"
        os.environ["LLM_PROVIDER"] = "groq"

        client = get_llm_client()
        self.assertIsInstance(client, GroqLLM)
        self.assertEqual(client.model, "groq/compound-mini")

    def test_openai_llm_selection(self):
        from llm import OpenAILLM
        os.environ["OPENAI_API_KEY"] = "fake_openai_key"
        os.environ["LLM_PROVIDER"] = "openai"

        client = get_llm_client()
        self.assertIsInstance(client, OpenAILLM)
        self.assertEqual(client.model, "gpt-4o-mini")


    def test_json_parsing_utils(self):
        # Markdown fence parsing
        text1 = "```json\n[\"q1\", \"q2\"]\n```"
        self.assertEqual(parse_json_list(text1), ["q1", "q2"])

        # Embedded JSON parsing with text around
        text2 = "Here is the result:\n```json\n{\"claim\": \"test\", \"source\": \"src\"}\n```\nHope this helps!"
        self.assertEqual(parse_json_object(text2), {"claim": "test", "source": "src"})


    def test_graph_end_to_end(self):
        from graph import build_graph
        from search import reset_search_client
        os.environ["LLM_PROVIDER"] = "mock"
        reset_llm_client()
        reset_search_client()

        app = build_graph()
        initial_state = {
            "original_question": "Test question for fact checking",
            "sub_questions": [],
            "findings": [],
            "critic_flags": [],
            "revision_count": 0,
            "max_revisions": 2,
            "final_report": None,
        }
        final_state = app.invoke(initial_state)

        self.assertIsNotNone(final_state.get("final_report"))
        self.assertGreater(len(final_state.get("sub_questions", [])), 0)
        self.assertGreater(len(final_state.get("findings", [])), 0)
        self.assertGreaterEqual(final_state.get("revision_count", 0), 1)


if __name__ == "__main__":
    unittest.main()

