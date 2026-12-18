"""Simple unit tests for FastAPI app, Augmented LLM, and all 5 workflows."""

import unittest
from fastapi.testclient import TestClient
from main import app


class TestSimpleWorkflows(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_home_and_info(self) -> None:
        self.assertEqual(self.client.get("/").status_code, 200)
        info = self.client.get("/api/info")
        self.assertEqual(info.status_code, 200)
        self.assertEqual(info.json()["status"], "ok")

    def test_all_six_workflows(self) -> None:
        cases = [
            ("prompt_chaining", "Build a student attendance tracker"),
            ("routing", "Debug a Python API error"),
            ("parallelization", "Evaluate cloud hosting options"),
            ("orchestrator_workers", "Build a library book lending app"),
            ("evaluator_optimizer", "Explain REST APIs clearly"),
            ("augmented_llm", "How does prompt chaining work?"),
        ]
        for wf, prompt in cases:
            resp = self.client.post("/api/run", json={"workflow": wf, "prompt": prompt})
            self.assertEqual(resp.status_code, 200, msg=f"Failed on {wf}")
            body = resp.json()
            self.assertEqual(body["workflow"], wf)
            self.assertGreater(len(body["steps"]), 0)
            self.assertTrue(body["final_answer"])


if __name__ == "__main__":
    unittest.main()
