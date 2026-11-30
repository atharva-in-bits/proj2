"""A retry fills missing judge scores without changing the original answers or successful grades."""
import asyncio
import json
from types import SimpleNamespace

from phase6_benchmark import grade_phase


class Metric:
    def __init__(self, score):
        self.score = score
        self.calls = 0

    async def ascore(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(value=self.score)


def test_ragas_retries_only_missing_scores_and_clears_resolved_errors(tmp_path):
    path = tmp_path / "p5.json"
    row = {"id": "q", "answerable": True, "answer": "A [1]", "user_input": "Q", "contexts": ["A"],
           "reference": "A", "ragas": {"faithfulness": 0.75, "context_recall": float("nan")},
           "ragas_errors": {"context_recall": "old error"}}
    path.write_text(json.dumps({"phase": "p5", "ragas": {"judge_model": "test"}, "questions": [row]}))
    metrics = {"faithfulness": Metric(0), "context_recall": Metric(1), "answer_relevancy": Metric(float("nan"))}
    asyncio.run(grade_phase(path, metrics, "test", 1))
    first = json.loads(path.read_text())
    assert first["ragas"]["failed_scores"] == 1 and first["ragas"]["graded_rows"] == 0
    assert first["questions"][0]["ragas"]["answer_relevancy"] is None
    metrics["answer_relevancy"].score = 0.5
    asyncio.run(grade_phase(path, metrics, "test", 1))
    data = json.loads(path.read_text())
    assert data["ragas"]["graded_rows"] == 1 and data["ragas"]["failed_scores"] == 0
    assert data["questions"][0]["ragas"] == {"faithfulness": 0.75, "context_recall": 1, "answer_relevancy": 0.5}
    assert data["questions"][0]["answer"] == row["answer"]
    assert [metric.calls for metric in metrics.values()] == [0, 1, 2]
    assert "ragas_errors" not in data["questions"][0]
