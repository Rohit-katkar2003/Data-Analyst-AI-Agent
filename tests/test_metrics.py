from evals.metrics import (
    aggregate,
    extract_numbers,
    groundedness_score,
    keyword_recall,
    number_match,
    score_case,
    structure_score,
)


def test_extract_numbers_understands_magnitudes():
    assert 3_920_000 in extract_numbers("Classic Cars generated $3.92M in sales")
    assert 39.1 in extract_numbers("a 39.1% share")
    assert 5_822_766.5 in extract_numbers("$5,822,766.50 combined")


def test_number_match_accepts_abbreviated_answers():
    score, details = number_match(
        [{"value": 3_919_615.66, "tolerance": 0.01}],
        "Classic Cars generated $3.92M in sales.",
    )
    assert score == 1.0
    assert details[0]["matched"] is True


def test_number_match_flags_wrong_numbers():
    score, _ = number_match(
        [{"value": 3_919_615.66, "tolerance": 0.01}],
        "Classic Cars generated $1.20M in sales.",
    )
    assert score == 0.0


def test_keyword_recall():
    score, missing = keyword_recall(["Classic Cars", "PRODUCTLINE"], "Classic Cars leads PRODUCTLINE")
    assert score == 1.0
    assert missing == []
    score, missing = keyword_recall(["Classic Cars", "USA"], "Classic Cars leads")
    assert score == 0.5
    assert missing == ["USA"]


def test_structure_and_groundedness():
    insights = {
        "insights": [
            {
                "title": "t",
                "what": "w",
                "why": "y",
                "impact": "i",
                "action": "a",
                "grounded": True,
            },
            {"title": "t2", "what": "w2", "grounded": False},
        ]
    }
    assert structure_score(insights) == 0.5
    assert groundedness_score(insights) == 0.5


def test_score_case_and_aggregate():
    case = {
        "id": "demo",
        "query": "q",
        "expected_numbers": [{"value": 100, "tolerance": 0.01}],
        "expected_keywords": ["sales"],
    }
    result = {
        "agent_answer": "Total sales are 100.",
        "insights": {
            "headline": "h",
            "insights": [
                {
                    "title": "t",
                    "what": "w",
                    "why": "y",
                    "impact": "i",
                    "action": "a",
                    "grounded": True,
                }
            ],
        },
        "chart_count": 3,
        "tool_call_count": 1,
        "execution_time": 2.0,
    }
    row = score_case(case, result)
    assert row["number_match"] == 1.0
    assert row["keyword_recall"] == 1.0
    assert row["overall"] == 1.0
    summary = aggregate([row])
    assert summary["cases"] == 1
    assert summary["passed"] == 1
