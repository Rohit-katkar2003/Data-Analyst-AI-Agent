from utils.insights import InsightBundle, ground_bundle, parse_insights


def test_parse_insights_handles_fences():
    text = """```json
    {
      "headline": "Classic Cars leads",
      "insights": [
        {"title": "Classic Cars leads", "what": "3,919,615.66", "why": "w",
         "impact": "i", "action": "a", "confidence": "high", "evidence": ["x"]}
      ],
      "caveats": []
    }
    ```"""
    bundle = parse_insights(text)
    assert bundle is not None
    assert bundle.headline == "Classic Cars leads"
    assert len(bundle.insights) == 1
    assert bundle.insights[0].confidence == "high"


def test_parse_insights_rejects_non_json():
    assert parse_insights("I think sales are up.") is None


def test_grounding_accepts_abbreviated_and_derived_numbers():
    facts = {
        "revenue": 3_919_615.66,
        "share": 39.07,
        "order_share": 34.25,
        "top2_sum": 5_822_766.50,
    }
    bundle = InsightBundle.model_validate(
        {
            "headline": "h",
            "insights": [
                {
                    "title": "Classic Cars leads with $3.92M",
                    "what": "39.1% of revenue, a 4.82 point gap over 34.25% order share.",
                    "why": "w",
                    "impact": "i",
                    "action": "a",
                    "confidence": "high",
                }
            ],
        }
    )
    grounded = ground_bundle(bundle, facts)
    assert grounded.insights[0].grounded is True
    assert grounded.insights[0].unsupported_numbers == []


def test_grounding_flags_hallucinated_numbers():
    facts = {"revenue": 3_919_615.66}
    bundle = InsightBundle.model_validate(
        {
            "headline": "h",
            "insights": [
                {
                    "title": "Revenue is 9,999,999",
                    "what": "w",
                    "why": "y",
                    "impact": "i",
                    "action": "a",
                }
            ],
        }
    )
    grounded = ground_bundle(bundle, facts)
    assert grounded.insights[0].grounded is False
    assert grounded.insights[0].unsupported_numbers
