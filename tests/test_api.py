def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_vague_query_no_recs(client):
    r = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "I need an assessment"}]},
    )
    body = r.json()
    assert body["recommendations"] == []
    assert body["end_of_conversation"] is False


def test_recommendation_urls_from_shl(client):
    r = client.post(
        "/chat",
        json={
            "messages": [
                {"role": "user", "content": "Hiring a mid-level Java developer with stakeholder skills"}
            ]
        },
    )
    for item in r.json()["recommendations"]:
        assert "shl.com/products/product-catalog/view/" in item["url"]
        assert item["test_type"]
