import re
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "sample_conversations" / "GenAI_SampleConversations"


def parse_expected(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    names: list[str] = []
    for line in text.splitlines():
        m = re.match(r"\|\s*\d+\s*\|\s*([^|]+)\|", line)
        if m:
            name = m.group(1).strip()
            if name.lower() != "name":
                names.append(name)
    seen: set[str] = set()
    final: list[str] = []
    for n in reversed(names):
        if n.lower() not in seen:
            final.insert(0, n)
            seen.add(n.lower())
    return final


def parse_turns(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    users = re.findall(r"\*\*User\*\*\s*\n+>\s*(.+?)(?=\n\*\*Agent\*\*|\n### Turn|\Z)", text, re.S)
    return [u.strip().replace("\n> ", "\n") for u in users]


def recall_at_k(expected: list[str], predicted: list[str], k: int = 10) -> float:
    if not expected:
        return 0.0
    exp = {e.lower() for e in expected}
    pred = [p.lower() for p in predicted[:k]]
    hit = sum(1 for e in exp if any(e in p or p in e for p in pred))
    return hit / len(exp)


def run(base_url: str) -> None:
    scores: list[float] = []
    with httpx.Client(base_url=base_url, timeout=30.0) as client:
        for md in sorted(SAMPLES.glob("C*.md")):
            users = parse_turns(md)
            expected = parse_expected(md)
            messages: list[dict[str, str]] = []
            final_recs: list[str] = []
            for user in users:
                messages.append({"role": "user", "content": user})
                resp = client.post("/chat", json={"messages": messages})
                resp.raise_for_status()
                data = resp.json()
                messages.append({"role": "assistant", "content": data["reply"]})
                if data.get("recommendations"):
                    final_recs = [r["name"] for r in data["recommendations"]]
            score = recall_at_k(expected, final_recs, 10)
            scores.append(score)
            print(f"{md.name}: recall@10={score:.2f} ({len(final_recs)} preds, {len(expected)} expected)")
    if scores:
        print(f"Mean recall@10: {sum(scores)/len(scores):.3f}")


if __name__ == "__main__":
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
    run(url)
