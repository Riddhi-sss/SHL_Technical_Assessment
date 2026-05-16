import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "shl_product_catalog.json"
DST = ROOT / "data" / "shl_product_catalog.json"


def repair(text: str) -> str:
    text = re.sub(
        r'"name":\s*"([^"]*)\n\s*([^"]*)"',
        lambda m: f'"name": "{m.group(1).strip()} {m.group(2).strip()}"',
        text,
    )
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)


if __name__ == "__main__":
    raw = SRC.read_text(encoding="utf-8", errors="replace")
    data = json.loads(repair(raw))
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    print(len(data), "items ->", DST)
