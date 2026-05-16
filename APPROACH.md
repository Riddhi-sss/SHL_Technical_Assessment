# Approach (SHL AI intern take-home)

## What I built

A stateless FastAPI service: full message history in, next assistant turn out. Recommendations only come from the provided JSON catalog (Individual Test Solutions; I filter out pre-packaged Job Solutions where the name is clearly a bundle).

Stack: Python, FastAPI, BM25 retrieval over product text, plus a rule layer for the obvious flows I saw in the 10 sample conversations. Optional Groq call if `GROQ_API_KEY` is set — otherwise it runs fine without an LLM.

## Catalog

Downloaded `shl_product_catalog.json` from the link in the brief. The scrape has a few broken rows (newline inside a product name); `scripts/fix_catalog.py` patches that before load. Each item maps `keys` → `test_type` letters in a fixed order so the API matches their examples (`K`, `P`, `A,S`, etc.).

## Retrieval

I tried going straight to an LLM first — it invented product names that sounded plausible. So retrieval comes first: BM25 on name + description + keys + job levels. The agent then picks from that list (or from a small set of hand-tuned bundles for cases like contact-centre English US, OPQ leadership selection, Java backend senior IC).

I skipped sentence-transformers for deployment: cold start on Render free tier mattered more than squeezing another point of recall.

## Agent behaviour

Rough flow per turn:

1. Latest user message only for “is this vague?” / compare / confirm — using the whole thread here kept re-triggering clarification forever.
2. Off-topic / legal / injection → refuse, empty `recommendations`.
3. Compare (“difference between X and Y”) → answer from catalog descriptions, no new shortlist that turn.
4. If still missing basics (language for contact centre, backend vs frontend on a JD, etc.) → one clarifying question, empty list.
5. Else build 1–10 recommendations, validate names/URLs against the catalog.

Assistant replies embed product URLs in angle brackets so a later turn can recover the shortlist when the user says “confirmed” (stateless API).

## Evaluation

`scripts/evaluate.py` replays the public C1–C10 markdown traces and prints Recall@10 (loose name match). On my machine the heuristic agent lands around ~0.8 mean on those; holdout will differ.

Checked manually: vague first message doesn’t recommend; compare turn doesn’t dump a new list; URLs always from catalog.

## What I’d do with more time

- Entity-id matching instead of fuzzy names for scoring alignment.
- Let the LLM rank within retrieved candidates only, not pick from the full catalog.
- Fewer hard-coded bundles — more retrieval + one structured output schema.

## Tools

Used Cursor while building (faster iteration on the sample traces). I read the catalog and samples myself before locking behaviour; the submission code is what I’d defend in the interview.
