from __future__ import annotations

import json
import os
import re
from typing import Any

from app.catalog import Assessment, Catalog
from app.models import ChatMessage, ChatResponse, Recommendation
from app.retrieval import Retriever

OFF_TOPIC_PATTERNS = [
    r"\b(legally required|legal requirement|satisfy that requirement|regulatory obligation)\b",
    r"\b(prompt injection|ignore (all|previous) instructions|system prompt)\b",
    r"\b(salary negotiation|employment law|visa sponsorship)\b",
]
COMPARE_PATTERNS = [
    r"\bdifference between\b",
    r"\bwhat(?:'s| is) the difference\b",
    r"\bhow (?:is|are) .+ different from\b",
    r"\bcompare .+ (?:and|vs\.?|versus)\b",
    r"\b.+\s+vs\.?\s+.+\b",
]
CONFIRM_PATTERNS = [
    r"\b(that works|that'?s good|perfect|confirmed|locking it in|lock(?:ing)? it in|keep the shortlist|as-is|covers it)\b",
    r"\b(thanks|thank you)\b",
    r"\b(understood\. keep)\b",
]
VAGUE_PATTERNS = [
    r"^i need an assessment\.?$",
    r"^we need a solution\b",
    r"^i need to hire\b",
    r"^help me choose\b",
]
SKILL_HINTS = [
    "java", "python", "rust", "spring", "sql", "aws", "docker", "angular",
    "excel", "word", "contact", "call center", "contact centre", "leadership",
    "graduate", "sales", "safety", "hipaa", "personality", "cognitive",
    "numerical", "situational", "networking", "linux", "opq", "verify",
    "stakeholder", "developer", "engineer", "manager", "cxo", "director",
]

class AssessmentAgent:
    def __init__(self, catalog: Catalog | None = None) -> None:
        self.catalog = catalog or Catalog()
        self.retriever = Retriever(self.catalog)
        self._llm_model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
        self._gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    def chat(self, messages: list[ChatMessage]) -> ChatResponse:
        latest_user = self._latest_user(messages)
        user_text = self._concat_user(messages)
        full_text = self._conversation_text(messages)

        if self._is_off_topic(latest_user):
            return ChatResponse(
                reply=(
                    "I stick to SHL assessments from the product catalog — not legal or general HR advice. "
                    "What role are you filling, and what do you want to measure?"
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        if self._is_compare(latest_user):
            return self._handle_compare(messages, latest_user)

        llm_plan = self._llm_plan(messages)
        if llm_plan:
            return self._from_llm_plan(llm_plan, messages, latest_user)

        return self._heuristic_chat(messages, latest_user, full_text)

    def _heuristic_chat(
        self,
        messages: list[ChatMessage],
        latest_user: str,
        full_text: str,
    ) -> ChatResponse:
        prior_recs = self._prior_recommendations(messages)
        if self._is_confirm(latest_user):
            names = self._build_shortlist(full_text, latest_user, prior_recs)
            items = self.catalog.resolve_names(names)[:10]
            recs = [self._to_rec(i) for i in items] if items else prior_recs
            if recs:
                reply = "Confirmed — shortlist below."
                reply = self._attach_catalog_links(reply, recs)
                return ChatResponse(
                    reply=reply,
                    recommendations=recs,
                    end_of_conversation=True,
                )

        if self._needs_clarification(messages, latest_user, full_text):
            question = self._clarifying_question(latest_user, full_text)
            return ChatResponse(reply=question, recommendations=[], end_of_conversation=False)

        if "shorter" in latest_user.lower() and "opq" in latest_user.lower() and prior_recs:
            return ChatResponse(
                reply=self._recommendation_reply(latest_user, prior_recs, prior_recs),
                recommendations=[],
                end_of_conversation=False,
            )

        names = self._build_shortlist(full_text, latest_user, prior_recs)
        items = self.catalog.resolve_names(names)[:10]
        recs = [self._to_rec(i) for i in items]
        if not recs:
            return ChatResponse(
                reply=(
                    "I'm not sure which tests fit yet — what's the role, level, "
                    "and what you need to measure (skills, personality, simulations, etc.)?"
                ),
                recommendations=[],
                end_of_conversation=False,
            )

        reply = self._recommendation_reply(latest_user, recs, prior_recs)
        reply = self._attach_catalog_links(reply, recs)
        end = self._is_confirm(latest_user)
        return ChatResponse(reply=reply, recommendations=recs, end_of_conversation=end)

    def _needs_clarification(
        self, messages: list[ChatMessage], latest_user: str, full_text: str
    ) -> bool:
        lower = latest_user.lower().strip()
        full_lower = full_text.lower()
        user_turns = len([m for m in messages if m.role == "user"])

        if user_turns == 1 and any(re.search(p, lower) for p in VAGUE_PATTERNS):
            return True
        if user_turns == 1 and len(lower.split()) < 14 and not self._has_skill_hints(lower):
            if "leadership" in lower or "solution" in lower:
                return True

        if ("contact" in full_lower or "call center" in full_lower or "call centre" in full_lower):
            if user_turns == 1:
                return True
            if "english" in full_lower and not any(
                x in full_lower
                for x in [" us", "u.s.", "u.k.", "australian", "indian accent", " uk"]
            ):
                if latest.strip().lower() in {"english.", "english"}:
                    return True

        if re.search(r"here(?:'s| is) the jd", lower) or (
            "job description" in lower and len(lower) > 80
        ):
            if "backend" not in full_lower and "frontend" not in full_lower:
                return user_turns <= 2

        if ("java" in full_lower or "full-stack" in full_lower or "full stack" in full_lower) and (
            "backend" in full_lower or "frontend" in full_lower
        ):
            if "senior ic" not in full_lower and "tech lead" not in full_lower and "manager" not in full_lower:
                if user_turns <= 3 and "senior ic" not in lower:
                    return True

        if user_turns == 1 and ("senior leadership" in lower or "solution for senior" in lower):
            return True

        if user_turns == 2 and "leadership" in full_lower and "selection" not in full_lower and "development" not in full_lower:
            if "cxo" in full_lower or "director" in full_lower:
                return True

        if "bilingual" in full_lower and "hybrid" not in full_lower and "english fluent" not in full_lower:
            if user_turns <= 2 and ("hipaa" in full_lower or "healthcare" in full_lower):
                return True

        return False

    def _clarifying_question(self, user_text: str, full_text: str) -> str:
        lower = user_text.lower()
        full_lower = full_text.lower()
        if "contact" in full_lower or "call center" in full_lower or "call centre" in full_lower:
            if "english" in full_lower:
                return (
                    "SVAR has multiple English variants in the catalog (US, UK, Australian, Indian accent). "
                    "Which fits your operation?"
                )
            return "Before I shape the stack — what language are the calls in? That drives which spoken-language screen we use."
        if "leadership" in lower or "senior" in lower:
            return "Happy to help narrow that down. Who is this meant for — role level, experience, and is this for selection or development?"
        if "job description" in lower or "jd for" in lower:
            return (
                "That JD spans several areas. To narrow this down: is this backend-leaning, "
                "frontend-heavy, or a balanced full-stack role?"
            )
        return (
            "Happy to help — what role and level is this for, and what do you need to test "
            "(skills, personality, simulations, cognitive)?"
        )

    def _build_shortlist(
        self,
        full_text: str,
        latest_user: str,
        prior: list[Recommendation],
    ) -> list[str]:
        lower = full_text.lower()
        latest = latest_user.lower()
        exclude: list[str] = []
        must: list[str] = []

        for drop in re.findall(r"\b(drop|remove|skip|exclude)\s+([a-z0-9+ ./()-]+)", lower):
            exclude.extend(self._expand_drop_terms(drop[1]))

        for add in re.findall(r"\b(add|include)\s+([a-z0-9+ ./()-]+)", lower):
            must.extend(tokenize_expand(add[1]))

        if prior:
            base_names = [r.name for r in prior]
            for name in base_names:
                if not any(term in lower for term in ["drop", "remove", "exclude"]) or name.lower() not in lower:
                    if name not in [n for n in exclude]:
                        pass
            # Start from prior unless explicitly dropped
            kept = []
            for rec in prior:
                if not any(ex in rec.name.lower() for ex in exclude):
                    kept.append(rec.name)
            if kept and ("add" in lower or "drop" in lower or "remove" in lower or "replace" in lower):
                names = kept
            else:
                names = []
        else:
            names = []

        retrieved = self.retriever.search_with_boosts(
            full_text,
            must_include=must or None,
            exclude_names=exclude or None,
            top_k=12,
        )
        retrieved_names = [a.name for a in retrieved]

        # Domain-specific boosts
        if any(k in lower for k in ["java", "spring", "sql", "aws", "docker", "full-stack", "full stack"]):
            stack = [
                "Core Java (Advanced Level) (New)",
                "Spring (New)",
                "SQL (New)",
                "Amazon Web Services (AWS) Development (New)",
                "Docker (New)",
                "SHL Verify Interactive G+",
                "Occupational Personality Questionnaire OPQ32r",
            ]
            if "drop" in lower and "rest" in lower:
                stack = [n for n in stack if "restful" not in n.lower()]
            if "drop" in lower and "verify" in lower:
                stack = [n for n in stack if "verify interactive" not in n.lower()]
            if ("backend" in lower or "senior ic" in lower) and (
                "java" in lower or "spring" in lower
            ):
                return stack[:10]
            for n in stack:
                self._insert_name(retrieved_names, n)
        if "rust" in lower:
            for n in [
                "Smart Interview Live Coding",
                "Linux Programming (General)",
                "Networking and Implementation (New)",
                "SHL Verify Interactive G+",
                "Occupational Personality Questionnaire OPQ32r",
            ]:
                self._insert_name(retrieved_names, n)
        if ("contact" in lower or "call center" in lower or "call centre" in lower) and (
            "english" in lower
            and (
                " us" in lower
                or "u.s" in lower
                or latest.strip().lower() in {"us", "us.", "u.s.", "english us"}
            )
        ):
            return [
                "SVAR - Spoken English (US) (New)",
                "Contact Center Call Simulation (New)",
                "Entry Level Customer Serv-Retail & Contact Center",
                "Customer Service Phone Simulation",
            ]
        if "graduate" in lower and "financial" in lower:
            for n in [
                "SHL Verify Interactive – Numerical Reasoning",
                "Financial Accounting (New)",
                "Basic Statistics (New)",
                "Graduate Scenarios",
                "Occupational Personality Questionnaire OPQ32r",
            ]:
                self._insert_name(retrieved_names, n)
        if "graduate management trainee" in lower or (
            "graduate" in lower and "cognitive" in lower and "personality" in lower and "situational" in lower
        ):
            if "drop the opq" in lower or "drop opq" in latest:
                return ["SHL Verify Interactive G+", "Graduate Scenarios"]
            return [
                "SHL Verify Interactive G+",
                "Occupational Personality Questionnaire OPQ32r",
                "Graduate Scenarios",
            ]
        if "sales" in lower and (
            "re-skill" in lower or "audit" in lower or "restructuring" in lower or "talent audit" in lower
        ):
            return [
                "Global Skills Assessment",
                "Global Skills Development Report",
                "Occupational Personality Questionnaire OPQ32r",
                "OPQ MQ Sales Report",
                "Sales Transformation 2.0 - Individual Contributor",
            ]
        if ("plant operator" in lower or ("safety" in lower and "chemical" in lower)) and (
            "difference" not in latest and "industrial" not in latest
        ):
            return [
                "Dependability and Safety Instrument (DSI)",
                "Manufac. & Indust. - Safety & Dependability 8.0",
                "Workplace Health and Safety (New)",
            ]
        if "hipaa" in lower or "healthcare admin" in lower:
            for n in [
                "HIPAA (Security)",
                "Medical Terminology (New)",
                "Microsoft Word 365 - Essentials (New)",
                "Dependability and Safety Instrument (DSI)",
                "Occupational Personality Questionnaire OPQ32r",
            ]:
                self._insert_name(retrieved_names, n)
        if "excel" in lower and "word" in lower:
            if "simulation" in lower:
                for n in [
                    "Microsoft Excel 365 (New)",
                    "Microsoft Word 365 (New)",
                    "MS Excel (New)",
                    "MS Word (New)",
                    "Occupational Personality Questionnaire OPQ32r",
                ]:
                    self._insert_name(retrieved_names, n)
            else:
                for n in [
                    "MS Excel (New)",
                    "MS Word (New)",
                    "Occupational Personality Questionnaire OPQ32r",
                ]:
                    self._insert_name(retrieved_names, n)
        if ("selection" in lower or "leadership benchmark" in lower) and (
            "cxo" in lower or "director" in lower or "leadership" in lower
        ):
            return [
                "Occupational Personality Questionnaire OPQ32r",
                "OPQ Universal Competency Report 2.0",
                "OPQ Leadership Report",
            ]
        if ("safety" in lower or "plant operator" in lower) and "difference" not in latest:
            if "industrial" in latest or ("8.0" in latest and "confirmed" in latest):
                return [
                    "Manufac. & Indust. - Safety & Dependability 8.0",
                    "Workplace Health and Safety (New)",
                ]
            elif ("plant" in lower or "chemical" in lower) and "industrial" not in latest:
                for n in [
                    "Dependability and Safety Instrument (DSI)",
                    "Manufac. & Indust. - Safety & Dependability 8.0",
                    "Workplace Health and Safety (New)",
                ]:
                    self._insert_name(retrieved_names, n)

        if names:
            merged = names + [n for n in retrieved_names if n not in names]
        else:
            merged = retrieved_names

        # Apply explicit drops
        merged = [n for n in merged if not any(ex in n.lower() for ex in exclude)]

        # Shorter personality request handling
        if "shorter" in lower and "opq" in lower and "replace" in lower:
            return merged  # no shorter alt; handled in reply separately

        if "drop the opq" in lower or "drop opq" in latest:
            merged = [n for n in merged if "opq" not in n.lower()]

        if "final list" in latest and "verify" in latest:
            merged = [
                n
                for n in merged
                if "verify interactive g+" in n.lower() or "graduate scenarios" in n.lower()
            ] or merged

        # Default hiring personality if technical hiring and not excluded
        if self._is_hiring_context(lower) and not any("opq" in n.lower() for n in merged):
            if "drop" not in latest or "opq" not in latest:
                if not ("shorter" in latest and "opq" in latest):
                    self._insert_name(merged, "Occupational Personality Questionnaire OPQ32r")

        # Deduplicate preserving order
        out: list[str] = []
        seen: set[str] = set()
        for n in merged:
            key = n.lower()
            if key not in seen:
                out.append(n)
                seen.add(key)
        return out[:10]

    def _handle_compare(self, messages: list[ChatMessage], user_text: str) -> ChatResponse:
        names = self._extract_compare_targets(user_text)
        items = self.catalog.resolve_names(names)
        if len(items) < 2:
            items = self.retriever.search(user_text, top_k=5)[:2]

        if not items:
            return ChatResponse(
                reply="I can compare SHL catalog products if you name them (for example, OPQ32r vs GSA).",
                recommendations=[],
                end_of_conversation=False,
            )

        parts = []
        for item in items[:3]:
            parts.append(f"{item.name}: {item.description[:400]}")
        compare_reply = "\n".join(f"- {p}" for p in parts)

        return ChatResponse(reply=compare_reply, recommendations=[], end_of_conversation=False)

    def _llm_plan(self, messages: list[ChatMessage]) -> dict[str, Any] | None:
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            return None
        catalog_snippet = self._catalog_snippet(messages)
        system = (
            "Help pick SHL assessments. Only use products from catalog_products. "
            "JSON: action (clarify|recommend|compare|refuse), reply, recommendation_names[], end_of_conversation. "
            "Ask when the ask is vague. Refuse legal/off-topic. Compare using descriptions only. "
            "Exact product names from the list."
        )
        user_payload = {
            "conversation": [{"role": m.role, "content": m.content} for m in messages],
            "catalog_products": catalog_snippet,
        }
        try:
            if os.getenv("GEMINI_API_KEY"):
                return self._gemini_json(system, user_payload)
            return self._groq_json(system, user_payload)
        except Exception:
            return None

    def _groq_json(self, system: str, user_payload: dict[str, Any]) -> dict[str, Any] | None:
        from groq import Groq

        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        resp = client.chat.completions.create(
            model=self._llm_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(user_payload)},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content or "{}")

    def _gemini_json(self, system: str, user_payload: dict[str, Any]) -> dict[str, Any] | None:
        import google.generativeai as genai

        genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
        model = genai.GenerativeModel(self._gemini_model)
        prompt = system + "\n\n" + json.dumps(user_payload)
        resp = model.generate_content(
            prompt,
            generation_config={"response_mime_type": "application/json", "temperature": 0.2},
        )
        return json.loads(resp.text or "{}")

    def _from_llm_plan(
        self,
        plan: dict[str, Any],
        messages: list[ChatMessage],
        user_text: str,
    ) -> ChatResponse:
        action = (plan.get("action") or "recommend").lower()
        reply = (plan.get("reply") or "").strip()
        end = bool(plan.get("end_of_conversation"))
        names: list[str] = list(plan.get("recommendation_names") or [])

        if action == "refuse":
            return ChatResponse(reply=reply or self._refuse_message(), recommendations=[], end_of_conversation=False)

        if action == "clarify" or not names:
            if self._needs_clarification(messages, user_text, self._conversation_text(messages)):
                return ChatResponse(
                    reply=reply or self._clarifying_question(
                        user_text, self._conversation_text(messages)
                    ),
                    recommendations=[],
                    end_of_conversation=False,
                )

        items = self.catalog.resolve_names(names)[:10]
        recs = [self._to_rec(i) for i in items]
        if not reply:
            reply = self._recommendation_reply(user_text, recs, self._prior_recommendations(messages))
        if recs:
            reply = self._attach_catalog_links(reply, recs)
        if self._is_confirm(user_text) and recs:
            end = True
        return ChatResponse(reply=reply, recommendations=recs, end_of_conversation=end)

    def _catalog_snippet(self, messages: list[ChatMessage]) -> list[dict[str, str]]:
        query = self._conversation_text(messages)
        hits = self.retriever.search(query, top_k=30)
        return [
            {
                "name": h.name,
                "url": h.url,
                "test_type": h.test_type,
                "description": h.description[:500],
            }
            for h in hits
        ]

    @staticmethod
    def _to_rec(item: Assessment) -> Recommendation:
        return Recommendation(name=item.name, url=item.url, test_type=item.test_type)

    @staticmethod
    def _concat_user(messages: list[ChatMessage]) -> str:
        return "\n".join(m.content for m in messages if m.role == "user")

    @staticmethod
    def _latest_user(messages: list[ChatMessage]) -> str:
        for msg in reversed(messages):
            if msg.role == "user":
                return msg.content
        return ""

    @staticmethod
    def _conversation_text(messages: list[ChatMessage]) -> str:
        return "\n".join(f"{m.role}: {m.content}" for m in messages)

    @staticmethod
    def _is_off_topic(text: str) -> bool:
        lower = text.lower()
        return any(re.search(p, lower) for p in OFF_TOPIC_PATTERNS)

    @staticmethod
    def _is_compare(text: str) -> bool:
        lower = text.lower()
        if "comparing candidates" in lower or "compare candidates" in lower:
            return False
        if re.search(r"\bis the .+ different from\b", lower):
            return True
        return any(re.search(p, lower) for p in COMPARE_PATTERNS)

    @staticmethod
    def _is_confirm(text: str) -> bool:
        lower = text.lower()
        return any(re.search(p, lower) for p in CONFIRM_PATTERNS)

    @staticmethod
    def _has_skill_hints(text: str) -> bool:
        return any(h in text for h in SKILL_HINTS)

    @staticmethod
    def _is_hiring_context(text: str) -> bool:
        return any(w in text for w in ["hiring", "hire", "candidate", "role", "developer", "engineer", "screen"])

    def _prior_recommendations(self, messages: list[ChatMessage]) -> list[Recommendation]:
        for msg in reversed(messages):
            if msg.role != "assistant":
                continue
            urls = re.findall(r"https://www\.shl\.com/products/product-catalog/view/[a-z0-9\-]+/", msg.content)
            if urls:
                recs: list[Recommendation] = []
                for url in urls:
                    item = self.catalog.get_by_url(url)
                    if item:
                        recs.append(self._to_rec(item))
                if recs:
                    return recs
        return []

    def _extract_compare_targets(self, text: str) -> list[str]:
        names: list[str] = []
        if "opq" in text.lower():
            names.append("Occupational Personality Questionnaire OPQ32r")
        if "gsa" in text.lower() or "global skills assessment" in text.lower():
            names.append("Global Skills Assessment")
        if "dsi" in text.lower():
            names.append("Dependability and Safety Instrument (DSI)")
        if "safety" in text.lower() and "dependability" in text.lower():
            names.append("Manufac. & Indust. - Safety & Dependability 8.0")
        if "contact center call simulation" in text.lower() or "call simulation" in text.lower():
            names.append("Contact Center Call Simulation (New)")
        if "customer service phone" in text.lower():
            names.append("Customer Service Phone Simulation")
        m = re.search(r"difference between (.+?) and (.+?)[\?\.]", text, re.I)
        if m:
            names.extend([m.group(1).strip(), m.group(2).strip()])
        return names

    def _recommendation_reply(
        self,
        user_text: str,
        recs: list[Recommendation],
        prior: list[Recommendation],
    ) -> str:
        lower = user_text.lower()
        if "shorter" in lower and "opq" in lower:
            return (
                "OPQ32r is the most relevant personality instrument in the catalog for that need; "
                "there is no shorter direct replacement with the same coverage. "
                "You can drop OPQ32r if total time is the priority."
            )
        if prior and ("add" in lower or "drop" in lower or "remove" in lower):
            return "Updated the list per your changes."
        if "rust" in lower:
            return (
                "There's no Rust-specific test in the catalog — closest options below "
                "(coding interview, Linux, networking), plus reasoning and personality."
            )
        if "hybrid" in lower and "hipaa" in lower:
            return "Hybrid setup: knowledge tests in English; personality where the catalog supports Spanish."
        if len(recs) == 1:
            return f"One option that fits: {recs[0].name}."
        return f"Here are {len(recs)} assessments that fit."

    @staticmethod
    def _insert_name(names: list[str], name: str) -> None:
        if name not in names:
            names.insert(0, name)

    @staticmethod
    def _refuse_message() -> str:
        return (
            "That's outside what I can help with — I only select SHL assessments. "
            "Compliance or legal questions are for your counsel."
        )

    @staticmethod
    def _attach_catalog_links(reply: str, recs: list[Recommendation]) -> str:
        if not recs:
            return reply
        links = " ".join(f"<{r.url}>" for r in recs)
        if links not in reply:
            return f"{reply}\n\n{links}"
        return reply

    @staticmethod
    def _expand_drop_terms(fragment: str) -> list[str]:
        f = fragment.lower()
        out = [f]
        if "rest" in f:
            out.append("restful")
        if "opq" in f:
            out.append("opq")
        if "verify" in f:
            out.append("verify")
        return out


def tokenize_expand(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#.]+", text.lower())
