"""Conversation agent: BM25 retrieval + Groq selection (index-based, no hallucinated URLs)."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from catalog import build_name_index, normalize_name
from llm import GROQ_STRONG_MODEL, conversation_text, groq_chat, json_extract
from retrieval import CatalogRetriever
from state import ChatMessage, SearchState, extract_state, rule_based_state

MAX_RECOMMENDATIONS = 10
MAX_CANDIDATES = 40
MAX_FACET_TERMS = 8


class Recommendation(BaseModel):
    name: str
    url: str
    test_type: str


class ChatResponse(BaseModel):
    reply: str
    recommendations: List[Recommendation]
    end_of_conversation: bool


class SelectionOutput(BaseModel):
    reply: str
    selected_indices: List[int] = Field(default_factory=list)
    end_of_conversation: bool = False

    @field_validator("selected_indices")
    @classmethod
    def ensure_indices(cls, value: List[int]) -> List[int]:
        return value or []


REPLY_PROMPT = """You are an SHL assessment recommender assistant.
You MUST only discuss assessments from the provided candidate list.
Never invent assessment names or URLs.
For recommend/acknowledge: pick items by index from the candidate list only.
Return STRICT JSON:
{"reply":"string","selected_indices":[0,2],"end_of_conversation":false}
- selected_indices: 1-10 unique indices of ONLY genuinely relevant candidates, ordered by fit.
- Do NOT pad the list to hit 8 or 10 — include fewer items rather than weak matches.
- Exclude anything off-topic for the user's role, sector, or stated priorities.
- Keep reply concise and helpful (2-5 sentences). Mention gaps honestly (e.g. no Rust-specific test).
- For compare intent, selected_indices should be empty; comparison text goes in reply only.
- For clarify intent, ask 1-2 focused questions; selected_indices=[].
- For refuse, politely decline off-topic requests; selected_indices=[].
"""


COMPARE_PROMPT = """You compare two SHL catalog assessments using only the metadata provided.
Return STRICT JSON: {"reply":"comparison text","selected_indices":[],"end_of_conversation":false}
Be factual. Note duration, type, and best use case for each."""


def _combined_query(state: SearchState, messages: List[ChatMessage]) -> str:
    """Build a single narrative-style query string for BM25 when needed."""
    parts: List[str] = []
    if state.search_query:
        parts.append(state.search_query)
    else:
        parts.append(_user_text(messages))
    if state.wants_personality:
        parts.append("OPQ32r occupational personality behaviour")
    if state.wants_aptitude:
        parts.append("verify numerical deductive inductive reasoning aptitude")
    if state.wants_situational:
        parts.append("graduate scenarios situational judgment")
    return " ".join(p for p in parts if p).strip()


def _facet_candidates(
    state: SearchState,
    retriever: CatalogRetriever,
    messages: List[ChatMessage],
) -> List[Dict[str, Any]]:
    """Run BM25 per explicit search term and fuse scores so narrow skills aren't drowned by broader phrases."""
    if not retriever:
        return []

    terms: List[str] = [t.strip() for t in state.search_terms if t.strip()]
    if not terms and state.search_query:
        terms = [state.search_query]
    if not terms:
        terms = [_user_text(messages)]

    # Cap the number of individual facet queries for latency.
    terms = terms[:MAX_FACET_TERMS]

    fused: Dict[str, Dict[str, Any]] = {}
    scores: Dict[str, float] = {}

    for term in terms:
        scored = retriever.search_with_scores(term, k=MAX_CANDIDATES)
        for score, item in scored:
            key = item.get("entity_id") or normalize_name(item.get("name", ""))
            if not key:
                continue
            fused[key] = item
            scores[key] = scores.get(key, 0.0) + float(score)

    # Also run a combined narrative query for additional context.
    combined = _combined_query(state, messages)
    if combined:
        scored = retriever.search_with_scores(combined, k=MAX_CANDIDATES)
        for score, item in scored:
            key = item.get("entity_id") or normalize_name(item.get("name", ""))
            if not key:
                continue
            fused[key] = item
            scores[key] = scores.get(key, 0.0) + float(score)

    ranked_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    return [fused[k] for k in ranked_keys[:MAX_CANDIDATES]]


def _indices_to_recommendations(
    indices: List[int],
    candidates: List[Dict[str, Any]],
) -> List[Recommendation]:
    recs: List[Recommendation] = []
    seen: set[str] = set()
    for idx in indices:
        if idx < 0 or idx >= len(candidates):
            continue
        item = candidates[idx]
        name = item["name"]
        key = name.lower()
        if key in seen:
            continue
        seen.add(key)
        recs.append(
            Recommendation(name=name, url=item["url"], test_type=item["test_type"])
        )
        if len(recs) >= MAX_RECOMMENDATIONS:
            break
    return recs


def _merge_prior_recommendations(
    messages: List[ChatMessage],
    catalog_index: Dict[str, Dict[str, Any]],
    new_recs: List[Recommendation],
) -> List[Recommendation]:
    """Preserve prior shortlist when user asks to add items (refinement)."""
    latest = ""
    for message in reversed(messages):
        if message.role == "user":
            latest = message.content.lower()
            break

    if not re.search(r"\b(add|also|include|personality|situational)\b", latest):
        return new_recs

    prior_names: List[str] = []
    for message in messages:
        if message.role != "assistant":
            continue
        for match in re.finditer(r"\|\s*([^|]+?)\s*\|\s*[A-Z,]+\s*\|", message.content):
            name = match.group(1).strip()
            if name and name not in prior_names:
                prior_names.append(name)

    merged: List[Recommendation] = []
    seen: set[str] = set()
    for name in prior_names:
        item = catalog_index.get(normalize_name(name))
        if item:
            key = item["name"].lower()
            if key not in seen:
                seen.add(key)
                merged.append(
                    Recommendation(
                        name=item["name"], url=item["url"], test_type=item["test_type"]
                    )
                )
    for rec in new_recs:
        key = rec.name.lower()
        if key not in seen:
            seen.add(key)
            merged.append(rec)
    return merged[:MAX_RECOMMENDATIONS]


def _fallback_reply(state: SearchState, candidates: List[Dict[str, Any]]) -> ChatResponse:
    if state.intent == "refuse" or state.is_off_topic:
        return ChatResponse(
            reply="I can only help with SHL assessment recommendations for hiring. I can't assist with that request.",
            recommendations=[],
            end_of_conversation=False,
        )

    if state.intent == "clarify" or not state.ready_to_recommend:
        if state.exploratory_only and candidates:
            names = ", ".join(c["name"] for c in candidates[:3])
            return ChatResponse(
                reply=(
                    f"Based on your needs, likely fits include {names}. "
                    "Want me to build a shortlist from the SHL catalog?"
                ),
                recommendations=[],
                end_of_conversation=False,
            )
        return ChatResponse(
            reply=(
                "I can help. To shortlist SHL assessments, please share target role, seniority, "
                "and whether you need technical, aptitude, and/or personality coverage."
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    recs = _indices_to_recommendations(list(range(min(5, len(candidates)))), candidates)
    return ChatResponse(
        reply="Here are SHL assessments that match your requirements.",
        recommendations=recs,
        end_of_conversation=state.should_end,
    )


async def _generate_reply(
    state: SearchState,
    messages: List[ChatMessage],
    candidates: List[Dict[str, Any]],
    compare_items: Optional[List[Dict[str, Any]]] = None,
) -> SelectionOutput:
    payload = [m.model_dump() for m in messages]
    convo = conversation_text(payload)
    candidate_block = CatalogRetriever().format_candidates(candidates)

    if state.intent == "compare" and compare_items:
        meta = "\n\n".join(
            f"Name: {i['name']}\nType: {i['test_type']}\nKeys: {', '.join(i.get('keys', []))}\n"
            f"Duration: {i.get('duration', '')}\nDescription: {i.get('description', '')[:300]}"
            for i in compare_items
        )
        llm_messages = [
            {"role": "system", "content": COMPARE_PROMPT},
            {"role": "user", "content": f"Assessments:\n{meta}\n\nUser conversation:\n{convo}"},
        ]
    else:
        llm_messages = [
            {"role": "system", "content": REPLY_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Intent: {state.intent}\n"
                    f"ready_to_recommend: {state.ready_to_recommend}\n"
                    f"should_end: {state.should_end}\n\n"
                    f"Candidates:\n{candidate_block}\n\n"
                    f"Conversation:\n{convo}\n\n"
                    "Return JSON."
                ),
            },
        ]

    raw = await groq_chat(llm_messages, model=GROQ_STRONG_MODEL)
    parsed = json_extract(raw)
    return SelectionOutput(**parsed)


async def handle_chat(
    messages: List[ChatMessage],
    catalog_items: List[Dict[str, Any]],
    retriever: CatalogRetriever,
) -> ChatResponse:
    if not catalog_items:
        return ChatResponse(
            reply="The SHL catalog is still loading. Please retry in a few seconds.",
            recommendations=[],
            end_of_conversation=False,
        )

    catalog_index = build_name_index(catalog_items)

    try:
        state = await extract_state(messages)
    except Exception:
        state = rule_based_state(messages)

    if state.intent == "refuse" or state.is_off_topic:
        return ChatResponse(
            reply="I can only help with SHL assessment recommendations for hiring. I can't assist with that request.",
            recommendations=[],
            end_of_conversation=False,
        )

    candidates = _facet_candidates(state, retriever, messages)

    if state.intent == "compare" and state.compare_targets:
        compare_items = []
        for target in state.compare_targets:
            item = catalog_index.get(normalize_name(target))
            if not item:
                for key, val in catalog_index.items():
                    if target.lower() in key:
                        item = val
                        break
            if item:
                compare_items.append(item)
        if len(compare_items) >= 2:
            try:
                selection = await _generate_reply(state, messages, candidates, compare_items)
                return ChatResponse(
                    reply=selection.reply,
                    recommendations=[],
                    end_of_conversation=selection.end_of_conversation,
                )
            except Exception:
                return ChatResponse(
                    reply="I can compare those assessments once both names match catalog entries exactly.",
                    recommendations=[],
                    end_of_conversation=False,
                )
        return ChatResponse(
            reply="Please name two SHL catalog assessments to compare (exact or close names).",
            recommendations=[],
            end_of_conversation=False,
        )

    if state.intent == "clarify" and not state.ready_to_recommend:
        try:
            selection = await _generate_reply(state, messages, candidates)
            return ChatResponse(
                reply=selection.reply,
                recommendations=[],
                end_of_conversation=selection.end_of_conversation,
            )
        except Exception:
            return _fallback_reply(state, candidates)

    try:
        selection = await _generate_reply(state, messages, candidates)
    except Exception:
        return _fallback_reply(state, candidates)

    recs = _indices_to_recommendations(selection.selected_indices, candidates)
    if not recs and state.ready_to_recommend and candidates:
        recs = _indices_to_recommendations(list(range(min(5, len(candidates)))), candidates)

    recs = _merge_prior_recommendations(messages, catalog_index, recs)

    if state.ready_to_recommend and not recs:
        return ChatResponse(
            reply=(
                "I need one more detail before finalizing recommendations. "
                "Please share role level and preferred assessment focus."
            ),
            recommendations=[],
            end_of_conversation=False,
        )

    return ChatResponse(
        reply=selection.reply,
        recommendations=recs if state.ready_to_recommend or state.intent == "acknowledge" else [],
        end_of_conversation=selection.end_of_conversation or state.should_end,
    )


def _user_text(messages: List[ChatMessage]) -> str:
    return " ".join(m.content for m in messages if m.role == "user")
