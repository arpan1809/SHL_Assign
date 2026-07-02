"""
Recall@10 evaluation skeleton for SHL sample conversations.

Usage:
  python run_eval.py --base-url http://localhost:8000 --traces-dir ../sample_conversations/GenAI_SampleConversations

Adjust EXPECTED_URLS extraction once you have the official trace zip format.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set
from urllib.parse import urlparse

import httpx


def parse_markdown_trace(path: Path) -> List[Dict[str, Any]]:
    """Parse sample conversation markdown into turns with expected catalog URLs."""
    text = path.read_text(encoding="utf-8")
    turns: List[Dict[str, Any]] = []
    user_chunks = re.split(r"### Turn \d+\s*\n\n\*\*User\*\*\s*\n\n>", text)
    for chunk in user_chunks[1:]:
        parts = chunk.split("**Agent**", 1)
        if len(parts) != 2:
            continue
        user_msg = parts[0].strip().rstrip(">").strip()
        agent_part = parts[1]
        urls = re.findall(r"<(https://www\.shl\.com/products/product-catalog/view/[^>]+)>", agent_part)
        turns.append(
            {
                "user": user_msg,
                "expected_urls": urls,
            }
        )
    return turns


def recall_at_k(retrieved: List[str], expected: Set[str], k: int = 10) -> float:
    if not expected:
        return 1.0
    top = set(retrieved[:k])
    return len(top & expected) / len(expected)


def run_conversation(base_url: str, turns: List[Dict[str, Any]]) -> Dict[str, Any]:
    messages: List[Dict[str, str]] = []
    turn_scores: List[float] = []

    with httpx.Client(timeout=60.0) as client:
        for turn in turns:
            messages.append({"role": "user", "content": turn["user"]})
            response = client.post(f"{base_url.rstrip('/')}/chat", json={"messages": messages})
            response.raise_for_status()
            data = response.json()
            messages.append({"role": "assistant", "content": data.get("reply", "")})

            expected = {urlparse(u).path.rstrip("/") for u in turn["expected_urls"]}
            if not expected:
                continue

            got = [
                urlparse(r["url"]).path.rstrip("/")
                for r in data.get("recommendations", [])
            ]
            turn_scores.append(recall_at_k(got, expected, k=10))

    return {
        "turns": len(turns),
        "scored_turns": len(turn_scores),
        "mean_recall_at_10": sum(turn_scores) / len(turn_scores) if turn_scores else 0.0,
        "per_turn_recall": turn_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument(
        "--traces-dir",
        default=str(Path(__file__).resolve().parent.parent / "sample_conversations" / "GenAI_SampleConversations"),
    )
    args = parser.parse_args()

    traces_dir = Path(args.traces_dir)
    if not traces_dir.exists():
        raise SystemExit(f"Traces directory not found: {traces_dir}")

    results: Dict[str, Any] = {}
    for trace_file in sorted(traces_dir.glob("C*.md")):
        turns = parse_markdown_trace(trace_file)
        results[trace_file.name] = run_conversation(args.base_url, turns)

    overall = [
        score
        for r in results.values()
        for score in r.get("per_turn_recall", [])
    ]
    summary = {
        "conversations": len(results),
        "mean_recall_at_10": sum(overall) / len(overall) if overall else 0.0,
        "by_conversation": results,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
