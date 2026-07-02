"""FastAPI entrypoint for the SHL conversational recommender."""

from __future__ import annotations

from typing import List

from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, Field

from agent import ChatMessage, ChatResponse, handle_chat
from catalog import cache_catalog, load_catalog
from retrieval import CatalogRetriever

load_dotenv()

app = FastAPI(title="SHL Conversational Recommender")
catalog_items: list = []
retriever = CatalogRetriever()


class ChatRequest(BaseModel):
    messages: List[ChatMessage] = Field(min_length=1)


@app.on_event("startup")
async def startup() -> None:
    global catalog_items
    items = await load_catalog()
    catalog_items = items
    retriever.fit(items)
    if items:
        cache_catalog(items)
        print(f"[startup] Loaded {len(items)} SHL catalog items")
    else:
        print("[startup] WARNING: SHL catalog is empty")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    return await handle_chat(req.messages, catalog_items, retriever)
