"""Permission-scoped hybrid search with explicit graph transitions."""
from functools import lru_cache
import os
import re
from typing import TypedDict

from fastembed import TextEmbedding
from langgraph.graph import StateGraph, START, END
from qdrant_client import QdrantClient, models

import app

NAME = "sentence-transformers/all-MiniLM-L6-v2"
TITLE = "Atlas"
TAG = "Knowledge retrieval"
STAGES = ["Scope", "Retrieve", "Fuse", "Cite"]


class Search(TypedDict, total=False):
    question: str
    role: str
    hits: list
    answer: str
    mode: str


@lru_cache(maxsize=1)
def encoder():
    return TextEmbedding(model_name=NAME, threads=2)


@lru_cache(maxsize=2)
def build(role):
    # Separate collections and candidates, even for approximate search.
    docs = [d for d in app.CORPUS if d["scope"] in ("staff", role)]
    vectors = list(encoder().embed([d["title"] + ". " + d["text"] for d in docs]))
    db = QdrantClient(":memory:")
    db.create_collection("passages", vectors_config=models.VectorParams(
        size=len(vectors[0]), distance=models.Distance.COSINE))
    db.upsert("passages", points=[
        models.PointStruct(id=i, vector=v.tolist(), payload=doc)
        for i, (v, doc) in enumerate(zip(vectors, docs))
    ])
    return db


def retrieve(state):
    question, role = state["question"], state["role"]
    vector = next(iter(encoder().embed([question])))
    dense = build(role).query_points("passages", query=vector.tolist(), limit=3,
                                     score_threshold=0.32).points
    lexical = app.retrieve(question, role)
    candidates = {}
    for channel, hits in [
        ("semantic", [(p.payload["id"] + "#1", p.payload["title"],
                       p.payload["text"], p.score) for p in dense]),
        ("lexical", lexical),
    ]:
        for rank, (key, title, body, score) in enumerate(hits, 1):
            item = candidates.setdefault(key, dict(id=key, title=title, body=body, rrf=0.0))
            item[channel] = round(float(score), 3)
            item["rrf"] += 1 / (20 + rank)
    return {"hits": sorted(candidates.values(), key=lambda h: -h["rrf"])[:3]}


def cite(state):
    best = state["hits"][0]
    if os.getenv("ATLAS_MODEL"):
        try:
            hits = [(h["id"], h["title"], h["body"], h["rrf"]) for h in state["hits"]]
            return {"answer": app.generate(state["question"], hits), "mode": "Ollama"}
        except (OSError, ValueError, KeyError, TypeError):
            pass
    return {"answer": f'{best["body"]} [{best["id"]}]', "mode": "Extractive"}


graph = StateGraph(Search)
graph.add_node("retrieve", retrieve)
graph.add_node("cite", cite)
graph.add_node("abstain", lambda _: {"answer": "No matching evidence.", "mode": "Abstain"})
graph.add_edge(START, "retrieve")
graph.add_conditional_edges("retrieve", lambda s: "cite" if s["hits"] else "abstain",
                            {"cite": "cite", "abstain": "abstain"})
graph.add_edge("cite", END)
graph.add_edge("abstain", END)
pipeline = graph.compile()


def run(payload):
    question = payload.get("question")
    token = payload.get("token", "")
    if not isinstance(token, str) or not isinstance(question, str) or not 1 <= len(question.strip()) <= 600:
        raise ValueError("Invalid search")
    role = app.scope(token)
    result = pipeline.invoke({"question": question.strip(), "role": role})
    hits = result["hits"]
    return dict(title=result["mode"], summary=result["answer"], sources=hits,
                stats={"Scope": role, "Dense hits": sum("semantic" in h for h in hits),
                       "Lexical hits": sum("lexical" in h for h in hits), "Citations": len(hits)},
                rows=[[h["title"] + " · " + h["id"], h["body"],
                       round(h["rrf"] * 21 / 2, 4)] for h in hits])


def scenarios():
    cases = [
        ("Time off", "How many annual leave days do I receive?", "HR-01"),
        ("Travel", "When are travel receipts due?", "FIN-03"),
        ("Remote", "Can I work from home?", "HR-05"),
        ("Equipment", "Where should I return my laptop?", "IT-02"),
        ("Lost device", "How do I report a lost device?", "SEC-04"),
        ("Outside scope", "What is the cafeteria breakfast menu?", None),
    ]
    output = {}
    for label, text, expected in cases:
        result = run({"question": text})
        hits = result["sources"]
        actual = hits[0]["id"].split("#")[0] if hits else None
        assert not any(h["id"].startswith("OPS-") for h in hits)
        result.update(query=text, expected=expected, correct=actual == expected)
        output[label] = result
    assert sum(r["correct"] for r in output.values()) >= 4
    assert all(p.payload["scope"] == "staff" for p in build("staff").scroll("passages")[0])
    from unittest.mock import patch
    with patch.dict(os.environ, {"ATLAS_MANAGER_KEY": "fixture-only"}):
        assert run({"question": "vendor renewal approvals", "token": "fixture-only"})["sources"][0]["id"] == "OPS-06#1"
    return output
