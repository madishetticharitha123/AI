import re
from pathlib import Path
from typing import List, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Your own modules
from nlp import extract_entities
from reasoning import reason
from search import web_search
from llm import ask_llm, rewrite_query

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
HTML_FILE = STATIC_DIR / "index.html"

app = FastAPI(
    title="Neuro-Symbolic Commonsense AI",
    description="A hybrid commonsense reasoning prototype",
    version="1.1.0",
)

# CORS: lets the UI work even if opened from VS Code Live Server or as a file.
# Not needed when you use http://127.0.0.1:5500/ served by uvicorn itself.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # dev only; restrict this before deploying
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve /static/* (index.html, css, js, images)
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Words that suggest a question needs fresh information
FRESH = re.compile(
    r"\b(latest|today|current|currently|news|prices?|recent|recently|who is|who won)\b"
)

# Small talk never needs a web search
GREETINGS = {"hi", "hii", "hello", "hey", "yo", "thanks", "thank you", "ok", "okay"}


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = ""


class Query(BaseModel):
    question: str = Field(..., min_length=1, max_length=500)
    use_web: Optional[bool] = None
    history: List[Turn] = Field(default_factory=list)


def normalize_evidence(items) -> list:
    """Make sure every evidence item is {"type": ..., "text": ...} for the UI."""
    out = []
    for ev in items or []:
        if isinstance(ev, dict):
            item = dict(ev)  # keep every original key, including "conf"
            item["type"] = str(ev.get("type", "relation"))
            item["text"] = str(ev.get("text", ev))
            out.append(item)
        else:
            out.append({"type": "relation", "text": str(ev)})
    return out


@app.get("/")
def home():
    if not HTML_FILE.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"index.html not found. Put it at: {HTML_FILE}",
        )
    return FileResponse(str(HTML_FILE))


@app.get("/health")
def health():
    return {"status": "running", "project": "Neuro-Symbolic Commonsense AI"}


@app.post("/ask")
def ask(q: Query):
    question = q.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Please enter a question.")

    is_small_talk = question.lower().strip("!?. ") in GREETINGS

    # Step 0: turn a follow-up ("can it fly") into a standalone question
    # ("Can a penguin fly?") BEFORE entity extraction, reasoning and search.
    history = [{"role": t.role, "content": t.content} for t in q.history][-6:]
    standalone = question
    if history and not is_small_talk:
        standalone = rewrite_query(question, history)

    # Step 1: entity extraction (spaCy)
    try:
        entities = list(extract_entities(standalone) or [])
    except Exception as error:
        print("NLP error:", repr(error))
        raise HTTPException(
            status_code=500,
            detail="Entity extraction failed. Did you run: "
                   "python -m spacy download en_core_web_sm ?",
        )

    # Step 2: symbolic reasoning (skipped safely when there is nothing to reason about)
    result = {"evidence": [], "confidence": 0.0}
    if entities:
        try:
            result = reason(entities) or result
        except Exception as error:
            print("Reasoning error:", repr(error))

    evidence = normalize_evidence(result.get("evidence"))
    confidence = float(result.get("confidence", 0.0) or 0.0)

    # Step 3: decide whether a web search is needed
    needs_web = (
        not is_small_talk
        and (confidence < 0.6 or FRESH.search(standalone.lower()))
    )
    use_web = needs_web if q.use_web is None else q.use_web

    # Step 4: web search (a search failure must not break the answer)
    web_results = []
    if use_web:
        try:
            web_results = web_search(standalone) or []
        except Exception as error:
            print("Search error:", repr(error))
            web_results = []

    # Step 5: final answer from the LLM (Groq)
    try:
        answer = ask_llm(standalone, evidence, web_results, history)
    except Exception as error:
        print("LLM error:", repr(error))
        raise HTTPException(
            status_code=502,
            detail=(
                "Could not generate the answer. Check LLM_API_KEY and LLM_MODEL "
                f"in .env, and your Groq credits. ({type(error).__name__})"
            ),
        )

    # Step 6: response
    return {
        "answer": answer,
        "standalone_question": standalone,
        "entities": [str(e) for e in entities],
        "evidence": evidence,
        "confidence": confidence,
        "used_web": bool(use_web and web_results),
        "web": web_results,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=5500, reload=True)