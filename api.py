from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from pathlib import Path
import json, re, math
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE = Path(__file__).parent
DATA_FILE = BASE / "occupancy_data.json"
TRAINING_FILE = BASE / "training_pairs_anonymized.csv"
HTML_FILE = BASE / "CLARA_v3_updated_lighter_logo.html"

app = FastAPI(title="CLARA Occupancy Chatbot", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    question: str


def clean(x):
    return re.sub(r"\s+", " ", str(x or "")).strip()


def norm(x):
    return re.sub(r"[^a-z0-9]+", " ", str(x or "").lower()).strip()


def load_records():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)
    for r in records:
        for k in ["sno", "occupancy", "iib_code", "sub_bifurcation", "guidewords", "category", "process"]:
            r[k] = clean(r.get(k, ""))
    return records

records = load_records()
record_by_occ = {norm(r["occupancy"]): r for r in records}

# Build searchable corpus: master table + anonymized successful chat examples
corpus_docs = []
corpus_record_idx = []
for i, r in enumerate(records):
    text = " ".join([
        r.get("occupancy", ""), r.get("iib_code", ""), r.get("sub_bifurcation", ""),
        r.get("guidewords", ""), r.get("category", ""), r.get("process", "")
    ])
    # Repeat important fields to improve ranking
    corpus_docs.append(" ".join([r.get("occupancy", "")] * 3 + [r.get("guidewords", ""), r.get("process", ""), text]))
    corpus_record_idx.append(i)

if TRAINING_FILE.exists():
    try:
        train = pd.read_csv(TRAINING_FILE).fillna("")
        for _, row in train.iterrows():
            occ_key = norm(row.get("occupancy", ""))
            if occ_key in record_by_occ:
                idx = records.index(record_by_occ[occ_key])
                corpus_docs.append(clean(row.get("question", "")) + " " + clean(row.get("occupancy", "")))
                corpus_record_idx.append(idx)
    except Exception as e:
        print("Training examples skipped:", e)

# Character n-grams help with spelling mistakes like pannel/panel, camical/chemical
vectorizer = TfidfVectorizer(
    lowercase=True,
    analyzer="char_wb",
    ngram_range=(3, 5),
    min_df=1,
    sublinear_tf=True,
)
X = vectorizer.fit_transform(corpus_docs)

GREETINGS = {"hi", "hii", "hello", "hey", "help", "start"}
OUT_OF_SCOPE_HINTS = ["kpi", "target", "ranking", "policy", "brochure", "renewal", "portable", "portability", "restore benefit"]


def search_occupancy(question: str, top_k: int = 5):
    q = clean(question)
    qn = norm(q)
    qv = vectorizer.transform([q])
    sims = cosine_similarity(qv, X).ravel()

    # Aggregate max score per occupancy record
    best = {}
    for sim, ridx in zip(sims, corpus_record_idx):
        if ridx not in best or sim > best[ridx]:
            best[ridx] = float(sim)

    ranked = sorted(best.items(), key=lambda x: x[1], reverse=True)[:top_k]
    results = []
    for ridx, score in ranked:
        r = dict(records[ridx])
        # Friendly calibrated confidence; not a statistical probability
        confidence = max(0.0, min(0.99, 1 - math.exp(-4.2 * score)))
        r["score"] = round(score, 4)
        r["confidence"] = round(confidence, 4)
        results.append(r)
    return results

@app.get("/")
def home():
    if HTML_FILE.exists():
        return FileResponse(HTML_FILE)
    return {"status": "CLARA API running", "docs": "/docs"}

@app.get("/health")
def health():
    return {"status": "ok", "occupancies": len(records), "search_examples": len(corpus_docs)}

@app.post("/chat")
def chat(req: ChatRequest):
    question = clean(req.question)
    if not question:
        return JSONResponse({"status": "error", "message": "Please type a business, stock, raw material, or process."})

    qn = norm(question)
    if qn in GREETINGS:
        return {
            "status": "success",
            "message": "Hello! Describe the business, raw material, stock, or manufacturing process and I’ll find the occupancy.",
            "occupancy": None,
            "confidence": 1.0,
            "top_results": []
        }

    if any(h in qn for h in OUT_OF_SCOPE_HINTS):
        return {
            "status": "out_of_scope",
            "message": "I’m designed for occupancy/IIB code search. Please enter a business type, stock item, raw material, or process.",
            "top_results": []
        }

    results = search_occupancy(question, top_k=5)
    if not results or results[0]["confidence"] < 0.18:
        return {
            "status": "low_confidence",
            "message": "I could not find a strong match. Please add more details, e.g. 'manufacturing of...', 'storage of...', or 'shop dealing in...'.",
            "confidence": results[0]["confidence"] if results else 0,
            "top_results": results[:3]
        }

    top = results[0]
    status = "success" if top["confidence"] >= 0.35 else "low_confidence"
    msg = f"✅ {top['occupancy']} (IIB: {top.get('iib_code','N/A')})"
    if status == "low_confidence":
        msg = "⚠️ Best possible match shown. Please verify before final selection."

    return {
        "status": status,
        "message": msg,
        "occupancy": top.get("occupancy"),
        "iib_code": top.get("iib_code"),
        "sub_bifurcation": top.get("sub_bifurcation"),
        "category": top.get("category"),
        "process": top.get("process"),
        "guidewords": top.get("guidewords"),
        "confidence": top.get("confidence"),
        "top_results": results
    }
