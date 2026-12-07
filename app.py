# app.py
# TechHire Solutions - Task 3 Integrated Portal
# I wrote this file to demonstrate: Text Mining + Data Mining + Graph Mining + Evidence-based RAG Chat (+ interview questions)

import os
import re
import json
import uuid
import joblib
import numpy as np

from flask import Flask, render_template, request, session
from werkzeug.utils import secure_filename

from PyPDF2 import PdfReader
from sklearn.metrics.pairwise import cosine_similarity

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import networkx as nx


# (Task 3-D)  semantic retrieval: SentenceTransformer
# I try to import SentenceTransformer('all-MiniLM-L6-v2') as required by Task 3-D.
# If it fails on a machine/environment, I automatically fall back to TF-IDF retrieval.

try:
    from sentence_transformers import SentenceTransformer, util
    SENTENCE_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
    HAS_SENTENCE_MODEL = True
    print("SentenceTransformer MiniLM is ACTIVE (semantic search)")
except Exception:
    SENTENCE_MODEL = None
    util = None
    HAS_SENTENCE_MODEL = False
    print("SentenceTransformer NOT available, using TF-IDF fallback")


# Flask app setup
app = Flask(__name__)

# I set a secret key so Flask session can store last_run_id between requests
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-secret-key-change-me")

# I define folders so uploads and outputs stay inside the Flask project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "static")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# (Task 1 reuse) Load saved artifacts from previous tasks
# I reuse the same fitted TF-IDF vectorizer from Task 1 so features match consistently.
vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.joblib"))

# I reuse saved cluster labels + cluster keywords from Task 1 output files.
# DBSCAN does not support predict() for new unseen samples. So to classify a new vacancy,
# I apply a DBSCAN-compatible workaround: keyword-overlap matching against each cluster's keyword profile
# (cluster_keywords.json). This uses the cluster structure learned in Task 1 (cluster IDs + top terms)
# and gives a consistent vacancy → cluster label mapping without retraining.
with open(os.path.join(BASE_DIR, "cluster_labels.json"), "r", encoding="utf-8") as f:
    cluster_labels = json.load(f)

with open(os.path.join(BASE_DIR, "cluster_keywords.json"), "r", encoding="utf-8") as f:
    cluster_keywords = json.load(f)

# I store the last full analysis here so the chatbot only works after shortlisting.
# This avoids rerunning the whole pipeline when the recruiter asks questions.
LAST_RUN = {}

# Optional: keep only the most recent runs to prevent memory growing forever
MAX_RUNS_STORED = 5

# I define common "noise" words that appear in job ads + CV headers but are not real skills
NOISE_WORDS = {
    "looking","candidate","candidates","preferred","role","experience","including","include","maintain","maintenance",
    "build","built","scalable","teams","team","strong","familiar","requires","requirement","requirements","using",
    "skills","profile","present","engineer","engineering","data","work","working","ability","knowledge","years",
    "responsible","responsibilities","design","develop","development","collaboration","collaborate","optimize",
    "optimization","performance","platform","platforms","process","processes","tools","tool","systems","system",
    "projects","project","solutions","solution","environment","based","plus","good","excellent",
    "support","supporting","analysis","analytics","business","stakeholders","stakeholder","communication",
    "hands","hands-on","hands_on","hands on","together","across","within","help","helping","ensure","ensuring",
    "join","seeking","required","must","should","nice","nice-to-have","nice_to_have","nice to have",
}

# I keep a small skill whitelist (skill vocabulary) to make "matched/missing" readable
SKILL_VOCAB = {
    # languages / basics
    "python","sql","java","scala","r","bash","linux",
    # web/backend
    "flask","django","api","apis","rest","json","microservices",
    # data engineering
    "etl","elt","airflow","dbt","spark","pyspark","databricks","kafka",
    "snowflake","redshift","bigquery","postgresql","mysql","mongodb","nosql",
    "s3","glue","athena","emr","ec2","rds","azure","aws","gcp",
    # storage/modeling
    "warehouse","warehouses","dwh","datalake","delta","parquet",
    # devops
    "docker","kubernetes","terraform","git","cicd",
}

# (Task 3-D) I must enforce the citation format in chatbot answers.
# If Gemini answers without proper citations, I force "Not found in CV." as required.
# Edit: I allow both "double quotes" and 'single quotes' so it's less fragile.
CITATION_RE = re.compile(r"\(C\d+,\s*\d+,\s*[\"'].+?[\"']\)")


# Text mining helpers (Task 3-A)
def clean_text(text: str) -> str:
    # I use the same cleaning logic as Task 1 so vectorizer features match correctly
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_pdf_pages(pdf_path: str):
    # I extract text page by page because Task 3 requires evidence with page numbers
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages):
        t = page.extract_text() or ""
        pages.append({"page": i + 1, "text": t})
    return pages


def extract_vocab_skills_from_text(cleaned_text: str):
    # I extract skills ONLY from SKILL_VOCAB by scanning the cleaned text
    # Edit: use word-boundary regex so it matches more reliably
    found = set()
    for s in SKILL_VOCAB:
        if re.search(rf"\b{re.escape(s)}\b", cleaned_text):
            found.add(s)
    return sorted(found)


def top_keywords_from_text(cleaned_text: str, top_n=15):
    # I extract top keywords using TF-IDF, then filter noise. (Task 3-A)
    # Edit: I do NOT force keywords to be in SKILL_VOCAB.
    # This makes "keywords" actually behave like keywords, while "skills" comes from SKILL_VOCAB.
    X = vectorizer.transform([cleaned_text])
    feature_names = vectorizer.get_feature_names_out()
    weights = X.toarray().ravel()
    top_idx = weights.argsort()[::-1]

    kws = []
    for i in top_idx:
        w = feature_names[i]
        if weights[i] <= 0:
            break
        if len(w) <= 2:
            continue
        if w in NOISE_WORDS:
            continue
        kws.append(w)
        if len(kws) >= top_n:
            break

    return kws[:top_n]


def evidence_snippets_for_keywords(pages, keywords, max_items=8):
    # I find each keyword inside the CV pages and return a short quote with page number (Task 3-A)
    evidence = []
    for kw in keywords:
        for p in pages:
            raw = p["text"] or ""
            pos = raw.lower().find(kw.lower())
            if pos != -1:
                start = max(0, pos - 70)
                end = min(len(raw), pos + 140)
                quote = raw[start:end].replace("\n", " ").strip()
                evidence.append({"keyword": kw, "page": p["page"], "quote": quote})
                break
        if len(evidence) >= max_items:
            break
    return evidence


# Data mining (Task 3-B)
def classify_vacancy_cluster(vacancy_terms):
    # DBSCAN does not support predict() for new samples.
    # So I classify a new vacancy by matching its terms against each cluster keyword profile from Task 1.
    best_cluster = None
    best_overlap = -1
    v_set = set([k.lower() for k in (vacancy_terms or [])])

    for cid_str, kw_list in cluster_keywords.items():
        kw_set = set([k.lower() for k in kw_list])
        overlap = len(v_set.intersection(kw_set))
        if overlap > best_overlap:
            best_overlap = overlap
            best_cluster = int(cid_str)

    label = cluster_labels.get(str(best_cluster), "Unknown")
    top_kw = cluster_keywords.get(str(best_cluster), [])
    return best_cluster, label, top_kw, best_overlap


def candidate_scores(vacancy_clean, candidate_clean_list, vacancy_skills, candidate_skills_list):
    # I rank candidates using:
    # 1) cosine similarity between vacancy text and CV text (TF-IDF)
    # 2) skill matching using vocab overlap (Task 3-B)
    v_vec = vectorizer.transform([vacancy_clean])
    c_vecs = vectorizer.transform(candidate_clean_list)
    sim = cosine_similarity(v_vec, c_vecs).ravel()

    v_set = set(vacancy_skills)
    scores = []

    for i in range(len(candidate_clean_list)):
        c_set = set(candidate_skills_list[i])

        matched = sorted(list(v_set.intersection(c_set)))
        missing = sorted(list(v_set.difference(c_set)))

        skill_score = (len(matched) / len(v_set)) if len(v_set) else 0.0
        final_score = 0.7 * float(sim[i]) + 0.3 * float(skill_score)

        scores.append({
            "similarity": float(sim[i]),
            "skill_score": float(skill_score),
            "final_score": float(final_score),
            "matched_skills": matched,
            "missing_skills": missing
        })

    return scores


# Graph mining (Task 3-C)
def build_candidate_graph(candidate_ids, candidate_clean_list):
    # I build a candidate similarity graph (TF-IDF cosine sim) (Task 3-C)
    X = vectorizer.transform(candidate_clean_list)
    sim_matrix = cosine_similarity(X, X)

    vals = []
    n = sim_matrix.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            vals.append(sim_matrix[i, j])

    vals = np.array(vals) if vals else np.array([0.0])
    threshold = float(np.percentile(vals, 80))
    threshold = max(0.08, min(threshold, 0.25))

    G = nx.Graph()
    for cid in candidate_ids:
        G.add_node(cid)

    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim_matrix[i, j])
            if w >= threshold:
                G.add_edge(candidate_ids[i], candidate_ids[j], weight=w)

    # I compute graph measures required in Task 3-C
    degree_c = nx.degree_centrality(G)
    between_c = nx.betweenness_centrality(G, weight="weight")
    close_c = nx.closeness_centrality(G)
    pagerank = nx.pagerank(G, weight="weight")

    # I identify outliers (no strong edges)
    degrees = dict(G.degree())
    outliers = [node for node, d in degrees.items() if d == 0]

    # Edit: detect duplicates directly from the similarity matrix (more reliable than checking only edges)
    duplicates = []
    for i in range(n):
        for j in range(i + 1, n):
            w = float(sim_matrix[i, j])
            if w >= 0.70:
                duplicates.append((candidate_ids[i], candidate_ids[j], round(w, 3)))

    # I save the graph image inside static so HTML can display it
    img_path = os.path.join(STATIC_DIR, "candidate_graph.png")
    plt.figure(figsize=(8, 5))
    pos = nx.spring_layout(G, seed=42)

    nx.draw_networkx_nodes(G, pos, node_size=700)
    nx.draw_networkx_labels(G, pos)

    weights = [G[u][v]["weight"] for u, v in G.edges()]
    if weights:
        max_w = max(weights)
        widths = [(w / max_w) * 4 for w in weights]
        nx.draw_networkx_edges(G, pos, width=widths, alpha=0.7)

    plt.axis("off")
    plt.tight_layout()
    plt.savefig(img_path, dpi=150)
    plt.close()

    # I return metrics in a template-friendly list (Task 3-C display)
    metrics_rows = []
    for cid in candidate_ids:
        metrics_rows.append({
            "candidate_id": cid,
            "pagerank": float(pagerank.get(cid, 0)),
            "degree_centrality": float(degree_c.get(cid, 0)),
            "betweenness_centrality": float(between_c.get(cid, 0)),
            "closeness_centrality": float(close_c.get(cid, 0)),
        })
    metrics_rows = sorted(metrics_rows, key=lambda x: x["pagerank"], reverse=True)

    return {
        "threshold": threshold,
        "graph_image": "candidate_graph.png",
        "metrics": metrics_rows,
        "outliers": outliers,
        "duplicates": duplicates
    }


# RAG chunking + retrieval (Task 3-D)
def chunk_words(text, chunk_size=450, overlap=80):
    # Task 3-D requires chunking 300–600 tokens with 50–100 overlap.
    # I approximate tokens ≈ words for implementation simplicity.
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(len(words), start + chunk_size)
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = max(0, end - overlap)
    return chunks


def build_page_chunks(pages, chunk_size=450, overlap=80):
    # Edit: I chunk per-page and store the page number with each chunk.
    # This removes the need for approximate chunk->page mapping later.
    chunks = []
    for p in pages:
        page_num = p["page"]
        page_clean = clean_text(p["text"] or "")
        for ch in chunk_words(page_clean, chunk_size=chunk_size, overlap=overlap):
            if ch.strip():
                chunks.append({"page": page_num, "text": ch})
    return chunks


def retrieve_evidence_tfidf(query, shortlist, pages_map, top_total=12):
    # I retrieve top evidence chunks using TF-IDF similarity (fallback if SentenceTransformer fails)
    query_clean = clean_text(query)
    q_vec = vectorizer.transform([query_clean])

    scored = []
    for cand in shortlist:
        cid = cand["candidate_id"]
        pages = pages_map.get(cid, [])

        page_chunks = build_page_chunks(pages, chunk_size=450, overlap=80)
        if not page_chunks:
            continue

        texts = [c["text"] for c in page_chunks]
        chunk_vecs = vectorizer.transform(texts)
        sims = cosine_similarity(q_vec, chunk_vecs).ravel()

        for i in range(len(texts)):
            if sims[i] > 0:
                scored.append((float(sims[i]), cid, page_chunks[i]["page"], texts[i]))

    scored.sort(key=lambda x: x[0], reverse=True)
    scored = scored[:top_total]

    evidence_lines = []
    for score, cid, page_num, chunk in scored:
        evidence_lines.append(f"({cid}, {page_num}, \"{chunk[:140]}\")")

    return evidence_lines


def retrieve_evidence_semantic(query, shortlist, pages_map, top_total=12):
    # Task 3-D retrieval using SentenceTransformer embeddings (all-MiniLM-L6-v2)
    # If SentenceTransformer is not available, I fall back to TF-IDF retrieval.
    if not HAS_SENTENCE_MODEL:
        return retrieve_evidence_tfidf(query, shortlist, pages_map, top_total=top_total)

    query_clean = clean_text(query)
    q_emb = SENTENCE_MODEL.encode(query_clean, convert_to_tensor=True)

    scored = []
    for cand in shortlist:
        cid = cand["candidate_id"]
        pages = pages_map.get(cid, [])

        page_chunks = build_page_chunks(pages, chunk_size=450, overlap=80)
        if not page_chunks:
            continue

        texts = [c["text"] for c in page_chunks]
        c_embs = SENTENCE_MODEL.encode(texts, convert_to_tensor=True)
        sims = util.cos_sim(q_emb, c_embs).cpu().numpy().ravel()

        for i in range(len(texts)):
            if sims[i] > 0:
                scored.append((float(sims[i]), cid, page_chunks[i]["page"], texts[i]))

    scored.sort(key=lambda x: x[0], reverse=True)
    scored = scored[:top_total]

    evidence_lines = []
    for score, cid, page_num, chunk in scored:
        evidence_lines.append(f"({cid}, {page_num}, \"{chunk[:140]}\")")

    return evidence_lines


# Gemini answering (Task 3-D)
GEMINI_MODEL = "models/gemini-flash-latest"


def ask_gemini_with_evidence(question, evidence_lines):
    # I send only the retrieved evidence to Gemini (RAG verification requirement).
    # If no evidence supports the answer, the system must respond: Not found in CV.
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key == "":
        return "Gemini is not configured. Set GEMINI_API_KEY in your environment variables."

    try:
        from google import genai
        client = genai.Client(api_key=api_key)

        prompt = (
            "Answer only using the evidence below. "
            "If the answer is not supported, reply exactly: Not found in CV.\n\n"
            "Evidence:\n" + "\n".join(evidence_lines) + "\n\n"
            "Question: " + question + "\n"
            "Answer with citations exactly like: (CandidateID, Page, short quote)"
        )

        resp = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return (resp.text or "").strip()

    except Exception as e:
        return f"Gemini error: {e}"


def enforce_citations_or_fail(answer: str):
    # Task 3-D requires mandatory citation format: (CandidateID, Page, short quote)
    # So if Gemini returns an answer without citations, I force the correct behavior.
    if not answer:
        return "Not found in CV.", "No supporting evidence retrieved."
    if answer.strip() == "Not found in CV.":
        return "Not found in CV.", "No supporting evidence retrieved."
    if not CITATION_RE.search(answer):
        return "Not found in CV.", "No supporting evidence retrieved."
    return answer, ""


def generate_interview_questions_rag(shortlist, pages_map, vacancy_title, vacancy_skills):
    """
    Task 3-D requirement:
    - Tailored interview questions per shortlisted candidate
    - Derived from vacancy requirements + candidate CV content
    - Each question must include supporting evidence in citation format: (CandidateID, Page, "short quote")
    """

    questions_map = {}
    vacancy_focus = " ".join([vacancy_title] + vacancy_skills[:10]).strip()

    for cand in shortlist:
        cid = cand["candidate_id"]
        matched = cand.get("matched_skills", [])
        missing = cand.get("missing_skills", [])

        # Helper: retrieve evidence for a specific skill (or vacancy focus)
        def get_evidence_for(query_text, top_total=6):
            lines = retrieve_evidence_semantic(
                query=query_text,
                shortlist=[cand],
                pages_map=pages_map,
                top_total=top_total
            )
            return lines[0] if lines else f"({cid}, 1, \"Not found\")"

        qs = []

        # 1) Matched-skill questions (depth)
        for s in matched[:3]:
            ev = get_evidence_for(f"{s} project experience {vacancy_focus}")
            qs.append({
                "q": f"Tell me about your experience with {s}. What exactly did you build or do, and what was the outcome?",
                "e": ev
            })

        # 2) Missing-skill questions (gap handling)
        for s in missing[:2]:
            ev = get_evidence_for(vacancy_focus)  # still cite CV context
            qs.append({
                "q": f"This role requires {s}. If you started next week, how would you learn it or apply it in your first month?",
                "e": ev
            })

        # 3) One role scenario question anchored to vacancy
        if vacancy_skills:
            core = vacancy_skills[0]
            ev = get_evidence_for(f"{core} {vacancy_focus}")
            qs.append({
                "q": f"Imagine we give you a real task involving {core}. Walk me through your approach step-by-step.",
                "e": ev
            })

        # If nothing generated, still return something compliant
        if not qs:
            ev = get_evidence_for(vacancy_focus)
            qs = [{
                "q": "Your CV has limited technical details. Can you describe your most relevant project for this vacancy and your role in it?",
                "e": ev
            }]

        questions_map[cid] = qs

    return questions_map


# Routes
@app.route("/", methods=["GET", "POST"])
def home():
    # This route runs the full pipeline:
    # - Text mining (vacancy + CVs)
    # - Data mining (cluster assignment + scoring + shortlist)
    # - Graph mining (candidate similarity graph + metrics)
    result = None

    # If user refreshes, I re-show the last run (so results do not disappear)
    if request.method == "GET":
        last_id = session.get("last_run_id", "")
        if last_id and last_id in LAST_RUN:
            result = LAST_RUN[last_id]["result"]
        return render_template("home.html", result=result, chat_error=None)

    # POST: new analysis run
    run_id = str(uuid.uuid4())

    vacancy_title = request.form.get("vacancy_title", "")
    vacancy_description = request.form.get("vacancy_description", "")

    # Task 3-A: preprocess vacancy + vectorize using saved TF-IDF
    vacancy_clean = clean_text(vacancy_title + " " + vacancy_description)

    # Keywords + skills for display
    vacancy_keywords = top_keywords_from_text(vacancy_clean, top_n=15)
    vacancy_skills = extract_vocab_skills_from_text(vacancy_clean)

    # Task 3-B: classify vacancy to a cluster (DBSCAN workaround by keyword overlap)
    # Edit: use vacancy_keywords for clustering (real keywords), but still display vacancy_skills as "skills".
    cluster_id, cluster_label, cluster_top_kw, cluster_overlap = classify_vacancy_cluster(vacancy_keywords)

    # I accept up to 10 uploaded CV PDFs
    files = request.files.getlist("cv_files")
    files = [f for f in files if f and f.filename][:10]

    candidate_ids = []
    candidate_clean_list = []
    candidate_skills_list = []
    candidate_pages_map = {}
    candidates = []

    for idx, f in enumerate(files, start=1):
        cid = f"C{idx}"
        candidate_ids.append(cid)

        filename = secure_filename(f.filename)

        # I add a unique prefix so two files with the same name do not overwrite each other
        unique_name = f"{run_id[:8]}_{idx}_{filename}"
        path = os.path.join(UPLOAD_DIR, unique_name)
        f.save(path)

        # Task 3-A: extract CV text per page + evidence snippets
        pages = extract_pdf_pages(path)
        combined_text = " ".join([p["text"] for p in pages])
        combined_clean = clean_text(combined_text)

        cv_skills = extract_vocab_skills_from_text(combined_clean)
        evidence = evidence_snippets_for_keywords(pages, cv_skills[:12], max_items=8)

        candidate_clean_list.append(combined_clean)
        candidate_skills_list.append(cv_skills)
        candidate_pages_map[cid] = pages

        candidates.append({
            "candidate_id": cid,
            "filename": filename,
            "skills": cv_skills,
            "evidence": evidence
        })

    # Task 3-B: scoring + shortlisting
    shortlist = []
    if candidate_ids:
        scores = candidate_scores(vacancy_clean, candidate_clean_list, vacancy_skills, candidate_skills_list)
        for i in range(len(candidates)):
            candidates[i].update(scores[i])

        candidates = sorted(candidates, key=lambda x: x["final_score"], reverse=True)
        shortlist = candidates[:5]

    # Task 3-C: graph building + visualization + metrics
    graph_info = None
    if len(candidate_ids) > 1:
        graph_info = build_candidate_graph(candidate_ids, candidate_clean_list)

    # Task 3-D: interview questions (RAG evidence-linked)
    interview_questions = {}
    if shortlist:
        interview_questions = generate_interview_questions_rag(
            shortlist=shortlist,
            pages_map=candidate_pages_map,
            vacancy_title=vacancy_title,
            vacancy_skills=vacancy_skills
        )

    result = {
        "run_id": run_id,
        "vacancy_title": vacancy_title,
        "vacancy_description": vacancy_description,
        "vacancy_keywords": vacancy_keywords,
        "vacancy_skills": vacancy_skills,

        "cluster_id": cluster_id,
        "cluster_label": cluster_label,
        "cluster_overlap": cluster_overlap,
        "cluster_top_keywords": cluster_top_kw[:15],

        "candidates": candidates,
        "shortlist": shortlist,
        "graph": graph_info,

        # Task 3-D requirement: tailored interview questions per shortlisted candidate
        "interview_questions": interview_questions,
    }

    # Store results so the chat route can reuse without rerunning everything
    LAST_RUN[run_id] = {"result": result, "pages_map": candidate_pages_map}

    # Edit: trim old runs to prevent memory growth
    if len(LAST_RUN) > MAX_RUNS_STORED:
        # delete oldest inserted run (Python 3.7+ keeps dict insertion order)
        oldest_key = next(iter(LAST_RUN.keys()))
        del LAST_RUN[oldest_key]

    # Store last run in session so chat can find it
    session["last_run_id"] = run_id

    return render_template("home.html", result=result, chat_error=None)


@app.route("/chat", methods=["POST"])
def chat():
    # This route is the evidence-based chatbot (Task 3-D)
    # it only works after shortlisting .
    query = (request.form.get("query", "") or "").strip()
    run_id = (request.form.get("run_id", "") or "").strip()

    # Fallback to session if run_id is missing
    if run_id == "":
        run_id = session.get("last_run_id", "")

    if not query:
        return render_template("home.html", result=None, chat_error="Please enter a question.")

    if run_id not in LAST_RUN:
        return render_template("home.html", result=None, chat_error="Analyze vacancy and CVs first.")

    saved = LAST_RUN[run_id]
    result = saved["result"]
    pages_map = saved["pages_map"]

    shortlist = result.get("shortlist", [])
    if not shortlist:
        return render_template("home.html", result=result, chat_error="Shortlist is empty. Upload CVs and analyze first.")

    # Task 3-D: evidence retrieval first (top 8–15 chunks; I use 12)
    try:
        evidence_lines = retrieve_evidence_semantic(query, shortlist, pages_map, top_total=12)
    except Exception as e:
        # If retrieval fails, I must still show "No supporting evidence retrieved."
        result["chat_query"] = query
        result["chat_answer"] = f"Retrieval error: {e}"
        result["chat_note"] = "No supporting evidence retrieved."
        result["chat_evidence_preview"] = []
        LAST_RUN[run_id]["result"] = result
        session["last_run_id"] = run_id
        return render_template("home.html", result=result, chat_error=None)

    # If no evidence supports the query, required behavior:
    # - answer: "Not found in CV."
    # - note: "No supporting evidence retrieved."
    if not evidence_lines:
        chat_answer = "Not found in CV."
        chat_note = "No supporting evidence retrieved."
    else:
        # Submit only evidence lines to Gemini
        chat_answer_raw = ask_gemini_with_evidence(query, evidence_lines)
        chat_answer, chat_note = enforce_citations_or_fail(chat_answer_raw)

        # If enforcement fails, I still keep the evidence preview for transparency.
        # chat_note is already set properly.

    # Attach chat output to the same result so the page keeps state
    result["chat_query"] = query
    result["chat_answer"] = chat_answer
    result["chat_note"] = chat_note
    result["chat_evidence_preview"] = evidence_lines[:10]

    LAST_RUN[run_id]["result"] = result
    session["last_run_id"] = run_id

    return render_template("home.html", result=result, chat_error=None)


if __name__ == "__main__":
    # I disable reloader to avoid Windows socket errors during Flask run
    app.run(debug=True, use_reloader=False)
