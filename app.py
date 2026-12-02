"""ExpertBench: turn expert documents into a verified benchmark and rank open vs closed models on it."""
import json, os, re, time, uuid, difflib, random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import streamlit as st
from openai import OpenAI

DATA = Path("data"); DATA.mkdir(exist_ok=True)
STATE_FILE = DATA / "state.json"

PROVIDERS = {
    "nebius": {"base_url": "https://api.tokenfactory.nebius.com/v1/", "env": "NEBIUS_API_KEY"},
    "openai": {"base_url": None, "env": "OPENAI_API_KEY"},
    "anthropic": {"base_url": "https://api.anthropic.com/v1/", "env": "ANTHROPIC_API_KEY"},
}

# ---------- state ----------
SEED_FILE = Path(__file__).with_name("seed_state.json")
EMPTY = {"docs": [], "items": [], "runs": [], "gen_stats": []}

def secret(name):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, "")

# Admin (the demo owner) edits the shared demo; every other visitor works on a private copy that resets on refresh.
ADMIN = bool(secret("ADMIN_KEY")) and st.query_params.get("admin") == secret("ADMIN_KEY")

def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    if SEED_FILE.exists():
        return json.loads(SEED_FILE.read_text())
    return json.loads(json.dumps(EMPTY))

def save_state():
    if ADMIN:
        STATE_FILE.write_text(json.dumps(st.session_state.S, indent=1))

if "S" not in st.session_state:
    st.session_state.S = load_state()
S = st.session_state.S

@st.cache_resource
def client(provider):
    p = PROVIDERS[provider]
    return OpenAI(api_key=secret(p["env"]), base_url=p["base_url"])

def call(model_ref, messages, max_tokens=1500, temperature=0.2, json_mode=False):
    """model_ref = 'provider:model'. Returns text, usage dict, seconds."""
    provider, model = model_ref.split(":", 1)
    kw = dict(model=model, messages=messages, max_tokens=max_tokens)
    if provider != "anthropic":  # newer Claude models reject temperature
        kw["temperature"] = temperature
    if json_mode and provider != "anthropic":
        kw["response_format"] = {"type": "json_object"}
    t = time.time()
    r, last = None, None
    for attempt in range(6):
        try:
            r = client(provider).chat.completions.create(**kw); break
        except Exception as e:
            status = getattr(e, "status_code", None); last = e
            if status == 400 and "temperature" in str(getattr(e, "body", "") or e) and "temperature" in kw:
                kw.pop("temperature", None); continue
            if json_mode and status in (400, 422) and "response_format" in kw:  # model may not support it
                kw.pop("response_format", None); continue
            if status in (408, 409, 429, 500, 502, 503, 504, 529) or status is None:
                time.sleep(min(2 ** attempt + random.random(), 20)); continue
            break
    if r is None:
        status = getattr(last, "status_code", None)
        body = getattr(last, "body", None) or getattr(last, "message", "") or str(last)
        raise RuntimeError(f"{model_ref} -> HTTP {status}: {str(body)[:400]}")
    dt = time.time() - t
    u = r.usage
    msg = r.choices[0].message
    text = msg.content or ""
    if not text.strip():  # reasoning models may put everything in reasoning_content
        text = getattr(msg, "reasoning_content", None) or (getattr(msg, "model_extra", None) or {}).get("reasoning_content") or ""
    return text, {"in": u.prompt_tokens if u else 0, "out": u.completion_tokens if u else 0}, dt

def cost(model_ref, usage):
    p = S.get("prices", {}).get(model_ref, [0, 0])  # USD per 1M tokens in/out
    return usage["in"] / 1e6 * p[0] + usage["out"] / 1e6 * p[1]

def parse_json(text):
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else {}

# ---------- documents ----------
def extract_text(f):
    if f.name.lower().endswith(".docx"):
        import docx
        d = docx.Document(f)
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return "\n".join(parts)
    if f.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(f).pages)
    return f.read().decode("utf-8", errors="ignore")

def chunks(text, size=3500, overlap=300):
    out, i = [], 0
    while i < len(text):
        out.append(text[i:i + size]); i += size - overlap
    return [c for c in out if len(c.strip()) > 400]

GEN_PROMPT = """You are building a hard expert benchmark from a domain document.
The model being tested WILL see the passage below, so pure lookup questions are worthless.
Write {n} questions that require REASONING on top of the passage: a calculation using numbers from it,
a consequence of a change ("if X were doubled, what happens to Y"), choosing between options the passage
discusses and why, unit conversions, or spotting which stated cause explains an observed effect.
Each question must have ONE checkable answer that an expert can verify from the passage plus standard
domain knowledge. Prefer numeric answers (with units). Do not say "the passage" in the question;
refer to "the design", "the report" or "the system" instead.

Return JSON: {{"items": [{{
 "question": str,
 "answer_type": "numeric" | "choice" | "short",
 "answer": str,               # numeric: number only; choice: the letter; short: the reference answer
 "unit": str,                 # numeric only, else ""
 "tolerance_pct": number,     # numeric only, typical 2-5
 "choices": [str],            # choice only, 4 options prefixed "A) ", "B) "...
 "rubric": str,               # short only: what a correct answer must contain
 "topic": str,                # 1-3 words
 "source_quote": str,         # exact sentence(s) from the passage the reasoning starts from
 "reasoning": str             # 1-3 lines: how the answer follows
}}]}}

PASSAGE:
{passage}"""

BRIEF_PROMPT = """You are building an expert benchmark for a professional field. There are no source documents;
the expert described their field below. Write {n} hard, realistic questions of the kind this expert solves at work,
each with ONE checkable answer you are confident in. Prefer numeric answers (with units) and reasoning questions.
Vary the topics. An expert will check every answer, so state assumptions inside the question.

Return JSON: {{"items": [{{"question": str, "answer_type": "numeric"|"choice"|"short", "answer": str, "unit": str,
 "tolerance_pct": number, "choices": [str], "rubric": str, "topic": str,
 "source_quote": str   # one-line justification of the answer (formula or reasoning)
}}]}}

EXPERT BRIEF:
{brief}"""

def generate_from_brief(brief, gen_model, n):
    batches = [min(8, n - i) for i in range(0, n, 8)]
    def one(k):
        txt, usage, dt = call(gen_model, [{"role": "user", "content": BRIEF_PROMPT.format(n=k, brief=brief)}],
                              max_tokens=10000, temperature=0.7, json_mode=True)
        try: items = parse_json(txt).get("items", [])
        except Exception: items = []
        for it in items:
            it.update(id=uuid.uuid4().hex[:8], doc="expert brief", generator=gen_model,
                      grounded=None, status="pending", edited=False)
        return items, usage, dt
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, batches))
    items = [i for r in res for i in r[0]]
    S["gen_stats"].append({"generator": gen_model, "doc": "expert brief", "items": len(items), "grounded": None,
                           "cost": sum(cost(gen_model, r[1]) for r in res), "seconds": sum(r[2] for r in res)})
    return items

def quote_supported(quote, passage):
    if not quote: return False
    q = " ".join(quote.split()).lower(); p = " ".join(passage.split()).lower()
    if q in p: return True
    m = difflib.SequenceMatcher(None, q, p).find_longest_match(0, len(q), 0, len(p))
    return m.size >= 0.6 * len(q)

def generate(doc, gen_model, per_chunk, max_chunks):
    cs = chunks(doc["text"])[:max_chunks]
    def one(c):
        try:
            txt, usage, dt = call(gen_model, [{"role": "user", "content": GEN_PROMPT.format(n=per_chunk, passage=c)}],
                                  max_tokens=8000, json_mode=True)
        except Exception as e:
            return [], {"in": 0, "out": 0, "error": str(e)}, 0
        try:
            items = parse_json(txt).get("items", [])
        except Exception:
            items = []
        out = []
        for it in items:
            it.update(id=uuid.uuid4().hex[:8], doc=doc["name"], generator=gen_model, context=c,
                      grounded=quote_supported(it.get("source_quote", ""), c), status="pending", edited=False)
            out.append(it)
        return out, usage, dt
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, cs))
    errs = [r[1].get('error') for r in res if r[1].get('error')]
    if errs: st.warning(f"{len(errs)} of {len(cs)} chunks failed for {doc['name']}: {errs[0][:200]}")
    items = [i for r in res for i in r[0]]
    S["gen_stats"].append({"generator": gen_model, "doc": doc["name"], "items": len(items),
                           "grounded": sum(i["grounded"] for i in items),
                           "cost": sum(cost(gen_model, r[1]) for r in res),
                           "seconds": sum(r[2] for r in res)})
    return items

# ---------- answering and grading ----------
def find_context(it):
    if it.get("context"): return it["context"]
    doc = next((d for d in S["docs"] if d["name"] == it.get("doc")), None)
    if not doc: return ""
    cs = chunks(doc["text"])
    best = max(cs, key=lambda c: difflib.SequenceMatcher(None, it.get("source_quote", "")[:300].lower(), c.lower()).find_longest_match(0, min(300, len(it.get("source_quote", ""))), 0, len(c)).size, default="")
    return best

def ask_prompt(it, open_book=True):
    q = it["question"]
    ctx = find_context(it) if open_book and it.get("grounded") is not None else ""
    if ctx:
        q = f"Use the following technical document excerpt.\n<document>\n{ctx}\n</document>\n\n{q}"
    if it["answer_type"] == "choice":
        q += "\n" + "\n".join(it.get("choices", [])) + "\nAnswer with the letter only on the last line as 'ANSWER: X'."
    elif it["answer_type"] == "numeric":
        q += f"\nGive your final answer on the last line as 'ANSWER: <number>' in {it.get('unit') or 'the natural unit'}."
    else:
        q += "\nBe concise. Put your final answer on the last line as 'ANSWER: ...'."
    return [{"role": "system", "content": "You are a domain expert. Think briefly, then answer."},
            {"role": "user", "content": q}]

def final_answer(text):
    m = re.findall(r"ANSWER:\s*(.+)", text)
    return (m[-1] if m else text.strip().splitlines()[-1] if text.strip() else "").strip()

def to_num(s):
    m = re.search(r"-?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?", s.replace(",", "") if s.count(",") and "." in s else s.replace(",", "."))
    return float(m.group(0)) if m else None

def grade(it, ans, judge_model):
    t = it["answer_type"]
    if t == "numeric":
        a, ref = to_num(ans), to_num(str(it["answer"]))
        if a is None or ref is None: return 0.0, "unparsed"
        tol = float(it.get("tolerance_pct") or 3) / 100
        return (1.0 if abs(a - ref) <= tol * max(abs(ref), 1e-12) else 0.0), "auto"
    if t == "choice":
        m = re.search(r"\b([A-E])\b", ans.upper())
        return (1.0 if m and m.group(1) == str(it["answer"]).strip().upper()[:1] else 0.0), "auto"
    txt, _, _ = call(judge_model, [{"role": "user", "content":
        f"Question: {it['question']}\nReference answer: {it['answer']}\nRubric: {it.get('rubric','')}\n"
        f"Candidate answer: {ans}\nIs the candidate correct per the rubric? Reply JSON {{\"score\": 0 or 1, \"why\": str}}"}],
        max_tokens=1500, temperature=0, json_mode=True)
    try:
        return float(parse_json(txt).get("score", 0)), "judge"
    except Exception:
        return 0.0, "judge-error"

def run_bench(models, items, judge_model, open_book=True):
    run_id = time.strftime("%H:%M:%S")
    jobs = [(m, it) for m in models for it in items]
    def one(job):
        m, it = job
        try:
            txt, usage, dt = call(m, ask_prompt(it, open_book), max_tokens=4000)
            ans = final_answer(txt)
            score, how = grade(it, ans, judge_model)
            return dict(run=run_id, model=m, item=it["id"], topic=it.get("topic", ""), score=score, how=how,
                        answer=ans[:300], seconds=dt, cost=cost(m, usage), tok_in=usage["in"], tok_out=usage["out"])
        except Exception as e:
            return dict(run=run_id, model=m, item=it["id"], topic=it.get("topic", ""), score=0.0, how=f"error: {e}"[:200],
                        answer="", seconds=0, cost=0, tok_in=0, tok_out=0)
    prog = st.progress(0.0)
    out = []
    with ThreadPoolExecutor(5) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            out.append(r); prog.progress((i + 1) / len(jobs))
    return out

# ---------- UI ----------
st.set_page_config(page_title="ExpertBench", layout="wide")
if st.query_params.get("snapshot") == "1":  # export for the demo seed (no document text)
    snap = {k: v for k, v in S.items() if k != "docs"}
    snap["items"] = [{k: v for k, v in i.items() if k != "context"} for i in S["items"]]
    st.code(json.dumps(snap, separators=(",", ":")), language=None, wrap_lines=True)
    st.stop()
st.markdown("""
<style>
  .block-container { padding-top: 2.2rem; max-width: 1200px; }
  .eb-hero { display:flex; align-items:baseline; gap:18px; margin-bottom: 4px; }
  .eb-hero h1 { font-size: 2.6rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; }
  .eb-hero .pill { background:#fdecea; color:#c0392b; font-weight:700; font-size:.8rem; padding:4px 10px; border-radius:999px; }
  .eb-sub { color:#5b6170; font-size:1.05rem; margin-bottom: 1.2rem; }
  div[data-testid="stMetric"] { background:#fff; border:1px solid #e6e3dc; border-radius:14px; padding:16px 18px; }
  div[data-testid="stMetricValue"] { font-weight:800; }
  div[data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-radius:14px; }
  button[data-baseweb="tab"] p { font-size: 1rem; font-weight: 600; }
  .stButton > button { border-radius: 10px; font-weight: 600; }
  #MainMenu, footer { visibility: hidden; }
</style>
<div class="eb-hero"><h1>ExpertBench</h1><span class="pill">open models on Nebius Token Factory</span></div>
<div class="eb-sub">Your expertise, turned into a private benchmark. Find the model that actually works on your work, and what it costs.</div>
""", unsafe_allow_html=True)
if ADMIN:
    st.success("Admin mode: your changes update the shared demo that everyone sees.")
else:
    st.info("You are looking at a demo workspace. Feel free to try everything: your changes are private to you and reset when you refresh.")

with st.sidebar:
    st.subheader("Models")
    if st.button("Load Nebius model list"):
        try:
            S["nebius_models"] = sorted(m.id for m in client("nebius").models.list().data); save_state()
        except Exception as e:
            st.error(e)
    neb = [f"nebius:{m}" for m in S.get("nebius_models", [])]
    if "4-5" in S.get("closed", "") or "gpt-4.1" in S.get("closed", ""):  # migrate old default
        S["closed"] = "anthropic:claude-sonnet-5-5"
    extra = st.text_input("Closed baselines (comma separated)", S.get("closed", "anthropic:claude-sonnet-5-5"))
    S["closed"] = extra
    closed = [x.strip() for x in extra.split(",") if x.strip()]
    all_models = neb + closed
    def pick(ms):
        for key in ("nemotron-3.5-super", "nemotron-super", "super", "nemotron"):
            for i, m in enumerate(ms):
                ml = m.lower()
                if "nemotron" in ml and key in ml and "embed" not in ml: return i
        return 0
    gen_model = st.selectbox("Generator (writes the benchmark)", all_models, index=pick(all_models) if all_models else None)
    judge_model = st.selectbox("Judge (grades short answers)", all_models, index=pick(all_models) if all_models else None)
    st.subheader("Prices (USD per 1M tokens: in, out)")
    prices = S.setdefault("prices", {})
    # Nebius prices read from the Token Factory console (eu-north1), USD per 1M tokens in/out
    DEFAULT_PRICES = {"nemotron-3.5-super-vl": [0.30, 0.90], "deepseek-v4.1-flash-1017-fast": [0.60, 2.40],
                      "deepseek-v4.1-flash-1017": [0.30, 1.20], "kimi-k3.1-pro": [2.00, 10.00], "glm-5.4": [1.40, 4.40],
                      "claude-sonnet-5-5": [2.0, 10.0], "claude-opus-5-5": [4.0, 20.0]}
    for m in all_models:
        if m not in prices or prices[m] == [0, 0] or prices[m] == [0.0, 0.0]:
            for k, v in DEFAULT_PRICES.items():
                if k in m.lower(): prices[m] = v
    for m in sorted(set([gen_model, judge_model] + S.get("bench_models", []) + closed) - {None}):
        v = st.text_input(m, ",".join(str(x) for x in prices.get(m, [0, 0])), key=f"p_{m}")
        try: prices[m] = [float(x) for x in v.split(",")][:2]
        except Exception: pass
    if st.button("Save settings"): save_state()

tab0, tab1, tab2, tab3, tab4 = st.tabs(["Pitch", "1 Sources", "2 Run models", "3 Expert review", "4 Leaderboard"])

with tab0:
    import streamlit.components.v1 as components
    components.html(Path(__file__).with_name("pitch.html").read_text(encoding="utf-8"), height=690)
    st.caption("Click the slide or use the arrows. The live demo is in tabs 1 to 4.")

with tab1:
    with st.expander("No documents? Describe your field instead"):
        brief = st.text_area("Your field and the tasks you solve (a few lines)", S.get("brief", ""), height=120)
        n_brief = st.number_input("Number of questions", 4, 80, 16)
        if brief and gen_model and st.button("Generate from brief"):
            S["brief"] = brief
            with st.spinner("Writing questions..."):
                S["items"] += generate_from_brief(brief, gen_model, n_brief)
            save_state(); st.success(f"{len(S['items'])} items in the pool")
    files = st.file_uploader("Expert documents (PDF, Word, MD, TXT)", accept_multiple_files=True)
    if files:
        have = {d["name"] for d in S["docs"]}
        new = [f for f in files if f.name not in have]
        for f in new:
            S["docs"].append({"name": f.name, "text": extract_text(f)})
        if new:
            save_state(); st.success(f"Added {len(new)} document(s). Now click Generate.")
    # drop duplicates left from earlier sessions
    seen, uniq = set(), []
    for d in S["docs"]:
        if d["name"] not in seen: seen.add(d["name"]); uniq.append(d)
    S["docs"] = uniq
    for d in S["docs"]:
        st.write(f"**{d['name']}** · {len(d['text']):,} chars · {len(chunks(d['text']))} chunks")
    if S["docs"] and st.button("Clear documents"):
        S["docs"] = []; save_state(); st.rerun()
    c1, c2 = st.columns(2)
    per_chunk = c1.number_input("Questions per chunk", 1, 8, 3)
    max_chunks = c2.number_input("Max chunks per document", 1, 40, 6)
    if S["docs"] and gen_model and st.button(f"Generate benchmark with {gen_model}", type="primary"):
        with st.spinner("Writing questions..."):
            try:
                for d in S["docs"]:
                    S["items"] += generate(d, gen_model, per_chunk, max_chunks)
                save_state(); st.success(f"{len(S['items'])} items in the pool")
            except Exception as e:
                st.error(f"Generation failed: {e}")
    if S["items"] and st.button(f"Clear all {len(S['items'])} questions and runs"):
        S["items"], S["runs"], S["gen_stats"], S["verdicts"] = [], [], [], {}; save_state(); st.rerun()
    if st.button("Test generator with a one-line call"):
        try:
            txt, u, dt = call(gen_model, [{"role": "user", "content": "Reply with the word OK."}], max_tokens=600)
            st.success(f"{gen_model} answered '{txt.strip()}' in {dt:.1f}s ({u})")
        except Exception as e:
            st.error(str(e))
    if S["gen_stats"]:
        st.subheader("Generator stats")
        st.dataframe(pd.DataFrame(S["gen_stats"]), width="stretch")

LABELS = "ABCDEFGH"

def latest_run():
    return S["runs"][-1]["run"] if S["runs"] else None

def run_rows(run):
    return [r for r in S["runs"] if r["run"] == run]

def final_score(run, r):
    v = S.setdefault("verdicts", {}).get(run, {}).get(r["item"], {})
    return v.get(r["model"], r["score"])

def item_state(run, it, rows):
    """auto = every model agreed with the reference; dispute = needs the expert; verified = expert done."""
    if it["status"] == "rejected": return "rejected"
    if it.get("verified_run") == run: return "verified"
    if it.get("grounded") is False: return "dispute"  # cited quote not found in the document: the expert must check it
    rs = [r for r in rows if r["item"] == it["id"] and not str(r.get("how", "")).startswith("error")]
    if rs and all(r["score"] == 1 for r in rs): return "auto"
    return "dispute"

with tab2:
    pool = [i for i in S["items"] if i["status"] != "rejected"]
    RECOMMENDED = ["nemotron-3.5-super-vl", "deepseek-v4.1-flash-1017", "kimi-k3.1-pro", "glm-5.4"]
    if st.button("Use recommended lineup (4 open models + closed baselines)"):
        lineup = []
        for pat in RECOMMENDED:
            hit = [m for m in neb if pat in m.lower() and not m.lower().endswith("-fast")]
            if hit: lineup.append(sorted(hit, key=len)[0])
        lineup += [c for c in closed if secret(PROVIDERS[c.split(":")[0]]["env"])]
        S["bench_models"] = lineup; save_state(); st.session_state["bm"] = lineup; st.rerun()
    if "bm" not in st.session_state:
        st.session_state["bm"] = [m for m in S.get("bench_models", []) if m in all_models]
    st.session_state["bm"] = [m for m in st.session_state["bm"] if m in all_models]
    bench_models = st.multiselect("Models to compare", all_models, key="bm")
    S["bench_models"] = bench_models
    open_book = st.toggle("Open book: each model gets the source passage (how teams actually use models on their documents)", value=True)
    st.write(f"{len(pool)} questions × {len(bench_models)} models = {len(pool)*len(bench_models)} answers")
    if bench_models and st.button("Test each model (one short call)"):
        for m in bench_models:
            try:
                txt, u, dt = call(m, [{"role": "user", "content": "Reply with the word OK."}], max_tokens=600)
                st.success(f"{m}: '{txt.strip()[:40]}' in {dt:.1f}s")
            except Exception as e:
                st.error(f"{m}: {e}")
    if pool and bench_models and st.button("Run all models", type="primary"):
        S["runs"] += run_bench(bench_models, pool, judge_model, open_book); save_state()
        st.success("Done. Go to 3 Expert review.")
    if S["runs"] and bench_models and st.button("Re-run only the selected models into the latest run"):
        last = S["runs"][-1]["run"]
        new = run_bench(bench_models, pool, judge_model, open_book)
        for r in new: r["run"] = last
        S["runs"] = [r for r in S["runs"] if not (r["run"] == last and r["model"] in bench_models)] + new
        save_state(); st.success("Merged into the latest run.")

with tab3:
    run = latest_run()
    if not run:
        st.info("Run the models first.")
    else:
        rows = run_rows(run)
        items = [i for i in S["items"] if any(r["item"] == i["id"] for r in rows)]
        states = {i["id"]: item_state(run, i, rows) for i in items}
        n_auto = sum(v == "auto" for v in states.values()); n_disp = sum(v == "dispute" for v in states.values())
        n_ver = sum(v == "verified" for v in states.values())
        c1, c2, c3 = st.columns(3)
        c1.metric("Settled automatically", n_auto, "citation found and all models matched the reference")
        c2.metric("Need the expert", n_disp)
        c3.metric("Expert verified", n_ver)
        st.caption("Answers are shown blind (Model A, B, ...) in a different order for every question, so brand cannot bias the verdict.")
        for it in [i for i in items if states[i["id"]] == "dispute"][:6]:
            rs = [r for r in rows if r["item"] == it["id"]]
            rng = __import__("random").Random(it["id"]); rng.shuffle(rs)
            with st.container(border=True):
                st.caption(f"{it['doc']} · {it.get('topic','')} · {it['answer_type']}")
                if it.get("grounded") is False:
                    st.warning("Citation check failed: the quote this question is based on was not found in the document. Check the question and the reference answer, or drop it.")
                st.markdown(f"**{it['question']}**")
                if it["answer_type"] == "choice": st.write("\n".join(it.get("choices", [])))
                ref = st.text_input("Reference answer (fix it if it is wrong)", str(it["answer"]), key=f"ref_{it['id']}")
                with st.expander("Source and reasoning"):
                    st.write(it.get("source_quote", "")); st.caption(it.get("reasoning", ""))
                marks = {}
                for k, r in enumerate(rs):
                    a, b = st.columns([5, 1])
                    a.markdown(f"**Model {LABELS[k]}:** {r['answer'] or '_(no answer)_'}")
                    marks[r["model"]] = b.toggle("correct", value=bool(r["score"]), key=f"m_{it['id']}_{k}")
                b1, b2 = st.columns(2)
                if b1.button("Save verdicts", key=f"sv_{it['id']}", type="primary"):
                    it["edited"] = it.get("edited") or ref != str(it["answer"])
                    it["answer"] = ref; it["verified_run"] = run; it["status"] = "approved"
                    S.setdefault("verdicts", {}).setdefault(run, {})[it["id"]] = {m: float(v) for m, v in marks.items()}
                    save_state(); st.rerun()
                if b2.button("Bad question, drop it", key=f"rj_{it['id']}"):
                    it["status"] = "rejected"; save_state(); st.rerun()
        if n_disp == 0:
            st.success("Nothing left to review. See the leaderboard.")

with tab4:
    run = latest_run()
    if not run:
        st.info("Run the models first.")
    else:
        rows = run_rows(run)
        itemmap = {i["id"]: i for i in S["items"]}
        states = {iid: item_state(run, itemmap[iid], rows) for iid in {r["item"] for r in rows} if iid in itemmap}
        d = pd.DataFrame([dict(r, final=final_score(run, r), cost=cost(r["model"], {"in": r.get("tok_in", 0), "out": r.get("tok_out", 0)}))
                          for r in rows if states.get(r["item"]) != "rejected"])
        errs = d[d["how"].astype(str).str.startswith("error")] if len(d) else d
        if len(errs):
            st.error(f"{len(errs)} answers failed with an API error and are left out: " +
                     "; ".join(f"{m} ({n})" for m, n in errs.groupby("model").size().items()) +
                     f". First error: {errs.iloc[0]['how'][:300]}")
            d = d[~d.index.isin(errs.index)]
        pending = sum(v == "dispute" for v in states.values())
        if pending: st.warning(f"{pending} disputed questions not yet reviewed by the expert; they count with the automatic grade.")
        lb = d.groupby("model").agg(accuracy=("final", "mean"), items=("final", "size"),
                                    cost_usd=("cost", "sum"), avg_latency_s=("seconds", "mean")).reset_index()
        lb["accuracy"] = (lb["accuracy"] * 100).round(1)
        lb["cost_per_1000_q_usd"] = (lb["cost_usd"] / lb["items"] * 1000).round(3)
        lb["avg_latency_s"] = lb["avg_latency_s"].round(1)
        lb = lb.sort_values("accuracy", ascending=False)
        rank = lb.sort_values(["accuracy", "cost_usd"], ascending=[False, True])  # ties go to the cheaper model
        best_closed = rank[~rank["model"].str.startswith("nebius:")].head(1)
        best_open = rank[rank["model"].str.startswith("nebius:")].head(1)
        if len(best_closed) and len(best_open):
            o, c = best_open.iloc[0], best_closed.iloc[0]
            rel = o.accuracy / c.accuracy * 100 if c.accuracy else 0
            ratio = c.cost_usd / o.cost_usd if o.cost_usd else float("nan")
            m1, m2, m3 = st.columns(3)
            m1.metric("Recommended open model", o.model.split("/")[-1].replace("-1017", ""), f"{o.accuracy}% accuracy, cheapest at that score")
            m2.metric("vs best closed model", f"{rel:.0f}% of its score", "vs " + c.model.split(":", 1)[1])
            m3.metric("Cost", f"{ratio:.1f}x cheaper" if ratio == ratio else "set prices", f"{o.avg_latency_s}s vs {c.avg_latency_s}s latency")
        show = lb.copy()
        show.insert(1, "type", show["model"].map(lambda m: "open (Nebius)" if m.startswith("nebius:") else "closed"))
        show["model"] = show["model"].map(lambda m: m.split(":", 1)[1].split("/")[-1])
        show = show.rename(columns={"accuracy": "accuracy %", "cost_per_1000_q_usd": "$ per 1,000 q", "avg_latency_s": "latency s"})
        st.dataframe(show[["model", "type", "accuracy %", "$ per 1,000 q", "latency s", "items"]], width="stretch", hide_index=True,
                     column_config={"accuracy %": st.column_config.ProgressColumn("accuracy %", min_value=0, max_value=100, format="%.1f"),
                                    "$ per 1,000 q": st.column_config.NumberColumn(format="$%.2f")})
        n_q = int(lb["items"].max()) if len(lb) else 0
        if n_q:
            st.caption(f"Sample size: {n_q} questions, so one question equals {100/n_q:.1f} accuracy points. Treat small gaps as ties.")
        c1, c2 = st.columns(2)
        c1.caption("Accuracy (expert-verified, %)")
        c1.bar_chart(show.set_index("model")["accuracy %"], horizontal=True, color="#c0392b")
        c2.caption("Cost per 1,000 questions (USD)")
        c2.bar_chart(show.set_index("model")["$ per 1,000 q"], horizontal=True, color="#5b6170")
        n_auto = sum(v == "auto" for v in states.values()); n_tot = sum(v != "rejected" for v in states.values())
        if n_tot:
            st.metric("Expert time saved", f"{n_auto/n_tot*100:.0f}%", f"{n_tot-n_auto} of {n_tot} questions needed a human")
        st.subheader("Accuracy by topic")
        st.dataframe((d.pivot_table(index="topic", columns="model", values="final", aggfunc="mean") * 100).round(0),
                     width="stretch")
        with st.expander("All answers"):
            d2 = d.copy(); d2["question"] = d2["item"].map(lambda x: itemmap.get(x, {}).get("question", ""))
            d2["reference"] = d2["item"].map(lambda x: itemmap.get(x, {}).get("answer", ""))
            st.dataframe(d2[["model", "question", "reference", "answer", "final", "how", "seconds"]], width="stretch")
        st.download_button("Export verified benchmark (JSON)",
                           json.dumps([i for i in S["items"] if i["status"] != "rejected"], indent=1), "expertbench.json")
