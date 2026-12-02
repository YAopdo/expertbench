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
    return OpenAI(api_key=secret(p["env"]), base_url=p["base_url"], timeout=300, max_retries=0)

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
    for attempt in range(4):
        try:
            r = client(provider).chat.completions.create(**kw); break
        except Exception as e:
            status = getattr(e, "status_code", None); last = e
            if status == 400 and "temperature" in str(getattr(e, "body", "") or e) and "temperature" in kw:
                kw.pop("temperature", None); continue
            if json_mode and status in (400, 422) and "response_format" in kw:  # model may not support it
                kw.pop("response_format", None); continue
            if status in (408, 409, 429, 500, 502, 503, 504, 529) or status is None:
                time.sleep(min(2 ** attempt + random.random(), 8)); continue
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

GEN_PROMPT = """You are auditing a technical report before it goes to a customer.
Find up to {n} CHECKABLE claims in the passage below: numeric results, calculations, unit conversions,
derived quantities, and cause-and-effect conclusions. Skip pure facts that cannot be re-derived (names, dates, versions).

For each claim write a self-contained CHECK QUESTION that an independent expert could answer WITHOUT seeing the report:
- include EVERY number, formula input and assumption needed to derive the result (copy them from the report);
- NEVER include the claimed result itself;
- the result must follow from those inputs by calculation or standard textbook knowledge in one or a few steps.
If a claim needs data that is not in the passage (simulation output, a measurement, a lookup in a patent), SKIP it.
Quality over quantity: fewer good checks are better than many impossible ones.
The "answer" is what the REPORT claims.

Return JSON: {{"items": [{{
 "claim": str,                # the report's claim in one sentence
 "question": str,             # self-contained check question, does not reveal the claimed result
 "answer_type": "numeric" | "choice" | "short",
 "answer": str,               # what the report claims (numeric: number only; choice: letter; short: text)
 "unit": str,                 # numeric only, else ""
 "tolerance_pct": number,     # numeric only, typical 2-5
 "choices": [str],            # choice only, 4 options prefixed "A) ", "B) "...
 "rubric": str,               # short only: what a matching answer must contain
 "topic": str,                # 1-3 words
 "source_quote": str,         # exact sentence(s) from the passage where the report makes the claim
 "reasoning": str             # 1-3 lines: how the claim follows from the inputs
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
    q += "\nIf the given information is not enough to derive it, answer 'ANSWER: INSUFFICIENT'."
    return [{"role": "system", "content": "You are a domain expert. Work it out step by step but keep it short (under 300 words), then give the final line."},
            {"role": "user", "content": q}]

def final_answer(text):
    m = re.findall(r"ANSWER:\s*(.+)", text)
    return m[-1].strip() if m else ""  # no explicit answer line = no answer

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
            txt, usage, dt = call(m, ask_prompt(it, open_book), max_tokens=8000)
            ans = final_answer(txt)
            score, how = grade(it, ans, judge_model)
            return dict(run=run_id, model=m, item=it["id"], topic=it.get("topic", ""), score=score, how=how,
                        answer=ans[:300], seconds=dt, cost=cost(m, usage), tok_in=usage["in"], tok_out=usage["out"])
        except Exception as e:
            return dict(run=run_id, model=m, item=it["id"], topic=it.get("topic", ""), score=0.0, how=f"error: {e}"[:200],
                        answer="", seconds=0, cost=0, tok_in=0, tok_out=0)
    from concurrent.futures import as_completed
    prog = st.progress(0.0, text=f"0 of {len(jobs)} checks done")
    out = []
    with ThreadPoolExecutor(6) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            out.append(f.result()); prog.progress((i + 1) / len(jobs), text=f"{i+1} of {len(jobs)} checks done")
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
<div class="eb-sub">Check a report before it reaches your customer. Independent AI models re-derive every claim; your expert only reviews what does not match.</div>
""", unsafe_allow_html=True)
if ADMIN:
    st.success("Admin mode: your changes update the shared demo that everyone sees.")
else:
    st.info("Demo workspace: try everything, including uploading your own report. Your changes are private to you and reset when you refresh.")

with st.sidebar:
    st.subheader("Models")
    if st.button("Load Nebius model list"):
        try:
            S["nebius_models"] = sorted(m.id for m in client("nebius").models.list().data); save_state()
        except Exception as e:
            st.error(e)
    if not S.get("nebius_models"):  # load once automatically, e.g. after an app restart
        try:
            S["nebius_models"] = sorted(m.id for m in client("nebius").models.list().data); save_state()
        except Exception as e:
            st.warning(f"Could not load the Nebius model list: {e}")
    neb = [f"nebius:{m}" for m in S.get("nebius_models", []) if not re.search(r"embed|flux|rerank|guard|whisper|tts", m, re.I)]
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

tab0, tab1, tab2, tab3, tab4 = st.tabs(["Pitch", "1 Upload report", "2 Check claims", "3 Expert review", "4 Audit result"])

with tab0:
    import streamlit.components.v1 as components
    components.html(Path(__file__).with_name("pitch.html").read_text(encoding="utf-8"), height=690)
    st.caption("Click the slide or use the arrows. The live demo is in tabs 1 to 4.")

with tab1:
    files = st.file_uploader("Report to check (PDF, Word, MD, TXT)", accept_multiple_files=True)
    if files:
        have = {d["name"] for d in S["docs"]}
        new = [f for f in files if f.name not in have]
        for f in new:
            S["docs"].append({"name": f.name, "text": extract_text(f)})
        if new:
            save_state(); st.success(f"Added {len(new)} document(s). Now extract the claims.")
    for d in S["docs"]:
        st.write(f"**{d['name']}** · {len(d['text']):,} characters · {len(chunks(d['text']))} sections")
    if S["docs"] and st.button("Remove documents"):
        S["docs"] = []; save_state(); st.rerun()
    c1, c2 = st.columns(2)
    per_chunk = c1.number_input("Claims per section", 1, 8, 3)
    max_chunks = c2.number_input("Max sections per document", 1, 40, 6)
    if S["docs"] and gen_model and st.button(f"Extract checkable claims with {gen_model.split('/')[-1]}", type="primary"):
        with st.spinner("Reading the report and writing check questions..."):
            try:
                for d in S["docs"]:
                    S["items"] += generate(d, gen_model, per_chunk, max_chunks)
                save_state(); st.success(f"{len(S['items'])} claims ready to check. Go to 2 Check claims.")
            except Exception as e:
                st.error(f"Extraction failed: {e}")
    if S["items"]:
        st.subheader(f"{len(S['items'])} claims to check")
        st.dataframe(pd.DataFrame([{"claim": i.get("claim", i["question"]), "report says": f"{i['answer']} {i.get('unit','')}".strip(),
                                    "check question (no answer given)": i["question"], "source found": i.get("grounded")} for i in S["items"]]),
                     width="stretch", hide_index=True)
        if st.button(f"Clear all {len(S['items'])} claims and checks"):
            S["items"], S["runs"], S["gen_stats"], S["verdicts"] = [], [], [], {}; save_state(); st.rerun()

LABELS = "ABCDEFGH"

def latest_run():
    return S["runs"][-1]["run"] if S["runs"] else None

def run_rows(run):
    return [r for r in S["runs"] if r["run"] == run and not str(r.get("how", "")).startswith("error")]

def is_open(m): return m.startswith("nebius:")

def claim_state(run, it, rows):
    """verified = every open checker re-derived the report's value; flagged = needs the expert; then expert outcomes."""
    if it["status"] == "rejected": return "dropped"
    if it.get("expert"): return it["expert"]          # report_ok / report_wrong
    if it.get("grounded") is False: return "flagged"  # the report text behind the claim was not found
    rs = [r for r in rows if r["item"] == it["id"]]
    panel = [r for r in rs if is_open(r["model"])] or rs
    if panel and all(r["score"] == 1 for r in panel): return "verified"
    return "flagged"

with tab2:
    st.write("Each checker answers the check questions **without seeing the report**, then its answer is compared with what the report claims.")
    RECOMMENDED = ["nemotron-3.5-super-vl", "deepseek-v4.1-flash-1017", "glm-5.4", "kimi-k3.1-pro"]
    if st.button("Use recommended checkers (4 open models + Claude for comparison)"):
        lineup = []
        for pat in RECOMMENDED:
            hit = [m for m in neb if pat in m.lower() and not m.lower().endswith("-fast")]
            if hit: lineup.append(sorted(hit, key=len)[0])
        lineup += [c for c in closed if secret(PROVIDERS[c.split(":")[0]]["env"])]
        S["bench_models"] = lineup; save_state(); st.session_state["bm"] = lineup; st.rerun()
    if "bm" not in st.session_state:
        st.session_state["bm"] = [m for m in S.get("bench_models", []) if m in all_models]
    st.session_state["bm"] = [m for m in st.session_state["bm"] if m in all_models]
    bench_models = st.multiselect("Checker models", all_models, key="bm")
    S["bench_models"] = bench_models
    pool = [i for i in S["items"] if i["status"] != "rejected"]
    st.write(f"{len(pool)} claims × {len(bench_models)} checkers = {len(pool)*len(bench_models)} independent checks")
    if pool and bench_models and st.button("Check all claims", type="primary"):
        S["runs"] += run_bench(bench_models, pool, judge_model, open_book=False)
        save_state(); st.success("Done. Go to 3 Expert review. Earlier expert decisions on the report are kept.")

with tab3:
    run = latest_run()
    if not run:
        st.info("Check the claims first.")
    else:
        rows = run_rows(run)
        items = [i for i in S["items"] if any(r["item"] == i["id"] for r in rows)]
        states = {i["id"]: claim_state(run, i, rows) for i in items}
        c1, c2, c3 = st.columns(3)
        c1.metric("Verified automatically", sum(v == "verified" for v in states.values()), "all open checkers re-derived the report's value")
        c2.metric("Need the expert", sum(v == "flagged" for v in states.values()))
        c3.metric("Expert decided", sum(v in ("report_ok", "report_wrong") for v in states.values()))
        st.caption("Checker answers are shown blind (Model A, B, ...) and shuffled per claim.")
        for it in [i for i in items if states[i["id"]] == "flagged"][:6]:
            rs = [r for r in rows if r["item"] == it["id"]]
            __import__("random").Random(it["id"]).shuffle(rs)
            with st.container(border=True):
                st.caption(f"{it['doc']} · {it.get('topic','')}")
                st.markdown(f"**Report claims:** {it.get('claim') or it['question']}")
                st.markdown(f"**Report value:** `{it['answer']} {it.get('unit','')}`")
                if it.get("grounded") is False:
                    st.warning("The sentence this claim is based on was not found in the report. Check that the report really says this.")
                st.caption(f"Check question sent to the models: {it['question']}")
                if it["answer_type"] == "choice": st.caption("\n".join(it.get("choices", [])))
                for k, r in enumerate(rs):
                    st.markdown(f"{'✅' if r['score'] == 1 else '❌'} **Model {LABELS[k]}:** {r['answer'] or '_(no final answer)_'}")
                with st.expander("Report source and reasoning"):
                    st.write(it.get("source_quote", "")); st.caption(it.get("reasoning", ""))
                b1, b2, b3 = st.columns(3)
                if b1.button("Report is correct", key=f"ok_{it['id']}", type="primary"):
                    it["expert"] = "report_ok"; save_state(); st.rerun()
                if b2.button("Report is wrong", key=f"bad_{it['id']}"):
                    it["expert"] = "report_wrong"; save_state(); st.rerun()
                if b3.button("Bad check question, drop it", key=f"rj_{it['id']}"):
                    it["status"] = "rejected"; save_state(); st.rerun()
        if not any(v == "flagged" for v in states.values()):
            st.success("Nothing left to review. See 4 Audit result.")

with tab4:
    run = latest_run()
    if not run:
        st.info("Check the claims first.")
    else:
        rows = run_rows(run)
        itemmap = {i["id"]: i for i in S["items"]}
        states = {iid: claim_state(run, itemmap[iid], rows) for iid in {r["item"] for r in rows} if iid in itemmap}
        live = {k: v for k, v in states.items() if v != "dropped"}
        n = len(live); n_auto = sum(v == "verified" for v in live.values())
        n_ok = sum(v == "report_ok" for v in live.values()); n_wrong = sum(v == "report_wrong" for v in live.values())
        n_open = sum(v == "flagged" for v in live.values())
        st.subheader("Report audit")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Claims checked", n)
        m2.metric("Verified automatically", n_auto, f"{n_auto/n*100:.0f}% needed no expert" if n else None)
        m3.metric("Confirmed by expert", n_ok)
        m4.metric("Errors found in the report", n_wrong, "fix before sending" if n_wrong else None, delta_color="inverse")
        if n_open: st.warning(f"{n_open} flagged claims still wait for the expert.")
        icon = {"verified": "✅ verified", "report_ok": "✅ confirmed by expert", "report_wrong": "❌ report is wrong", "flagged": "⚠️ waiting for expert"}
        st.dataframe(pd.DataFrame([{"status": icon[v], "claim": itemmap[k].get("claim") or itemmap[k]["question"],
                                    "report value": f"{itemmap[k]['answer']} {itemmap[k].get('unit','')}".strip(), "document": itemmap[k]["doc"]}
                                   for k, v in sorted(live.items(), key=lambda kv: ["report_wrong", "flagged", "report_ok", "verified"].index(kv[1]))]),
                     width="stretch", hide_index=True)
        audit_md = "# Report audit\n\n" + "\n".join(f"- {icon[v]}: {itemmap[k].get('claim') or itemmap[k]['question']} (report: {itemmap[k]['answer']} {itemmap[k].get('unit','')})" for k, v in live.items())
        st.download_button("Download audit (Markdown)", audit_md, "report_audit.md")

        st.subheader("Which checker is reliable, and what it costs")
        st.caption("A checker is right when it matched a verified or confirmed claim, or disagreed with a claim the expert marked wrong.")
        recs = []
        for r in rows:
            v = live.get(r["item"])
            if v in ("verified", "report_ok"): ok = r["score"] == 1
            elif v == "report_wrong": ok = r["score"] == 0
            else: continue
            recs.append(dict(model=r["model"], right=float(ok), cost=cost(r["model"], {"in": r.get("tok_in", 0), "out": r.get("tok_out", 0)}), seconds=r["seconds"]))
        if recs:
            d = pd.DataFrame(recs)
            lb = d.groupby("model").agg(reliability=("right", "mean"), claims=("right", "size"), cost_usd=("cost", "sum"), latency_s=("seconds", "mean")).reset_index()
            lb["reliability"] = (lb["reliability"] * 100).round(1)
            lb["$ per 100 claims"] = (lb["cost_usd"] / lb["claims"] * 100).round(3)
            lb["latency_s"] = lb["latency_s"].round(1)
            lb.insert(1, "type", lb["model"].map(lambda m: "open (Nebius)" if is_open(m) else "closed"))
            lb["model"] = lb["model"].map(lambda m: m.split(":", 1)[1].split("/")[-1])
            lb = lb.sort_values(["reliability", "$ per 100 claims"], ascending=[False, True])
            st.dataframe(lb[["model", "type", "reliability", "$ per 100 claims", "latency_s", "claims"]], width="stretch", hide_index=True,
                         column_config={"reliability": st.column_config.ProgressColumn("reliability %", min_value=0, max_value=100, format="%.1f"),
                                        "$ per 100 claims": st.column_config.NumberColumn(format="$%.3f")})
            o = lb[lb["type"] != "closed"].sort_values("$ per 100 claims"); c = lb[lb["type"] == "closed"]
            if len(o) >= 2 and len(c):
                pair = o.head(2); panel_cost = pair["$ per 100 claims"].sum(); closed_cost = c["$ per 100 claims"].iloc[0]
                st.metric("Two cheapest open checkers vs one closed checker",
                          f"${panel_cost:.3f} vs ${closed_cost:.3f} per 100 claims",
                          f"{' + '.join(pair['model'])}: {closed_cost/panel_cost:.1f}x cheaper" if panel_cost else None)
            st.caption(f"Sample: {n} claims. Treat small differences as ties.")
