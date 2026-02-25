import re
import requests
import streamlit as st
import matplotlib.pyplot as plt
import xml.etree.ElementTree as ET
from collections import Counter

st.set_page_config(page_title="Research Gap Explorer", layout="wide")

st.markdown(
    """
    <style>
    .main-title {font-size: 34px; font-weight: 850; color: #2b4c7e; margin-bottom: 6px;}
    .subtext {color:#4a5568; margin-bottom: 10px;}
    .section-title {font-size: 18px; font-weight: 750; color: #2b4c7e; margin-top: 12px; margin-bottom: 6px;}
    .pill {display:inline-block; padding:6px 10px; border-radius:999px; font-weight:800; margin-right:6px; margin-bottom:6px;}
    .pill-high {background:#e8f5e9; color:#1b5e20;}
    .pill-med  {background:#fff8e1; color:#8a6d00;}
    .pill-low  {background:#ffebee; color:#b71c1c;}
    .note {color:#6b7280; font-size: 13px;}
    </style>
    """,
    unsafe_allow_html=True
)

st.markdown('<div class="main-title">Research Gap Explorer</div>', unsafe_allow_html=True)
st.markdown('<div class="subtext">Research question-first → PubMed → evidence distributions → gap mapping.</div>', unsafe_allow_html=True)

ESEARCH = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

def clean(s: str) -> str:
    return (s or "").strip()

def build_base_query(research_question: str, geography_detail: str = "") -> str:
    rq = clean(research_question)
    if not rq:
        return ""
    q = f"({rq})"
    gd = clean(geography_detail)
    if gd:
        q = f"({q}) AND ({gd}[tiab])"
    return q

def add_location_filter(query: str, location: str) -> str:
    loc = clean(location)
    if not loc:
        return query
    loc_part = f'("{loc}"[tiab] OR "{loc}"[mh] OR "{loc}"[ad])'
    return f"({query}) AND ({loc_part})"

def apply_filters(query: str, human_only: bool, english_only: bool, years: str) -> str:
    """
    PubMed filters:
    - Humans[MeSH]
    - English[lang]
    - Date range using [dp] (publication date)
    """
    q = query

    if human_only:
        q = f"({q}) AND (humans[mh])"

    if english_only:
        q = f"({q}) AND (english[lang])"

    if years in ["Last 5 years", "Last 10 years"]:
        n = 5 if years == "Last 5 years" else 10
        # use relative date operator
        q = f"({q}) AND (\"last {n} years\"[dp])"

    return q

@st.cache_data(show_spinner=False)
def pubmed_esearch(term: str, retmax: int = 0):
    params = {"db": "pubmed", "term": term, "retmode": "json", "retmax": retmax}
    r = requests.get(ESEARCH, params=params, timeout=25)
    r.raise_for_status()
    data = r.json()["esearchresult"]
    return int(data["count"]), data.get("idlist", [])

@st.cache_data(show_spinner=False)
def pubmed_efetch_xml(idlist):
    if not idlist:
        return ""
    params = {"db": "pubmed", "id": ",".join(idlist), "retmode": "xml", "rettype": "abstract"}
    r = requests.get(EFETCH, params=params, timeout=35)
    r.raise_for_status()
    return r.text

def parse_articles_with_mesh(xml_text: str):
    """
    Returns:
      articles: list of dicts {pmid,title,abstract}
      mesh_terms: list of mesh terms (flat) from sample
    """
    if not xml_text:
        return [], []

    root = ET.fromstring(xml_text)
    articles = []
    mesh_terms = []

    for art in root.findall(".//PubmedArticle"):
        pmid_el = art.find(".//PMID")
        title_el = art.find(".//ArticleTitle")
        abs_els = art.findall(".//Abstract/AbstractText")

        pmid = pmid_el.text.strip() if pmid_el is not None and pmid_el.text else ""
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""
        abstract = " ".join(["".join(a.itertext()).strip() for a in abs_els]).strip() if abs_els else ""
        articles.append({"pmid": pmid, "title": title, "abstract": abstract})

        # MeSH terms (if present)
        for mh in art.findall(".//MeshHeading/DescriptorName"):
            if mh is not None and mh.text:
                mesh_terms.append(mh.text.strip())

    return articles, mesh_terms

DESIGN_PATTERNS = [
    ("Systematic review", r"\b(systematic review|meta-analysis|metaanalysis)\b"),
    ("RCT",              r"\b(randomi[sz]ed controlled trial|randomized trial|clinical trial)\b"),
    ("Cohort",           r"\b(cohort study|prospective cohort|retrospective cohort|longitudinal)\b"),
    ("Case-control",     r"\b(case[- ]control)\b"),
    ("Cross-sectional",  r"\b(cross[- ]sectional|prevalence study|survey study|questionnaire[- ]based)\b"),
]

OUTCOME_CATEGORIES = [
    ("Prevalence",       r"\bprevalence\b"),
    ("Incidence",        r"\bincidence\b"),
    ("Mortality",        r"\b(mortality|death|survival)\b"),
    ("Risk factors",     r"\b(risk factor|predictor|associated with|odds ratio|hazard ratio)\b"),
    ("Adherence",        r"\b(adherence|compliance|self[- ]management)\b"),
    ("Quality of life",  r"\b(quality of life|qol)\b"),
    ("Satisfaction",     r"\b(satisfaction|acceptance|attitude)\b"),
    ("Safety/Errors",    r"\b(safety|error|adverse event)\b"),
    ("Cost/Utilization", r"\b(cost|economic|utilization|use of services)\b"),
]

def classify_design(text: str):
    t = (text or "").lower()
    for name, pat in DESIGN_PATTERNS:
        if re.search(pat, t, flags=re.IGNORECASE):
            return name
    return "Unclear/Not stated"

def classify_outcomes(text: str):
    t = (text or "").lower()
    found = set()
    for name, pat in OUTCOME_CATEGORIES:
        if re.search(pat, t, flags=re.IGNORECASE):
            found.add(name)
    if not found:
        found.add("Unclear/Not stated")
    return found

def evidence_level_from_design(design: str):
    if design in ["Systematic review", "RCT"]:
        return "High"
    if design in ["Cohort", "Case-control"]:
        return "Moderate"
    if design == "Cross-sectional":
        return "Low"
    return "Unclear"

def pct(part, whole):
    return 0 if whole == 0 else (part / whole) * 100

def barh_chart(labels, values, colors, title, xlabel):
    fig, ax = plt.subplots()
    ax.barh(labels, values, color=colors[:len(labels)])
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.invert_yaxis()
    st.pyplot(fig)

def keywords_detected(text: str):
    """
    Very lightweight keyword extraction (not perfect):
    returns unique words length>=4 excluding common stopwords.
    """
    stop = set([
        "with","from","that","this","have","were","been","into","over","more","than",
        "study","studies","analysis","results","using","based","among","between","during",
        "epidemiology","public","health","research","question"
    ])
    words = re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text.lower())
    out = []
    for w in words:
        if w not in stop and w not in out:
            out.append(w)
    return out[:15]

# =========================
# UI (نفس اللي قبل + إضافات)
# =========================
st.markdown('<div class="section-title">1) Research Question (core)</div>', unsafe_allow_html=True)
research_question = st.text_input(
    "Write your research question / keywords",
    placeholder="e.g., diabetes self-management apps; TB screening; hospital acquired infections"
)

st.markdown('<div class="section-title">2) Optional PICO (refinement)</div>', unsafe_allow_html=True)
with st.expander("Open PICO (optional)", expanded=False):
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        population = st.text_input("Population (optional)")
    with c2:
        intervention = st.text_input("Intervention/Exposure (optional)")
    with c3:
        comparison = st.text_input("Comparison (optional)")
    with c4:
        outcome = st.text_input("Outcome (optional)")

st.markdown('<div class="section-title">3) Population details (optional)</div>', unsafe_allow_html=True)
col_age, col_sex = st.columns(2)
with col_age:
    age_group = st.selectbox("Age group", ["Any", "Children", "Adolescents", "Adults", "Older adults"])
with col_sex:
    sex = st.selectbox("Sex", ["Any", "Female", "Male"])

st.markdown('<div class="section-title">4) Scope (Global vs Local)</div>', unsafe_allow_html=True)
scope_choice = st.radio("Scope", ["Global", "Local"], horizontal=True)
location = ""
if scope_choice == "Local":
    location = st.text_input("Local location name (free text)", value="Saudi Arabia", placeholder="Saudi Arabia, Riyadh, Dammam, USA, GCC...")

st.markdown('<div class="section-title">5) Geography detail (optional)</div>', unsafe_allow_html=True)
geography_detail = st.text_input("Optional detail (city/hospital/region)", placeholder="e.g., Dammam hospitals")

st.markdown('<div class="section-title">6) Filters (recommended)</div>', unsafe_allow_html=True)
f1, f2, f3 = st.columns([1,1,1.2])
with f1:
    human_only = st.checkbox("Humans only", value=True)
with f2:
    english_only = st.checkbox("English only", value=False)
with f3:
    years = st.selectbox("Publication date", ["All years", "Last 5 years", "Last 10 years"])

st.markdown('<div class="section-title">7) NLP sample size</div>', unsafe_allow_html=True)
sample_n = st.slider("How many abstracts to analyze (sample)", 20, 200, 100, 10)

analyze = st.button("Analyze (PubMed + Gap Mapping)")

# =========================
# RUN
# =========================
if analyze:
    rq = clean(research_question)
    if not rq:
        st.error("Please write a research question first.")
        st.stop()

    # Base global query (no location)
    base_global = build_base_query(rq, geography_detail=geography_detail)

    # Optional PICO refiners
    pico_terms = []
    for v in [population, intervention, comparison, outcome]:
        if clean(v):
            pico_terms.append(f"({clean(v)}[tiab])")
    if pico_terms:
        base_global = f"({base_global}) AND " + " AND ".join(pico_terms)

    # Apply filters to global base
    global_query = apply_filters(base_global, human_only, english_only, years)

    # Local query if needed
    local_query = None
    if scope_choice == "Local":
        local_query = add_location_filter(global_query, location)

    # Query preview + keywords detected (إضافة 1)
    st.markdown('<div class="section-title">Query Preview</div>', unsafe_allow_html=True)
    st.write("**Detected keywords (quick view):**", keywords_detected(rq))
    with st.expander("Show exact PubMed query strings", expanded=False):
        st.write("Global query:")
        st.code(global_query)
        if scope_choice == "Local":
            st.write("Local query:")
            st.code(local_query)

    try:
        with st.spinner("Querying PubMed counts..."):
            global_count, _ = pubmed_esearch(global_query, retmax=0)

            if scope_choice == "Global":
                current_count = global_count
                _, idlist = pubmed_esearch(global_query, retmax=sample_n)
                local_count = None
            else:
                local_count, idlist = pubmed_esearch(local_query, retmax=sample_n)
                current_count = local_count

        with st.spinner("Fetching abstracts sample for NLP..."):
            xml_text = pubmed_efetch_xml(idlist)
            articles, mesh_terms = parse_articles_with_mesh(xml_text)

    except requests.RequestException as e:
        st.error(f"PubMed request failed: {e}")
        st.stop()
    except ET.ParseError as e:
        st.error(f"Failed to parse PubMed XML: {e}")
        st.stop()

    # ===== Key Metrics (نفس قبل)
    st.markdown('<div class="section-title">Key Metrics</div>', unsafe_allow_html=True)

    if scope_choice == "Global":
        a, b = st.columns(2)
        a.metric("Global studies", global_count)
        b.metric("Current scope", current_count)
        st.caption(f"NLP sample analyzed: {len(articles)} abstracts (sample from Global results).")
    else:
        loc_label = clean(location) or "Local"
        prop = pct(local_count, global_count)
        ratio = "∞" if local_count == 0 else round(global_count / local_count, 2)
        a, b, c, d = st.columns(4)
        a.metric("Global studies", global_count)
        b.metric(f"{loc_label} studies", local_count)
        c.metric("Local proportion (%)", f"{prop:.2f}%")
        d.metric("Global / Local ratio", str(ratio))
        st.caption(f"NLP sample analyzed: {len(articles)} abstracts (sample from {loc_label} results).")

    st.markdown("---")

    # ===== NLP extraction (نفس قبل)
    design_counter = Counter()
    evidence_counter = Counter()
    outcome_counter = Counter()
    matrix_counter = Counter()

    for art in articles:
        text = f"{art['title']} {art['abstract']}"
        design = classify_design(text)
        design_counter[design] += 1

        ev = evidence_level_from_design(design)
        evidence_counter[ev] += 1

        outs = classify_outcomes(text)
        for ocat in outs:
            outcome_counter[ocat] += 1
            matrix_counter[(design, ocat)] += 1

    # ===== Visualizations (نفس قبل + تحسين share vs ratio)
    st.markdown('<div class="section-title">Visualizations</div>', unsafe_allow_html=True)
    left, right = st.columns(2)

    with left:
        st.markdown("**1) Global vs Local (share + ratio view)**")
        if scope_choice == "Global":
            barh_chart(["Global"], [global_count], ["#4C78A8"], "Global count", "Studies")
        else:
            loc_label = clean(location) or "Local"
            prop = pct(local_count, global_count)
            ratio = 0 if local_count == 0 else round(global_count / local_count, 2)

            # show BOTH: % share + ratio as two bars (so you can “feel” the gap)
            labels = [f"{loc_label} share of Global (%)", "Global/Local ratio"]
            values = [prop, ratio]
            colors = ["#F58518", "#54A24B"]
            barh_chart(labels, values, colors, "Local representation", "Value")

            st.caption("Tip: Share (%) is best for huge differences. Ratio shows magnitude directly.")

    with right:
        st.markdown("**2) Evidence level balance (from sample NLP)**")
        eb_order = ["High", "Moderate", "Low", "Unclear"]
        eb_vals = [evidence_counter.get(k, 0) for k in eb_order]
        eb_cols = ["#54A24B", "#F2CF5B", "#E45756", "#9CA3AF"]
        barh_chart(eb_order, eb_vals, eb_cols, "Evidence balance (sample)", "Abstract count")

    dleft, dright = st.columns(2)
    with dleft:
        st.markdown("**3) Study design distribution (from sample NLP)**")
        designs_sorted = [k for k, _ in design_counter.most_common()]
        d_vals = [design_counter[k] for k in designs_sorted]
        d_cols = ["#4C78A8", "#72B7B2", "#F58518", "#E45756", "#54A24B", "#9CA3AF"]
        barh_chart(designs_sorted, d_vals, d_cols, "Study designs (sample)", "Abstract count")
        st.caption(f"Counts are from the analyzed sample (N={len(articles)}).")

    with dright:
        st.markdown("**4) Outcome frequency (from sample NLP)**")
        outs_sorted = [k for k, _ in outcome_counter.most_common()]
        o_vals = [outcome_counter[k] for k in outs_sorted]
        o_cols = ["#B279A2", "#FF9DA6", "#9D755D", "#EDC948", "#59A14F", "#4E79A7", "#9CA3AF"]
        barh_chart(outs_sorted, o_vals, o_cols, "Outcomes (sample)", "Mentions across abstracts")
        st.caption("One abstract can contribute to multiple outcome categories (mentions).")

    # ===== Top MeSH terms (إضافة 3)
    st.markdown('<div class="section-title">Top MeSH Terms (sample)</div>', unsafe_allow_html=True)
    if mesh_terms:
        mh_counter = Counter(mesh_terms)
        top10 = mh_counter.most_common(10)
        st.write({k: v for k, v in top10})
        st.caption("MeSH terms come from PubMed indexing (available for many, not all, records).")
    else:
        st.info("No MeSH terms were found in this sample (some records are not indexed yet).")

    st.markdown("---")

    # ===== Gap Report (نفس قبل)
    st.markdown('<div class="section-title">Gap Report</div>', unsafe_allow_html=True)
    st.caption("Legend: HIGH = strong gap signal, MED = medium gap signal, LOW = weak signal.")

    gaps = []
    total_sample = sum(design_counter.values()) or 1

    if scope_choice == "Local":
        loc_label = clean(location) or "Local"
        prop = pct(local_count, global_count)
        ratio = "∞" if local_count == 0 else round(global_count / local_count, 2)

        if global_count >= 100 and local_count < 10:
            gaps.append(("Local scarcity", "HIGH", f"Global={global_count}, {loc_label}={local_count} (Global/Local={ratio})."))
        elif global_count >= 100 and prop < 1.0:
            gaps.append(("Local under-representation", "MED", f"{loc_label} is only {prop:.2f}% of global evidence (Global/Local={ratio})."))

    cross = design_counter.get("Cross-sectional", 0)
    cross_pct = pct(cross, total_sample)
    if total_sample >= 40 and cross_pct >= 60:
        gaps.append(("Methodology dominance", "HIGH", f"Cross-sectional dominates the sample (~{cross_pct:.1f}%)."))

    stronger = design_counter.get("RCT", 0) + design_counter.get("Cohort", 0) + design_counter.get("Systematic review", 0)
    if total_sample >= 40 and stronger == 0:
        gaps.append(("Missing stronger designs", "HIGH", "No RCT/Cohort/Systematic review detected in sample."))

    high_pct = pct(evidence_counter.get("High", 0), total_sample)
    if total_sample >= 40 and high_pct < 15:
        gaps.append(("Low high-evidence share", "MED", f"High-evidence designs are low (~{high_pct:.1f}%)."))

    unclear_out = outcome_counter.get("Unclear/Not stated", 0)
    unclear_out_pct = pct(unclear_out, sum(outcome_counter.values()) or 1)
    if total_sample >= 40 and unclear_out_pct >= 35:
        gaps.append(("Outcome reporting weakness", "MED", f"Many abstracts do not clearly mention outcomes (~{unclear_out_pct:.1f}% unclear)."))

    if matrix_counter:
        (dmax, omax), vmax = matrix_counter.most_common(1)[0]
        dom_pct = pct(vmax, sum(matrix_counter.values()) or 1)
        if total_sample >= 40 and dom_pct >= 25:
            gaps.append(("Possible redundancy/saturation", "MED", f"Most common pair ({dmax} + {omax}) ≈ {dom_pct:.1f}% of mentions."))

    if not clean(outcome):
        st.warning("Outcome field is empty (PICO is optional). No outcome-specific filtering was applied.")

    if not gaps:
        st.write("No strong gap flags triggered with current thresholds.")
    else:
        for title, sev, detail in gaps:
            css = "pill-low"
            if sev == "HIGH":
                css = "pill-high"
            elif sev == "MED":
                css = "pill-med"
            st.markdown(f'<span class="pill {css}">{sev}</span> <b>{title}</b><br>{detail}<br><br>', unsafe_allow_html=True)

    st.markdown("---")

    # ===== Matrix (نفس قبل)
    st.markdown('<div class="section-title">Design × Outcome Matrix (sample)</div>', unsafe_allow_html=True)
    st.caption("Counts below are from the analyzed sample (NOT all PubMed results).")

    top_designs = [d for d, _ in design_counter.most_common(6)]
    top_outcomes = [o for o, _ in outcome_counter.most_common(8)]

    matrix_rows = []
    for d in top_designs:
        row = {"Design": d}
        for o in top_outcomes:
            row[o] = matrix_counter.get((d, o), 0)
        matrix_rows.append(row)

    st.dataframe(matrix_rows, use_container_width=True)

    with st.expander("Example abstracts (sample)", expanded=False):
        for art in articles[:5]:
            snippet = (art["abstract"][:260] + "...") if art["abstract"] and len(art["abstract"]) > 260 else (art["abstract"] or "")
            st.write(f"**PMID:** {art['pmid']} — **{art['title'][:140]}**")
            st.write(snippet if snippet else "*No abstract text available.*")
            st.write("---")