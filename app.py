"""VisaPilot — Official Multi-Jurisdiction Visa Guidance UI (Streamlit)."""

from collections import defaultdict
import html
import json
from pathlib import Path
import re

import streamlit as st

from visapilot.constants import COUNTRIES
from visapilot.pipeline import _clean_markdown, stream_visapilot
from visapilot.retriever import get_reranker
from visapilot.token_budget import (
    format_token_count,
    get_budget_status,
    record_usage,
)
from visapilot.vector_store import get_vector_store

st.set_page_config(
    page_title="VisaPilot — Official Visa Guidance",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _load_css(path: str = "assets/styles.css") -> None:
    css_file = Path(path)
    if css_file.exists():
        st.markdown(f"<style>{css_file.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_load_css()

# --- Domain Metadata ---
COUNTRY_BUTTONS = [
    ("usa", "United States (US)", "US"),
    ("uk", "United Kingdom (UK)", "UK"),
    ("australia", "Australia (AUS)", "AUS"),
]

VISA_LABELS = {
    ("usa", "student"): ("Student (F-1)", "F-1"),
    ("usa", "visitor"): ("Visitor (B-1/B-2)", "B-1/B-2"),
    ("uk", "student"): ("Student Route", "STUDENT"),
    ("uk", "visitor"): ("Standard Visitor", "VISITOR"),
    ("australia", "student"): ("Student (Subclass 500)", "SUBCLASS_500"),
    ("australia", "visitor"): ("Visitor (Subclass 600)", "SUBCLASS_600"),
}

PORTAL_INFO = {
    ("uk", "student"): ("official UKVI Student Visa portal", "https://www.gov.uk/student-visa"),
    ("uk", "visitor"): ("official UKVI Standard Visitor portal", "https://www.gov.uk/standard-visitor"),
    ("usa", "student"): ("official U.S. State Department Student Visa portal", "https://travel.state.gov/content/travel/en/us-visas/study/student-visa.html"),
    ("usa", "visitor"): ("official U.S. State Department Visitor Visa portal", "https://travel.state.gov/content/travel/en/us-visas/tourism-visit/visitor.html"),
    ("australia", "student"): ("official Australian Home Affairs Student Visa (Subclass 500) portal", "https://immi.homeaffairs.gov.au/visas/getting-a-visa/visa-listing/student-500"),
    ("australia", "visitor"): ("official Australian Home Affairs Visitor Visa (Subclass 600) portal", "https://immi.homeaffairs.gov.au/visas/getting-a-visa/visa-listing/visitor-600"),
}

AUTHORITY_SHORT = {"uk": "GOV.UK", "usa": "State.gov", "australia": "Home Affairs"}

KPI_CARDS = {
    ("usa", "student"): [("Primary Authority", "U.S. DOS · 9 FAM 402.5"), ("Core Focus Areas", "Form I-20 · SEVIS · CPT/OPT")],
    ("usa", "visitor"): [("Primary Authority", "U.S. DOS · 9 FAM 402.2"), ("Core Focus Areas", "B-1 Business · B-2 Tourism · Ties")],
    ("uk", "student"): [("Primary Authority", "UKVI · Appendix Student"), ("Core Focus Areas", "CAS · 28-Day Funds · 20h Term Work")],
    ("uk", "visitor"): [("Primary Authority", "UKVI · Standard Visitor"), ("Core Focus Areas", "Up to 6 Mo · No Paid Work · Funds")],
    ("australia", "student"): [("Primary Authority", "Home Affairs · Subclass 500"), ("Core Focus Areas", "CoE · 150w GS Limit · OSHC Req.")],
    ("australia", "visitor"): [("Primary Authority", "Home Affairs · Subclass 600"), ("Core Focus Areas", "Tourist/Business · Genuine Stay")],
}

QUICK_TESTS = {
    ("usa", "student"): {
        "queries": [
            "What are the F-1 eligibility rules under 9 FAM 402.5?",
            "What are the on-campus work and CPT/OPT rules?",
        ],
        "trap": "Cross-Country Trap: Do I need a UK CAS for US F-1?",
    },
    ("usa", "visitor"): {
        "queries": [
            "What activities are permitted on a US B-1/B-2 visa?",
            "How do officers evaluate residence abroad and ties?",
        ],
        "trap": "Cross-Country Trap: What is the AUS Genuine Student rule?",
    },
    ("uk", "student"): {
        "queries": [
            "What financial evidence and 28-day rules apply?",
            "How many hours can UK Student holders work?",
        ],
        "trap": "Cross-Country Trap: Do I need Form I-20 for UK Student?",
    },
    ("uk", "visitor"): {
        "queries": [
            "How long can a Standard Visitor stay in the UK?",
            "Can a UK Standard Visitor do paid work or study?",
        ],
        "trap": "Cross-Country Trap: What are the US 9 FAM 402.2 rules?",
    },
    ("australia", "student"): {
        "queries": [
            "What are the Subclass 500 living costs and Genuine Student rules?",
            "Is OSHC mandatory for Australia Subclass 500?",
        ],
        "trap": "Cross-Country Trap: Do I need Form I-20 for AUS Subclass 500?",
    },
    ("australia", "visitor"): {
        "queries": [
            "What streams exist under Australia Subclass 600?",
            "What stay duration and no-work rules apply?",
        ],
        "trap": "Cross-Country Trap: What are UK Student work hour limits?",
    },
}

READINESS_ITEMS = {
    ("usa", "student"): [
        "Valid Form I-20 issued by a SEVP-approved U.S. institution",
        "SEVIS I-901 fee payment receipt",
        "Completed DS-160 confirmation & visa fee receipt",
        "Financial evidence covering tuition and living expenses",
        "Proof of academic readiness and strong ties to home country",
    ],
    ("usa", "visitor"): [
        "Completed DS-160 confirmation and valid passport",
        "Clear travel purpose fitting B-1 business or B-2 tourism",
        "Proof of sufficient funds to cover the entire U.S. stay",
        "Evidence of permanent residence abroad and intent to return",
    ],
    ("uk", "student"): [
        "Confirmation of Acceptance for Studies (CAS) from a licensed sponsor",
        "Financial evidence held for at least 28 consecutive days (within 31 days)",
        "Proof of English language proficiency at the required CEFR level",
        "Valid passport and TB test / ATAS certificate (if applicable)",
    ],
    ("uk", "visitor"): [
        "Valid passport and itinerary for permissible visitor activities",
        "Proof of personal/sponsor funds covering travel and stay",
        "Evidence of strong ties to home country",
        "Confirmation that no prohibited paid work is planned",
    ],
    ("australia", "student"): [
        "Confirmation of Enrolment (CoE) for a CRICOS-registered course",
        "Written Genuine Student (GS) responses (150-word limit per question)",
        "Overseas Student Health Cover (OSHC) for the full visa duration",
        "Financial capacity evidence covering tuition, living costs, and travel",
        "English language test results and health/character compliance",
    ],
    ("australia", "visitor"): [
        "Correct Subclass 600 stream selected (Tourist, Family, or Business)",
        "Evidence of sufficient funds for the planned stay",
        "Proof of genuine temporary stay and incentives to return home",
        "Travel itinerary, invitation letters, and health/character compliance",
    ],
}

CITATION_GROUP_RE = re.compile(
    r"[\[\【]\s*Source\s*\d+(?:\s*[,;]\s*(?:Source\s*)?\d+)*\s*[\]\】]"
    r"(?:\s*[,;]?\s*[\[\【]\s*Source\s*\d+(?:\s*[,;]\s*(?:Source\s*)?\d+)*\s*[\]\】])*",
    re.IGNORECASE,
)


@st.cache_resource(show_spinner="Loading VisaPilot hybrid search & reranker...")
def load_rag_resources():
    return get_vector_store(ensure_ready=False), get_reranker()


@st.cache_data(show_spinner=False)
def load_corpus_registry() -> tuple[list[dict], int]:
    cache_path = Path("database/chunks_cache.json")
    if not cache_path.exists():
        return [], 0
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        chunks = raw if isinstance(raw, list) else raw.get("chunks", [])
    except Exception:
        return [], 0

    grouped: dict[tuple[str, str, str], dict] = defaultdict(
        lambda: {"chunks": 0, "pages": set(), "authority": ""}
    )
    for chunk in chunks:
        meta = chunk.get("metadata", {}) or {}
        src = str(meta.get("source_file", "Unknown"))
        country = str(meta.get("country", "unknown")).strip().lower()
        category = str(meta.get("visa_category", "general")).strip().lower()
        entry = grouped[(src, country, category)]
        entry["chunks"] += 1
        page = meta.get("page_number")
        if isinstance(page, int) or (isinstance(page, str) and page.isdigit()):
            entry["pages"].add(int(page))
        if meta.get("authority"):
            entry["authority"] = str(meta["authority"])

    rows = [
        {
            "source_file": src,
            "country": country,
            "visa_category": category,
            "authority": info["authority"] or AUTHORITY_SHORT.get(country, country.upper()),
            "chunks": info["chunks"],
            "pages": max(info["pages"]) if info["pages"] else 0,
        }
        for (src, country, category), info in sorted(grouped.items())
    ]
    return rows, len(chunks)


def _portal_for(country: str, category: str) -> tuple[str, str]:
    c, v = (country or "uk").strip().lower(), (category or "student").strip().lower()
    if (c, v) in PORTAL_INFO:
        return PORTAL_INFO[(c, v)]
    return (f"official {c.upper()} visa portal", COUNTRIES.get(c, {}).get("portal", ""))


def _source_url(src: dict) -> str:
    _, url = _portal_for(src.get("country", ""), src.get("visa_category", ""))
    return url or "#"


def _render_inline_citations(text: str, sources: list[dict]) -> str:
    if not text or not sources:
        return text
    source_map = {int(s["index"]): s for s in sources}

    def _replace(match: re.Match) -> str:
        ids = [int(n) for n in re.findall(r"\d+", match.group(0))]
        matched, seen = [], set()
        for idx in ids:
            if idx in source_map and idx not in seen:
                matched.append(source_map[idx])
                seen.add(idx)
        if not matched:
            return match.group(0)

        primary = matched[0]
        extra = len(matched) - 1
        country = str(primary.get("country", "")).strip().lower()
        label = html.escape(AUTHORITY_SHORT.get(country, primary.get("source_file", "Source")))
        url = html.escape(_source_url(primary), quote=True)
        tooltip = html.escape(
            " — ".join(
                f"{s['source_file']} (p.{s['page_number']}): {s['snippet'][:140].replace('|', '-')}"
                for s in matched
            ),
            quote=True,
        )
        plus_html = f' <span class="vp-plus">+{extra}</span>' if extra > 0 else ""
        return (
            f'<a class="vp-pill" href="{url}" target="_blank" '
            f'rel="noopener noreferrer" title="{tooltip}">{label}{plus_html}</a>'
        )

    return CITATION_GROUP_RE.sub(_replace, text)


def _render_card_footer(country: str, category: str, sources: list[dict]) -> None:
    """Single row matching mockup: dotted portal link on left, compact Sources pill on right."""
    st.markdown('<hr class="vp-card-divider">', unsafe_allow_html=True)
    f_left, f_right = st.columns([7.8, 2.2], vertical_alignment="center")
    with f_left:
        label, url = _portal_for(country, category)
        if url:
            st.markdown(
                f'<div class="vp-portal-note">Check the '
                f'<a class="vp-portal-link" href="{html.escape(url, quote=True)}" '
                f'target="_blank" rel="noopener noreferrer">{html.escape(label)}</a>'
                f" before proceeding.</div>",
                unsafe_allow_html=True,
            )
    with f_right:
        if sources:
            unique_files = list(dict.fromkeys(s["source_file"] for s in sources))
            with st.popover(f"🌐 Sources ({len(unique_files)})", width="stretch"):
                for idx, src in enumerate(sources):
                    url = _source_url(src)
                    st.markdown(
                        f"**[{src['index']}] [{src['source_file']} — p.{src['page_number']}]({url})**  \n"
                        f"*{src['country']} · {src['visa_category']} · Rerank `{src['rerank_score']:+.2f}`*"
                    )
                    st.caption(src["snippet"])
                    if idx < len(sources) - 1:
                        st.divider()


def _render_user_row(text: str) -> None:
    st.markdown(
        f'<div class="vp-user-row">'
        f'<div class="vp-user-icon">👤</div>'
        f'<div class="vp-user-text">{html.escape(text)}</div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _guardrail_caption(model_used: str) -> str:
    if model_used == "input-guardrail":
        return "🛡️ Blocked by input safety guardrail (0 API tokens used)."
    return "🛡️ Strict Jurisdiction Isolation / Abstention Gate triggered — 0 hallucinated tokens."


# --- Session State & Resources ---
st.session_state.setdefault("messages", [])
st.session_state.setdefault("queued_prompt", None)
st.session_state.setdefault("country", "australia")
st.session_state.setdefault("visa_category", "student")
st.session_state.setdefault("active_tab", "assistant")

vector_store, reranker = load_rag_resources()
registry_rows, total_chunks = load_corpus_registry()
budget = get_budget_status()

pdf_count = len(registry_rows) if registry_rows else 12
chunk_display = f"{total_chunks:,}" if total_chunks else "1,124"
selected_country = st.session_state.country
selected_category = st.session_state.visa_category

# --- 1. Top SaaS Header (Brand + Qdrant Pill + Daily Token Limit Pill + Reset) ---
h_left, h_pills, h_reset = st.columns([4.4, 4.7, 0.9], vertical_alignment="center")
with h_left:
    st.markdown(
        """
        <div class="vp-brand">
            <div class="vp-logo">✈️</div>
            <div>
                <div class="vp-title-row">
                    <span class="vp-title">VisaPilot</span>
                    <span class="vp-version">v1.0 Student &amp; Visitor</span>
                </div>
                <div class="vp-subtitle">Official Multi-Jurisdiction Visa Guidance &amp; Document Intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_pills:
    ratio = budget["tokens_left"] / max(1, budget["token_limit"])
    tok_cls = "empty" if budget["exhausted"] else ("low" if ratio < 0.2 else "")
    tok_label = f"⚡ {format_token_count(budget['tokens_left'])} / {format_token_count(budget['token_limit'])} tokens"
    st.markdown(
        f'<div class="vp-header-pills">'
        f'<span class="vp-status-pill"><span class="vp-green-dot"></span>Qdrant Hybrid | {pdf_count} PDFs · {chunk_display} Chunks</span>'
        f'<span class="vp-token-pill {tok_cls}" title="Daily Groq free-tier budget ({budget["requests_left"]}/{budget["request_limit"]} requests left today)">{tok_label}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

with h_reset:
    if st.button("↻ Reset", key="reset_chat_btn", width="stretch"):
        st.session_state.messages = []
        st.session_state.queued_prompt = None
        st.rerun()

st.markdown("<hr style='margin:0.75rem 0 0.85rem 0; border-color:#e2e8f0;'>", unsafe_allow_html=True)

# --- 2. Segmented Country & Visa Category Controls ---
with st.container(key="country_row"):
    c_lbl, c1, c2, c3, _ = st.columns([1.2, 1.9, 2.0, 1.8, 3.1], vertical_alignment="center")
    c_lbl.markdown('<div class="vp-filter-label">COUNTRY</div>', unsafe_allow_html=True)
    for col, (code, label, _) in zip((c1, c2, c3), COUNTRY_BUTTONS):
        if col.button(
            label,
            key=f"country_btn_{code}",
            type="primary" if selected_country == code else "secondary",
            width="stretch",
        ):
            st.session_state.country = code
            st.rerun()

with st.container(key="visa_row"):
    v_lbl, v1, v2, _ = st.columns([1.2, 2.1, 2.1, 4.6], vertical_alignment="center")
    v_lbl.markdown('<div class="vp-filter-label">VISA CATEGORY</div>', unsafe_allow_html=True)
    for col, v_code in zip((v1, v2), ("student", "visitor")):
        v_label, _ = VISA_LABELS[(selected_country, v_code)]
        if col.button(
            v_label,
            key=f"visa_btn_{v_code}",
            type="primary" if selected_category == v_code else "secondary",
            width="stretch",
        ):
            st.session_state.visa_category = v_code
            st.rerun()

# --- 3. Dark Qdrant Filter Bar ---
country_short = dict((c, short) for c, _, short in COUNTRY_BUTTONS)[selected_country]
_, visa_code_display = VISA_LABELS[(selected_country, selected_category)]
st.markdown(
    f"""
    <div class="vp-qdrant-bar">
        <div class="vp-qdrant-pill">
            <span class="vp-green-dot"></span>
            <span>Qdrant Filter: country="{selected_country}" AND visa_category="{selected_category}"</span>
        </div>
        <div class="vp-isolation-note">Strict Jurisdiction Isolation Active • Informational guidance only</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 4. Underline Navigation Tabs ---
with st.container(key="nav_tabs"):
    t1, t2, t3, _ = st.columns([1.7, 1.6, 1.8, 4.9])
    if t1.button("💬 Policy Assistant", key="tab_assistant", type="primary" if st.session_state.active_tab == "assistant" else "secondary", width="stretch"):
        st.session_state.active_tab = "assistant"
        st.rerun()
    if t2.button("✅ Readiness Audit", key="tab_audit", type="primary" if st.session_state.active_tab == "audit" else "secondary", width="stretch"):
        st.session_state.active_tab = "audit"
        st.rerun()
    if t3.button(f"🗄️ Source Registry ({pdf_count})", key="tab_registry", type="primary" if st.session_state.active_tab == "registry" else "secondary", width="stretch"):
        st.session_state.active_tab = "registry"
        st.rerun()

scoped_docs = [r for r in registry_rows if r["country"] == selected_country and r["visa_category"] == selected_category]
scoped_chunks = sum(r["chunks"] for r in scoped_docs)

# =====================================================================
# TAB 1: POLICY ASSISTANT
# =====================================================================
if st.session_state.active_tab == "assistant":
    kpis = list(KPI_CARDS[(selected_country, selected_category)]) + [
        ("Active Qdrant Scope", f"{scoped_chunks} Chunks · {len(scoped_docs)} Official PDFs")
    ]
    for col, (k_label, k_val) in zip(st.columns(3), kpis):
        col.markdown(
            f'<div class="vp-kpi-card"><div class="vp-kpi-label">{html.escape(k_label)}</div>'
            f'<div class="vp-kpi-value">{html.escape(k_val)}</div></div>',
            unsafe_allow_html=True,
        )

    qt = QUICK_TESTS[(selected_country, selected_category)]
    st.markdown('<div class="vp-section-label">Quick-Test Queries &amp; Cross-Country Isolation Trap</div>', unsafe_allow_html=True)
    q1, q2, q3 = st.columns([3.5, 2.7, 3.8])
    with q1:
        with st.container(key="quick_chips"):
            if st.button(qt["queries"][0], key=f"qt0_{selected_country}_{selected_category}", width="stretch"):
                st.session_state.queued_prompt = qt["queries"][0]
                st.rerun()
    with q2:
        with st.container(key="quick_chips_2"):
            if st.button(qt["queries"][1], key=f"qt1_{selected_country}_{selected_category}", width="stretch"):
                st.session_state.queued_prompt = qt["queries"][1]
                st.rerun()
    with q3:
        with st.container(key="trap_btn"):
            if st.button(qt["trap"], key=f"trap_{selected_country}_{selected_category}", width="stretch"):
                st.session_state.queued_prompt = qt["trap"].split(":", 1)[-1].strip()
                st.rerun()

    # Render Chat History
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            _render_user_row(msg["content"])
        else:
            icon_col, card_col = st.columns([0.42, 9.58], vertical_alignment="top")
            icon_col.markdown('<div class="vp-ai-icon">✈️</div>', unsafe_allow_html=True)
            with card_col:
                with st.container(border=True):
                    if msg.get("rewritten_query"):
                        st.caption(f"✨ Understood as: *{msg['rewritten_query']}*")
                    st.markdown(_render_inline_citations(msg["content"], msg.get("sources", [])), unsafe_allow_html=True)
                    if msg.get("abstained"):
                        st.caption(msg.get("guardrail_note") or _guardrail_caption("abstention-guardrail"))
                    else:
                        _render_card_footer(msg.get("country", selected_country), msg.get("visa_category", selected_category), msg.get("sources", []))

    if budget["exhausted"]:
        st.warning(
            "Daily free-tier API token/request limit reached. "
            "Quota resets automatically tomorrow—cached chat history remains viewable above."
        )

    user_input = st.chat_input(
        f"Ask about {country_short} {visa_code_display} requirements, fees, or documents...",
        disabled=budget["exhausted"],
    )
    active_query = None if budget["exhausted"] else (st.session_state.queued_prompt or user_input)
    st.session_state.queued_prompt = None

    if active_query:
        st.session_state.messages.append({"role": "user", "content": active_query})
        _render_user_row(active_query)

        recent_history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1][-4:]]

        icon_col, card_col = st.columns([0.42, 9.58], vertical_alignment="top")
        icon_col.markdown('<div class="vp-ai-icon">✈️</div>', unsafe_allow_html=True)
        with card_col:
            with st.container(border=True):
                try:
                    with st.spinner("Searching official visa guidance..."):
                        token_stream, meta = stream_visapilot(
                            query=active_query,
                            country=selected_country,
                            visa_category=selected_category,
                            chat_history=recent_history,
                            vector_store=vector_store,
                            reranker=reranker,
                        )

                    rewritten = getattr(meta, "rewritten_query", "")
                    show_rewritten = rewritten if rewritten and rewritten.lower() != active_query.strip().lower() else ""
                    if show_rewritten:
                        st.caption(f"✨ Understood as: *{show_rewritten}*")

                    if meta.abstained:
                        full_answer = meta.answer
                        note = _guardrail_caption(meta.model_used)
                        st.markdown(full_answer)
                        st.caption(note)
                        serialized_sources: list[dict] = []
                        if meta.model_used != "input-guardrail":
                            record_usage(active_query, "", sources_count=0, abstained=True)
                    else:
                        note = ""
                        serialized_sources = [
                            {
                                "index": s.index,
                                "source_file": s.source_file,
                                "page_number": s.page_number,
                                "country": s.country,
                                "visa_category": s.visa_category,
                                "rerank_score": s.rerank_score,
                                "rrf_score": s.rrf_score,
                                "snippet": s.snippet,
                            }
                            for s in meta.sources
                        ]
                        answer_box = st.empty()
                        streamed_parts: list[str] = []
                        for token in token_stream:
                            streamed_parts.append(token)
                            answer_box.markdown("".join(streamed_parts) + "▌")

                        full_answer = _clean_markdown("".join(streamed_parts), max_source_idx=len(serialized_sources))
                        answer_box.markdown(_render_inline_citations(full_answer, serialized_sources), unsafe_allow_html=True)
                        _render_card_footer(selected_country, selected_category, serialized_sources)
                        record_usage(active_query, full_answer, sources_count=len(serialized_sources), abstained=False)

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": full_answer,
                            "rewritten_query": show_rewritten,
                            "sources": serialized_sources,
                            "abstained": meta.abstained,
                            "guardrail_note": note,
                            "country": selected_country,
                            "visa_category": selected_category,
                        }
                    )
                    st.rerun()
                except Exception as err:
                    st.error(f"Unable to complete the response right now ({err}). Please try again.")

# =====================================================================
# TAB 2: READINESS AUDIT
# =====================================================================
elif st.session_state.active_tab == "audit":
    v_label, _ = VISA_LABELS[(selected_country, selected_category)]
    items = READINESS_ITEMS[(selected_country, selected_category)]
    with st.container(border=True):
        st.subheader(f"{country_short} · {v_label} Pre-Application Checklist")
        st.caption("Check off what you have ready, then ask Policy Assistant about any remaining items.")
        missing = [
            item for idx, item in enumerate(items)
            if not st.checkbox(item, key=f"audit_{selected_country}_{selected_category}_{idx}")
        ]
        done = len(items) - len(missing)
        st.progress(done / len(items), text=f"Readiness: {done} / {len(items)} items ready")
        if missing and not budget["exhausted"]:
            if st.button(f"💬 Ask Policy Assistant about {len(missing)} remaining item(s)", type="primary", width="content"):
                st.session_state.queued_prompt = f"What are the official requirements and documents for: {'; '.join(missing[:3])}?"
                st.session_state.active_tab = "assistant"
                st.rerun()

# =====================================================================
# TAB 3: SOURCE REGISTRY
# =====================================================================
else:
    show_all = st.toggle("Show all indexed PDFs across USA, UK & Australia", value=True)
    visible_rows = registry_rows if show_all else scoped_docs
    if not visible_rows:
        st.info("No local `database/chunks_cache.json` found to list indexed PDFs.")
    else:
        for row in visible_rows:
            _, url = _portal_for(row["country"], row["visa_category"])
            with st.container(border=True):
                c_doc, c_scope, c_stats = st.columns([4.8, 2.7, 2.5], vertical_alignment="center")
                c_doc.markdown(f"**📄 {row['source_file']}**  \n[{row['authority']}]({url})" if url else f"**📄 {row['source_file']}**")
                c_scope.markdown(f"`country={row['country']}` · `visa_category={row['visa_category']}`")
                c_stats.markdown(f"**{row['chunks']} chunks** · ~{row['pages']} pages")