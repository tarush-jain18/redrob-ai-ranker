"""Streamlit demo that runs the real ranking pipeline.

    pip install -e ".[app,embeddings]"
    streamlit run app.py

Upload a candidates file (.json array or .jsonl) or use the 50 bundled sample
profiles, edit the job description, and rank. Nothing is hard-coded: every
number on the page comes from the run.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from redrob_ranker.cli import build_config  # noqa: E402
from redrob_ranker.data import parse_candidates  # noqa: E402
from redrob_ranker.embedding import make_embedder  # noqa: E402
from redrob_ranker.jd import load_jd  # noqa: E402
from redrob_ranker.ranking import rank_candidates  # noqa: E402

DATA = Path(__file__).resolve().parent / "data"

st.set_page_config(page_title="Redrob AI Ranker", layout="wide")
st.title("Redrob AI Candidate Ranker")
st.caption("Semantic similarity + structured signals, with a short reason for every candidate.")


def read_upload(upload) -> list:
    text = upload.getvalue().decode("utf-8")
    if upload.name.endswith(".jsonl"):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


upload = st.file_uploader("Candidates (.json array or .jsonl)", type=["json", "jsonl"])
records = read_upload(upload) if upload else json.loads((DATA / "sample_candidates.json").read_text("utf-8"))
candidates, report = parse_candidates(records)

jd_text = st.text_area("Job description", value=load_jd(DATA / "job_description.docx"), height=220)

col1, col2, col3 = st.columns(3)
embedder_kind = col1.selectbox(
    "Text similarity",
    ["tfidf", "minilm"],
    help="tfidf runs offline; minilm downloads all-MiniLM-L6-v2 on first use",
)
skills_mode = col2.selectbox("Skill list", ["jd", "legacy"], help="jd = skills extracted from the JD text")
top_k = col3.number_input("Show top", min_value=1, max_value=max(1, len(candidates)), value=min(20, len(candidates)))

st.write(
    f"**{len(candidates)}** candidates loaded"
    + (f", {len(report.skipped)} skipped as invalid" if report.skipped else "")
)

if st.button("Rank candidates", type="primary", use_container_width=True):
    if not candidates:
        st.error("No valid candidates to rank.")
        st.stop()

    config = build_config(jd_text, candidates, skills_mode)
    with st.spinner("Ranking…"):
        ranked = rank_candidates(candidates, jd_text, make_embedder(embedder_kind), config, top_k=int(top_k))

    st.write("**Skills extracted from the JD:** " + (", ".join(config.skills) or "none found"))
    table = pd.DataFrame(
        [
            {
                "rank": r.rank,
                "candidate_id": r.candidate_id,
                "score": round(r.score, 4),
                **{k: round(v, 3) for k, v in r.components.items()},
                "reasoning": r.reasoning,
            }
            for r in ranked
        ]
    )
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.download_button("Download CSV", table.to_csv(index=False), file_name="ranking.csv")
