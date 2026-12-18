"""Streamlit audit dashboard for Idem.

Shows source health, event counts, decisions, anomaly queue and review status.
Reads the SQLite store from IDEM_DB_PATH (default data/idem.sqlite3).
Run: streamlit run dashboard/app.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from idem.storage.sqlite_store import ENV_KEY, SqliteStore, TemplateCipher  # noqa: E402


@st.cache_resource
def open_store(path: str) -> SqliteStore:
    cipher = TemplateCipher() if os.environ.get(ENV_KEY) else None
    return SqliteStore(path, cipher=cipher)


def main() -> None:
    st.set_page_config(page_title="Idem audit dashboard", layout="wide")
    st.title("Idem — review and audit")
    st.caption(
        "Anomalies are review signals, never proof of wrongdoing. "
        "No automated consequence is taken from a face match alone."
    )
    db_path = Path(os.environ.get("IDEM_DB_PATH", str(ROOT / "data" / "idem.sqlite3")))
    if not db_path.exists():
        st.warning(f"Database not found at {db_path}. Run the demo with --db {db_path} first.")
        return
    store = open_store(str(db_path))

    health = {
        "status": "ok",
        "sources": store.list_sources(),
        "audit_chain_ok": store.verify_audit_chain(),
        "time_utc": pd.Timestamp.utcnow().isoformat(),
    }
    st.subheader("Health")
    col1, col2 = st.columns([1, 3])
    col1.metric("Audit chain", "OK" if health["audit_chain_ok"] else "BROKEN")
    col2.write(health["sources"] or "No sources recorded yet.")

    decisions = store.list_decisions()
    anomalies = store.list_anomalies()
    models = store.list_models()
    thresholds = store.list_threshold_versions()

    st.subheader("Overview")
    counts = {}
    for d in decisions:
        counts[d["primary_outcome"]] = counts.get(d["primary_outcome"], 0) + 1
    m = st.columns(5)
    m[0].metric("Decisions", len(decisions))
    m[1].metric("Match", counts.get("match", 0))
    m[2].metric("Uncertain", counts.get("uncertain", 0))
    m[3].metric("No match", counts.get("no_match", 0))
    m[4].metric("Pending anomalies", sum(1 for a in anomalies if a["review_status"] == "pending"))
    st.caption(
        "Stub runs are labelled 'not evidence'. Thresholds stay uncalibrated until a "
        "validation run writes a calibration file."
    )

    tab_events, tab_anomalies, tab_models, tab_audit = st.tabs(
        ["Decisions", "Anomaly queue", "Models & thresholds", "Audit log"]
    )
    with tab_events:
        state = st.selectbox(
            "Filter state", ["all", "match", "no_match", "uncertain", "insufficient_quality"]
        )
        rows = [
            {
                "created_at": d["created_at"],
                "source_id": d["source_id"],
                "track_id": d["track_id"],
                "state": d["primary_outcome"],
                "reason": d["reason_code"],
                "candidate": d["candidate_identity_id"],
                "top_score": d["top_score"],
                "margin": d["margin_observed"],
                "threshold_version": d["threshold_version"],
                "review_required": d["review_required"],
            }
            for d in decisions
            if state == "all" or d["primary_outcome"] == state
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    with tab_anomalies:
        status = st.selectbox(
            "Filter status", ["all", "pending", "reviewed_escalated", "reviewed_no_action"]
        )
        for a in anomalies:
            if status != "all" and a["review_status"] != status:
                continue
            with st.expander(
                f"{a['rule_id']} — {a['severity']} — {a['review_status']} — {a['anomaly_id']}"
            ):
                st.write(a["explanation"])
                st.write(
                    {
                        "observation_ids": a["observation_ids"],
                        "source_ids": a["source_ids"],
                        "identity_ids": a["identity_ids"],
                        "evidence": a["evidence"],
                        "is_anomaly_proof": a["is_anomaly_proof"],
                    }
                )
                note = st.text_input("Review note", key=f"note-{a['anomaly_id']}")
                col_a, col_b = st.columns(2)
                if col_a.button("Confirm (escalate)", key=f"confirm-{a['anomaly_id']}"):
                    store.add_review(a["anomaly_id"], "confirm", "dashboard-reviewer", note)
                    st.rerun()
                if col_b.button("Reject (no action)", key=f"reject-{a['anomaly_id']}"):
                    store.add_review(a["anomaly_id"], "reject", "dashboard-reviewer", note)
                    st.rerun()

    with tab_models:
        st.write("Registered models", models)
        st.write("Threshold versions", thresholds)

    with tab_audit:
        st.json({"audit_chain_ok": store.verify_audit_chain(), "rows": len(store.audit_rows())})
        st.dataframe(pd.DataFrame(store.audit_rows()), use_container_width=True, hide_index=True)

    bench_path = ROOT / "eval" / "results" / "bench" / "bench.json"
    if bench_path.exists():
        st.subheader("Latest benchmark")
        st.json(json.loads(bench_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
