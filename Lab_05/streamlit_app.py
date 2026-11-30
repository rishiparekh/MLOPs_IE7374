"""A small front end for the ticket-triage API.

    streamlit run streamlit_app.py

It is a client, not part of the service: it never imports torch and never loads
a model, it just POSTs to /predict. That split is the whole point -- the heavy
thing runs once in Cloud Run, and anything that can speak HTTP can use it.

The API URL comes from the sidebar or the API_URL environment variable. The
upstream lab hard-codes the author's own Cloud Run URL in this file, which
means it only ever works for them.
"""
import os

import requests
import streamlit as st

DEFAULT_URL = os.environ.get("API_URL", "http://127.0.0.1:8080")

EXAMPLES = {
    "(type my own)": "",
    "Email": "My Outlook inbox is not receiving new messages since this morning",
    "Network": "The VPN drops every ten minutes when I work from home",
    "Account access": "I am locked out after too many failed password attempts",
    "Hardware": "The left hinge on my laptop screen has cracked",
    "Software": "Excel crashes whenever I open the quarterly budget file",
}

st.set_page_config(page_title="Ticket Triage", page_icon="🎫")
st.title("🎫 IT helpdesk ticket triage")
st.caption(
    "SmolLM2-135M with a LoRA adapter from Lab 04, served by Flask on Cloud Run."
)

with st.sidebar:
    st.header("Service")
    api_url = st.text_input("API URL", value=DEFAULT_URL).rstrip("/")
    if st.button("Check /info"):
        try:
            info = requests.get(f"{api_url}/info", timeout=120).json()
            st.success("reachable")
            st.json(info)
        except requests.RequestException as err:
            st.error(f"could not reach the API: {err}")
    st.caption(
        "A cold Cloud Run instance pulls a ~2 GB image and loads the model "
        "before it answers, so the first request after an idle period is slow. "
        "The ones after it take about a tenth of a second."
    )

choice = st.selectbox("Example ticket", list(EXAMPLES))
text = st.text_area("Ticket text", value=EXAMPLES[choice], height=120)

if st.button("Route this ticket", type="primary"):
    if not text.strip():
        st.warning("Write a ticket first.")
    else:
        try:
            with st.spinner("asking the model..."):
                r = requests.post(f"{api_url}/predict", json={"text": text}, timeout=120)
        except requests.RequestException as err:
            st.error(f"could not reach the API: {err}")
        else:
            if r.status_code != 200:
                st.error(f"{r.status_code}: {r.text}")
            else:
                out = r.json()
                st.subheader(f"Queue: `{out['category']}`")
                st.metric("confidence", f"{out['confidence']:.1%}")
                st.bar_chart(out["scores"], horizontal=True)
                st.caption(
                    "Scores are a softmax over the five category names at the "
                    "next-token position -- the same read-out Lab 04 scored "
                    "every method with."
                )
