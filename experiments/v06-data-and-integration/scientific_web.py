"""Sidebar settings for the opt-in runtime, reusing the normal Web dialogue."""
import atexit
import json
import os
import streamlit as st

from qresearch_v06_runtime import WEB_OPTIONS, assets
from web_demo import app, backend

@st.cache_resource(show_spinner=False)
def selected_workspace(corpus):
    context=backend.open_workspace(corpus)
    value=context.__enter__()
    atexit.register(context.__exit__,None,None,None)
    return value

settings=json.loads(os.environ["QRESEARCH_V06_SETTINGS"])
corpus=os.environ["QRESEARCH_V06_CORPUS"]
if settings["mode"]=="scientific":
    st.sidebar.markdown("**Scientific RAG 实验配置**")
    st.sidebar.link_button("切换到 Baseline · 4096", "http://127.0.0.1:8515")
    corpus=st.sidebar.selectbox("语料版本", ["open500","data2.2"], index=0 if corpus=="open500" else 1)
    settings["retrieval"]=st.sidebar.selectbox("检索模式",["dense","hybrid"],index=0 if settings["retrieval"]=="dense" else 1)
    settings["reranker"]=st.sidebar.checkbox("启用 Cross-Encoder",value=settings["reranker"])
    settings["pool"]=st.sidebar.number_input("候选池 Top-K",5,50,settings["pool"])
    settings["final"]=st.sidebar.number_input("每个范围最终 Top-K",1,min(10,settings["pool"]),settings["final"])
    st.sidebar.caption("8192 tokens · 普通 400 · 比较 1024。科学语义可能错判，仍需核对原文。")
else:
    st.sidebar.markdown("**Baseline · Data-2.2 · Dense Top-5 · 4096**")
    st.sidebar.link_button("切换到 Scientific RAG · 8192","http://127.0.0.1:8516")
if st.session_state.get("v06_selected_corpus") not in (None,corpus):
    app.clear_research_session()
st.session_state["v06_selected_corpus"]=corpus
app.workspace_resource=lambda: selected_workspace(corpus)
settings["corpus"]=corpus
class SelectedAsset:
    def __init__(self,kind):
        self.kind=kind
    def __str__(self):
        from ingestion.parser_runner import read_json
        scope,index=assets(WEB_OPTIONS.get()["corpus"])
        return scope.name if self.kind=="snapshot" else read_json(index/"index_manifest.json")["collection"]
app.SNAPSHOT,app.COLLECTION=SelectedAsset("snapshot"),SelectedAsset("collection")
token=WEB_OPTIONS.set(settings)
try:
    app.main()
finally:
    WEB_OPTIONS.reset(token)
