import streamlit as st
import chromadb
from groq import Groq
from dotenv import load_dotenv
import os
from pathlib import Path
from datetime import datetime
from langchain.text_splitter import RecursiveCharacterTextSplitter

from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
import time
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import logging
import traceback

# Document loaders
import PyPDF2
from docx import Document as DocxDocument
from io import BytesIO
import re

load_dotenv()

# Logging setup
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page config
st.set_page_config(
    page_title="PAiKA",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1.5rem 0;
        animation: slideDown 0.8s ease-out;
    }
    
    @keyframes slideDown {
        from { opacity: 0; transform: translateY(-30px); }
        to { opacity: 1; transform: translateY(0); }
    }
    
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 1rem;
        text-align: center;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
        transition: transform 0.3s;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 12px 24px rgba(0,0,0,0.15);
    }
    
    .success-banner {
        background: linear-gradient(90deg, #11998e 0%, #38ef7d 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
    }
    
    .keyboard-hint {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 0.5rem;
        margin: 0.5rem 0;
        border-radius: 0.25rem;
    }
    
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
</style>
""", unsafe_allow_html=True)

# ===== CACHED FUNCTIONS =====

@st.cache_resource(show_spinner=False)
def load_chroma_client():
    return chromadb.PersistentClient(path="./paika_complete_db")

import streamlit as st
from groq import Groq

def load_groq_client():
    api_key = st.secrets.get("GROQ_API_KEY")

    if not api_key:
        st.error("GROQ_API_KEY missing. Add it in Streamlit Secrets.")
        st.stop()

    return Groq(api_key=api_key)


@st.cache_resource(show_spinner=False)
def load_reranker_model():
    return CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

@st.cache_resource(show_spinner=False)
def load_text_splitter():
    return RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

# ===== HELPER FUNCTIONS =====

def process_file_content(file_bytes, filename):
    """Process file and return content"""
    ext = Path(filename).suffix.lower()
    
    try:
        if ext in ['.txt', '.md']:
            return file_bytes.decode('utf-8'), ext
        elif ext == '.pdf':
            pdf = PyPDF2.PdfReader(BytesIO(file_bytes))
            content = "\n".join([page.extract_text() for page in pdf.pages])
            return content, ext
        elif ext == '.docx':
            doc = DocxDocument(BytesIO(file_bytes))
            content = "\n".join([p.text for p in doc.paragraphs])
            return content, ext
    except Exception as e:
        logger.error(f"Error processing {filename}: {e}")
        return None, None
    
    return None, None

def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

@st.cache_resource(show_spinner=False)
def build_bm25_index(_collection, chunk_count):
    """Build a BM25 keyword index over every chunk in the collection.
    chunk_count is passed as the cache key so this rebuilds after uploads change it."""
    data = _collection.get()
    tokenized = [tokenize(doc) for doc in data['documents']]
    bm25 = BM25Okapi(tokenized) if tokenized else None
    return bm25, data['ids'], data['documents'], data['metadatas']

def rewrite_query_with_history(current_question, chat_history, client):
    """Rewrite a follow-up question into a standalone question using recent chat history."""
    if not chat_history:
        return current_question

    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-6:]
    )

    rewrite_prompt = f"""Given the conversation history below and a follow-up question, rewrite the follow-up question as a standalone question that includes any context it depends on. If the question is already standalone, return it unchanged. Output only the rewritten question, nothing else.

Conversation history:
{history_text}

Follow-up question: {current_question}

Standalone question:"""

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": rewrite_prompt}],
            max_tokens=150,
            temperature=0
        )
        rewritten = response.choices[0].message.content.strip()
        return rewritten if rewritten else current_question
    except Exception as e:
        logger.error(f"Query rewrite failed: {e}")
        return current_question

def load_usage_log():
    try:
        with open('./usage_log.json', 'r') as f:
            return json.load(f)
    except:
        return []

def save_usage_log(log):
    with open('./usage_log.json', 'w') as f:
        json.dump(log, f)

# ===== INITIALIZE =====

chroma_client = load_chroma_client()
groq_client = load_groq_client()
reranker = load_reranker_model()
text_splitter = load_text_splitter()

try:
    collection = chroma_client.get_collection("paika_complete")
except:
    collection = chroma_client.create_collection("paika_complete")

# Session state
if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'usage_log' not in st.session_state:
    st.session_state.usage_log = load_usage_log()

if 'performance_stats' not in st.session_state:
    st.session_state.performance_stats = {
        'total_queries': 0,
        'avg_response_time': 0,
        'total_files_processed': 0,
        'cache_hits': 0
    }

if 'show_keyboard_shortcuts' not in st.session_state:
    st.session_state.show_keyboard_shortcuts = False

# ===== HEADER =====

st.markdown('<h1 class="main-header">PAiKA</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: #666; font-size: 1.2rem;">RAG System with Analytics</p>', unsafe_allow_html=True)

# ===== SIDEBAR =====

with st.sidebar:
    st.title("Control Panel")
    
    # Quick stats
    st.subheader("Quick Stats")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{collection.count()}</h3>
            <p>Chunks</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{len(st.session_state.usage_log)}</h3>
            <p>Queries</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # File upload
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose files",
        type=['txt', 'md', 'pdf', 'docx'],
        accept_multiple_files=True,
        help="Supported: TXT, MD, PDF, DOCX"
    )
    
    if uploaded_files:
        if st.button("Process Files", type="primary", use_container_width=True):
            progress_bar = st.progress(0)
            status = st.empty()
            
            start_time = time.time()
            success_count = 0
            error_count = 0
            
            for i, file in enumerate(uploaded_files):
                try:
                    status.info(f"Processing {file.name}...")
                    
                    file_bytes = file.read()
                    content, file_type = process_file_content(file_bytes, file.name)
                    
                    if content and len(content.strip()) > 0:
                        # Remove any chunks from a previous upload of this same
                        # filename so re-processing replaces rather than duplicates.
                        existing = collection.get(where={"filename": file.name})
                        if existing['ids']:
                            collection.delete(ids=existing['ids'])

                        chunks = text_splitter.split_text(content)

                        timestamp = datetime.now().timestamp()
                        chunk_ids = [f"{file.name}_{timestamp}_{j}" for j in range(len(chunks))]
                        metadatas = [{
                            "filename": file.name,
                            "file_type": file_type,
                            "chunk_index": j,
                            "total_chunks": len(chunks),
                            "upload_date": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        } for j in range(len(chunks))]
                        
                        collection.add(
                            documents=chunks,
                            ids=chunk_ids,
                            metadatas=metadatas
                        )
                        
                        success_count += 1
                        status.success(f"{file.name} ({len(chunks)} chunks)")
                    else:
                        error_count += 1
                        status.error(f"{file.name} is empty")
                        
                except Exception as e:
                    error_count += 1
                    logger.error(f"Error processing {file.name}: {e}")
                    status.error(f"{file.name}: {str(e)}")
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            elapsed = time.time() - start_time
            
            if success_count > 0:
                st.balloons()
                status.markdown(f"""
                <div class="success-banner">
                    {success_count} files processed in {elapsed:.2f}s!
                </div>
                """, unsafe_allow_html=True)
            
            if error_count > 0:
                st.warning(f"{error_count} files failed")
            
            st.session_state.performance_stats['total_files_processed'] += success_count
            time.sleep(2)
            st.rerun()
    
    st.divider()
    
    # Settings
    st.subheader("Settings")
    
    use_reranking = st.toggle(
        "Use Re-ranking",
        value=True,
        help="Slower but more accurate results"
    )
    
    use_streaming = st.toggle(
        "Streaming Responses",
        value=True,
        help="Display responses as they generate"
    )
    
    n_results = st.slider(
        "Number of Results",
        min_value=1,
        max_value=10,
        value=5,
        help="More results = better context but slower"
    )
    
    st.divider()
    
    # Keyboard shortcuts toggle
    if st.button("Keyboard Shortcuts", use_container_width=True):
        st.session_state.show_keyboard_shortcuts = not st.session_state.show_keyboard_shortcuts
    
    if st.session_state.show_keyboard_shortcuts:
        st.markdown("""
        <div class="keyboard-hint">
        <b>Shortcuts:</b><br>
        • Ctrl+K: Focus search<br>
        • Ctrl+N: New chat<br>
        • Ctrl+S: Export data<br>
        • Ctrl+/: Show this help
        </div>
        """, unsafe_allow_html=True)
    
    st.divider()
    
    # Actions
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    
    with col2:
        if st.button("Reset Stats", use_container_width=True):
            st.session_state.performance_stats = {
                'total_queries': 0,
                'avg_response_time': 0,
                'total_files_processed': 0,
                'cache_hits': 0
            }
            st.session_state.usage_log = []
            save_usage_log([])
            st.rerun()
    
    if st.button("Export All Data", use_container_width=True, type="primary"):
        export_data = {
            'total_chunks': collection.count(),
            'total_queries': len(st.session_state.usage_log),
            'performance_stats': st.session_state.performance_stats,
            'usage_log': st.session_state.usage_log
        }
        st.download_button(
            "Download",
            json.dumps(export_data, indent=2),
            "paika_export.json",
            "application/json",
            use_container_width=True
        )

# ===== MAIN CONTENT =====

# ===== MAIN CONTENT =====

# Chat input must be at top-level (Streamlit rule)
prompt = st.chat_input("Ask anything about your documents...")

# Tabs
tab1, tab2, tab3 = st.tabs(["Chat", "Analytics", "Documents"])

with tab1:
    st.subheader("Chat with Your Documents")
    
    # Display messages
    for msg in st.session_state.messages:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])
            
            if 'metadata' in msg and msg['metadata']:
                with st.expander("Details"):
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Time", f"{msg['metadata'].get('response_time', 0):.2f}s")
                    with col2:
                        st.metric("Sources", msg['metadata'].get('sources_count', 0))
                    with col3:
                        st.metric("Reranked", "Yes" if msg['metadata'].get('reranked') else "No")
                    if msg['metadata'].get('search_query'):
                        st.caption(f"Searched as: \"{msg['metadata']['search_query']}\"")
    
    # Chat logic (NO st.chat_input here)
    if prompt:
        query_start = time.time()
        
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)
        
        with st.chat_message("assistant"):
            if collection.count() == 0:
                answer = "Please upload documents first!"
                metadata = {}
                success = False
            else:
                try:
                    chat_history_before = st.session_state.messages[:-1]

                    with st.spinner("Searching..."):
                        search_query = rewrite_query_with_history(
                            prompt, chat_history_before, groq_client
                        )
                        search_start = time.time()
                        results = collection.query(
                            query_texts=[search_query],
                            n_results=min(40, collection.count())
                        )
                        search_time = time.time() - search_start

                        if results['documents'][0]:
                            if use_reranking:
                                rerank_start = time.time()

                                candidates = {}
                                for doc_id, doc, meta in zip(
                                    results['ids'][0],
                                    results['documents'][0],
                                    results['metadatas'][0]
                                ):
                                    candidates[doc_id] = {'content': doc, 'metadata': meta}

                                # Hybrid search: pull in keyword (BM25) matches vector
                                # search alone might miss when exact wording doesn't
                                # match semantically nearby chunks.
                                bm25, bm25_ids, bm25_docs, bm25_metas = build_bm25_index(
                                    collection, collection.count()
                                )
                                if bm25 is not None:
                                    bm25_scores = bm25.get_scores(tokenize(search_query))
                                    top_bm25_idx = sorted(
                                        range(len(bm25_scores)),
                                        key=lambda i: bm25_scores[i],
                                        reverse=True
                                    )[:20]
                                    for i in top_bm25_idx:
                                        if bm25_scores[i] > 0 and bm25_ids[i] not in candidates:
                                            candidates[bm25_ids[i]] = {
                                                'content': bm25_docs[i],
                                                'metadata': bm25_metas[i]
                                            }

                                candidates = list(candidates.values())
                                pairs = [(search_query, c['content']) for c in candidates]
                                scores = reranker.predict(pairs)
                                
                                for cand, score in zip(candidates, scores):
                                    cand['score'] = float(score)
                                
                                candidates.sort(key=lambda x: x['score'], reverse=True)
                                top_results = candidates[:n_results]
                                rerank_time = time.time() - rerank_start
                            else:
                                top_results = [{
                                    'content': doc,
                                    'metadata': meta,
                                    'score': 1 - dist
                                } for doc, meta, dist in zip(
                                    results['documents'][0][:n_results],
                                    results['metadatas'][0][:n_results],
                                    results['distances'][0][:n_results]
                                )]
                                rerank_time = 0
                            
                            context = ""
                            for i, result in enumerate(top_results, 1):
                                context += f"\n\n[{i}] {result['metadata']['filename']}\n{result['content']}"
                            
                            gen_start = time.time()

                            history_text = "\n".join(
                                f"{m['role'].capitalize()}: {m['content']}"
                                for m in chat_history_before[-6:]
                            )

                            prompt_text = f"""Conversation so far:
{history_text if history_text else "(no previous messages)"}

Based on the following information:
{context}

Question: {prompt}

Provide a helpful and accurate answer:"""
                            
                            if use_streaming:
                                placeholder = st.empty()
                                full_response = ""
                                
                                stream = groq_client.chat.completions.create(
                                    model="llama-3.3-70b-versatile",
                                    messages=[{"role": "user", "content": prompt_text}],
                                    max_tokens=1000,
                                    temperature=0.7,
                                    stream=True
                                )
                                
                                for chunk in stream:
                                    if chunk.choices[0].delta.content:
                                        full_response += chunk.choices[0].delta.content
                                        placeholder.markdown(full_response + "▌")
                                
                                placeholder.markdown(full_response)
                                answer = full_response
                            else:
                                response = groq_client.chat.completions.create(
                                    model="llama-3.3-70b-versatile",
                                    messages=[{"role": "user", "content": prompt_text}],
                                    max_tokens=1000,
                                    temperature=0.7
                                )
                                answer = response.choices[0].message.content
                                st.markdown(answer)
                            
                            gen_time = time.time() - gen_start
                            total_time = time.time() - query_start
                            
                            metadata = {
                                'response_time': total_time,
                                'search_time': search_time,
                                'rerank_time': rerank_time,
                                'gen_time': gen_time,
                                'sources_count': len(top_results),
                                'reranked': use_reranking,
                                'search_query': search_query if search_query != prompt else None
                            }
                            
                            success = True
                        else:
                            answer = "No relevant information found."
                            metadata = {}
                            success = False
                
                except Exception as e:
                    logger.error(traceback.format_exc())
                    answer = f"Error: {e}"
                    metadata = {}
                    success = False
                    st.error(answer)
        
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "metadata": metadata
        })
        
        st.session_state.usage_log.append({
            'timestamp': datetime.now().isoformat(),
            'query': prompt,
            'response_time': metadata.get('response_time', 0),
            'success': success
        })
        save_usage_log(st.session_state.usage_log)
        
        st.session_state.performance_stats['total_queries'] += 1
        prev_avg = st.session_state.performance_stats['avg_response_time']
        n = st.session_state.performance_stats['total_queries']
        st.session_state.performance_stats['avg_response_time'] = \
            (prev_avg * (n - 1) + metadata.get('response_time', 0)) / n
        
        st.rerun()


with tab2:
    st.subheader("System Analytics")
    
    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    
    total_chunks = collection.count()
    total_queries = len(st.session_state.usage_log)
    avg_response = st.session_state.performance_stats['avg_response_time']
    
    successful = sum(1 for q in st.session_state.usage_log if q.get('success', False))
    success_rate = (successful / total_queries * 100) if total_queries > 0 else 0
    
    with col1:
        st.metric("Chunks", total_chunks)
    with col2:
        st.metric("Queries", total_queries)
    with col3:
        st.metric("Avg Time", f"{avg_response:.2f}s")
    with col4:
        st.metric("Success", f"{success_rate:.1f}%")
    
    if st.session_state.usage_log:
        st.divider()
        
        # Usage trends
        df_usage = pd.DataFrame([
            {
                'timestamp': datetime.fromisoformat(q['timestamp']),
                'response_time': q.get('response_time', 0),
                'success': q.get('success', False)
            }
            for q in st.session_state.usage_log
        ])
        
        df_usage['date'] = df_usage['timestamp'].dt.date
        daily_queries = df_usage.groupby('date').size().reset_index(name='queries')
        
        fig = px.line(
            daily_queries,
            x='date',
            y='queries',
            title='Query Activity Over Time'
        )
        fig.update_traces(line_color='#667eea', line_width=3)
        st.plotly_chart(fig, use_container_width=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_time = px.histogram(
                df_usage,
                x='response_time',
                title='Response Time Distribution'
            )
            fig_time.update_traces(marker_color='#764ba2')
            st.plotly_chart(fig_time, use_container_width=True)
        
        with col2:
            success_count = df_usage['success'].value_counts()
            fig_success = go.Figure(data=[go.Pie(
                labels=['Success', 'Failed'],
                values=[success_count.get(True, 0), success_count.get(False, 0)],
                hole=0.4
            )])
            st.plotly_chart(fig_success, use_container_width=True)
    else:
        st.info("Start chatting to see analytics!")

with tab3:
    st.subheader("Document Library")
    
    if total_chunks > 0:
        all_data = collection.get()
        
        file_types = Counter()
        files_info = {}
        
        for meta in all_data['metadatas']:
            ftype = meta.get('file_type', 'unknown')
            fname = meta.get('filename', 'Unknown')
            
            file_types[ftype] += 1
            
            if fname not in files_info:
                files_info[fname] = {
                    'chunks': 0,
                    'type': ftype,
                    'date': meta.get('upload_date', 'Unknown')
                }
            files_info[fname]['chunks'] += 1
        
        col1, col2 = st.columns(2)
        
        with col1:
            fig_types = go.Figure(data=[go.Pie(
                labels=list(file_types.keys()),
                values=list(file_types.values()),
                hole=0.4
            )])
            fig_types.update_layout(title="File Types")
            st.plotly_chart(fig_types, use_container_width=True)
        
        with col2:
            df_files = pd.DataFrame([
                {'File': k, 'Chunks': v['chunks']}
                for k, v in files_info.items()
            ]).sort_values('Chunks', ascending=False).head(10)
            
            fig_chunks = px.bar(df_files, x='File', y='Chunks', title='Top Files')
            st.plotly_chart(fig_chunks, use_container_width=True)
        
        st.divider()
        
        df_inventory = pd.DataFrame([
            {
                'Filename': k,
                'Chunks': v['chunks'],
                'Type': v['type'],
                'Date': v['date']
            }
            for k, v in files_info.items()
        ])
        
        st.dataframe(df_inventory, use_container_width=True)
    else:
        st.info("No documents yet!")

# Footer
st.divider()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Chunks", collection.count())
with col2:
    st.metric("Messages", len(st.session_state.messages))
with col3:
    st.metric("Processed", st.session_state.performance_stats['total_files_processed'])
with col4:
    st.metric("Queries", st.session_state.performance_stats['total_queries'])

st.caption("PAiKA - RAG System with Analytics")   