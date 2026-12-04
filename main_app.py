import json
import os
import tempfile
import uuid  # Used to create unique IDs for each chunk inserted into Postgres
from urllib.parse import urlparse

import streamlit as st  # UI Framework for rendering the web dashboard
from flashrank import Ranker, RerankRequest  # Cross-Encoder Reranker for scoring relevance
from langchain_community.document_loaders import PyMuPDFLoader  # PDF Reader/Text Extractor
from langchain_community.vectorstores import SupabaseVectorStore  # Vector DB Abstraction for LangChain
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage  # Structured Chat Roles
from langchain_groq import ChatGroq  # Groq Inference Engine wrapper for Llama 3.3
from langchain_huggingface import HuggingFaceEmbeddings  # Local Transformer Embeddings Generator
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Smart Text Chunking Utility
from supabase.client import Client, create_client  # Direct Supabase Client for RPC calls

# -------------------------------
# 1️⃣ Set up Environment & Page Config
# -------------------------------
st.set_page_config(page_title="Groq + Supabase True Hybrid RAG", page_icon="⚡", layout="centered")

groq_api_key = (st.secrets.get("GROQ_API_KEY") or os.getenv("GROQ_API_KEY") or "").strip()
supabase_url = (st.secrets.get("SUPABASE_URL") or os.getenv("SUPABASE_URL") or "").strip()
supabase_key = (st.secrets.get("SUPABASE_KEY") or os.getenv("SUPABASE_KEY") or "").strip()

if not groq_api_key or not supabase_url or not supabase_key:
    st.error("🚨 Missing API Keys. Please check your GROQ_API_KEY, SUPABASE_URL, and SUPABASE_KEY.")
    st.stop()

parsed_url = urlparse(supabase_url)
if parsed_url.scheme != "https" or not parsed_url.netloc.endswith(".supabase.co"):
    st.error(
        f"🚨 Invalid SUPABASE_URL format. Expected 'https://<project-ref>.supabase.co', "
        f"got host: '{parsed_url.netloc or 'empty'}'."
    )
    st.stop()

# -------------------------------
# 2️⃣ Initialize Models & DB Client
# -------------------------------
try:
    llm = ChatGroq(
        model_name="openai/gpt-oss-120b",  # or "llama-3.3-70b-versatile"
        groq_api_key=groq_api_key,
        temperature=0.2,
        streaming=True,
    )
except Exception as e:
    st.error(f"🚨 GROQ ERROR: {e}")
    st.stop()

try:
    supabase: Client = create_client(supabase_url, supabase_key)
except Exception as e:
    st.error(f"🚨 SUPABASE ERROR: {e}")
    st.stop()


@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


vector_store = SupabaseVectorStore(
    client=supabase,
    embedding=get_embeddings(),
    table_name="documents",
    query_name="match_documents",
)


# Initialize FlashRank Reranker
@st.cache_resource
def get_reranker():
    return Ranker()


# -------------------------------
# ⚖️ Comprehensive LLM-as-a-Judge Evaluation Logic
# -------------------------------
def evaluate_rag_response(query: str, context: str, response: str) -> dict:
    """Detailed LLM Judge evaluating Faithfulness, Relevance, Completeness, and Hallucination."""
    judge_prompt = f"""
You are an expert AI evaluator judging a Retrieval-Augmented Generation (RAG) system.
Assess the generated Assistant Answer strictly using the provided User Query and Context.

User Query: {query}
Context: {context}
Assistant Answer: {response}

Evaluation Criteria:
1. faithfulness_score (0.0 to 1.0): Is every claim in the answer directly backed by the Context? (1.0 = Fully grounded, 0.0 = Totally ungrounded).
2. relevance_score (0.0 to 1.0): Does the answer directly address what the user asked? (1.0 = Highly relevant, 0.0 = Irrelevant).
3. completeness_score (0.0 to 1.0): Does the answer cover all key details provided in the context needed to answer the query? (1.0 = Complete, 0.0 = Missing crucial information).
4. overall_score (0.0 to 1.0): Weighted overall quality score reflecting accuracy and utility.
5. hallucination (true/false): Set to true IF the answer contains claims, facts, or assumptions NOT supported by the Context. Otherwise, false.

Respond ONLY with a valid JSON object matching this exact structure:
{{
  "faithfulness_score": 0.95,
  "relevance_score": 0.90,
  "completeness_score": 0.85,
  "overall_score": 0.90,
  "hallucination": false,
  "reasoning": "Clear 1-2 sentence explanation of the evaluation scores."
}}
"""
    try:
        # Deterministic grading using temp=0.0
        eval_llm = ChatGroq(
            model_name="llama-3.3-70b-versatile",
            groq_api_key=groq_api_key,
            temperature=0.0,
        )
        raw_result = eval_llm.invoke([HumanMessage(content=judge_prompt)]).content

        # Parse JSON
        clean_json = raw_result.strip().replace("```json", "").replace("```", "").strip()
        return json.loads(clean_json)
    except Exception as e:
        return {
            "faithfulness_score": 0.0,
            "relevance_score": 0.0,
            "completeness_score": 0.0,
            "overall_score": 0.0,
            "hallucination": True,
            "reasoning": f"Judge failed to parse response: {str(e)}",
        }


# -------------------------------
# 3️⃣ Chat History Management
# -------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "processed_files" not in st.session_state:
    st.session_state.processed_files = set()

st.title("⚡ Groq & Supabase Hybrid RAG")
st.caption("Documents uploaded here are saved permanently with Hybrid Indexing (BM25 Full-Text + Vector RRF).")

# -------------------------------
# 4️⃣ Sidebar & File Uploading
# -------------------------------
with st.sidebar:
    st.header("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs to the database",
        type=["pdf"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for uploaded_file in uploaded_files:
            if uploaded_file.name not in st.session_state.processed_files:
                with st.spinner(f"Indexing {uploaded_file.name} to Supabase..."):
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_file_path = tmp_file.name
                    try:
                        loader = PyMuPDFLoader(tmp_file_path)
                        docs = loader.load()

                        if not docs:
                            st.warning(f"No extractable text found in {uploaded_file.name}.")
                            continue

                        # Chunking setup
                        text_splitter = RecursiveCharacterTextSplitter(
                            chunk_size=1200,
                            chunk_overlap=200,
                            separators=["\n\n", "\n", " ", ""],
                        )
                        splits = text_splitter.split_documents(docs)

                        # Generate embeddings explicitly so embedding errors are distinct from Supabase errors
                        embeddings = get_embeddings()
                        texts = [doc.page_content for doc in splits]
                        metadatas = [doc.metadata for doc in splits]
                        vectors = embeddings.embed_documents(texts)
                        chunk_ids = [str(uuid.uuid4()) for _ in range(len(splits))]

                        vector_store.add_embeddings(
                            texts=texts,
                            embeddings=vectors,
                            metadatas=metadatas,
                            ids=chunk_ids,
                        )

                        st.session_state.processed_files.add(uploaded_file.name)
                        st.success(f"✅ Loaded: {uploaded_file.name} ({len(splits)} chunks)")
                    except Exception as e:
                        st.error(f"Failed to process {uploaded_file.name}: {e}")
                    finally:
                        if os.path.exists(tmp_file_path):
                            os.remove(tmp_file_path)
    st.divider()
    if st.button("Clear Screen"):
        st.session_state.messages = []
        st.session_state.processed_files = set()
        st.rerun()

# -------------------------------
# 5️⃣ Display Chat History
# -------------------------------
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    elif isinstance(msg, AIMessage):
        st.chat_message("assistant").write(msg.content)

# -------------------------------
# 6️⃣ User Input & True Hybrid RAG Logic
# -------------------------------
user_query = st.chat_input("Start Querying...")
if user_query:
    st.chat_message("user").write(user_query)

    # Step A: Condense chat history into a standalone search query
    search_query = user_query
    if len(st.session_state.messages) > 0:
        with st.spinner("Formulating standalone search query..."):
            condense_prompt = (
                "Given the following conversation and a follow-up question, rephrase the follow-up question "
                "to be a standalone question, in its original language, containing all necessary context.\n\n"
                f"Chat History:\n{st.session_state.messages[-4:]}\n\n"
                f"Follow-up Input: {user_query}\n\n"
                "Standalone Question:"
            )
            search_query = llm.invoke([HumanMessage(content=condense_prompt)]).content

    # Step B: True Hybrid Search (BM25 Full-Text + Vector Cosine + RRF)
    context = ""
    try:
        embeddings = get_embeddings()
        query_vector = embeddings.embed_query(search_query)

        # Calls SQL match_documents function with RRF logic
        response = supabase.rpc(
            "match_documents",
            {
                "query_embedding": query_vector,
                "query_text": search_query,
                "match_count": 40,  # Broad candidate pool for RRF
            },
        ).execute()

        if response.data:
            st.info(f"Database retrieved {len(response.data)} matching candidates via RRF Hybrid Search. Reranking...")

            # Format database results for FlashRank
            pass_passages = [
                {
                    "id": idx,
                    "text": doc.get("content", doc.get("text", "")),
                    "meta": {"source": doc.get("metadata", {})},
                }
                for idx, doc in enumerate(response.data)
            ]

            # Perform FlashRank Cross-Encoder Reranking
            ranker = get_reranker()
            rerank_request = RerankRequest(query=search_query, passages=pass_passages)
            reranked_results = ranker.rerank(rerank_request)

            # Take top 10 post-rerank blocks
            top_n = reranked_results[:10]
            context = "\n\n".join([r["text"] for r in top_n])
            st.success("Successfully reranked down to top 10 most relevant chunks.")

    except Exception as e:
        st.error(f"Hybrid Search or Reranking failed: {e}")

    # Step C: Construct LLM Prompt Input
    system_instruction = (
        "You are a strict document QA assistant. Answer the question using ONLY the facts explicitly "
        "stated in the Context below. Do not use outside knowledge or make assumptions. "
        "If the answer cannot be directly derived from the context, respond strictly with: "
        "'I cannot find that in the documents.'\n\n"
        f"Context:\n{context if context else 'No context found.'}"
    )

    recent_messages = st.session_state.messages[-6:]
    messages_for_llm = [SystemMessage(content=system_instruction)]
    messages_for_llm.extend(recent_messages)
    messages_for_llm.append(HumanMessage(content=user_query))

    # Step D: Response Generation & LLM-as-a-Judge Evaluation
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""
        try:
            # Stream response to user UI
            for chunk in llm.stream(messages_for_llm):
                full_response += chunk.content
                response_placeholder.markdown(full_response + "▌")
            response_placeholder.markdown(full_response)

            # Save interaction
            st.session_state.messages.append(HumanMessage(content=user_query))
            st.session_state.messages.append(AIMessage(content=full_response))

            # -------------------------------
            # ⚖️ Execute Detailed Judge Evaluation
            # -------------------------------
            with st.status("⚖️ Running Multi-Metric LLM Evaluation...", expanded=True) as status:
                eval_metrics = evaluate_rag_response(
                    query=user_query,
                    context=context,
                    response=full_response,
                )

                faithfulness = eval_metrics.get("faithfulness_score", 0.0)
                relevance = eval_metrics.get("relevance_score", 0.0)
                completeness = eval_metrics.get("completeness_score", 0.0)
                overall = eval_metrics.get("overall_score", 0.0)
                is_hallucination = eval_metrics.get("hallucination", False)
                reasoning = eval_metrics.get("reasoning", "No evaluation details available.")

                # Dynamic header based on hallucination state
                if is_hallucination:
                    status.update(label="🚨 LLM Judge: Grounding Issue / Hallucination Warning Detected", state="error")
                else:
                    status.update(label="✅ LLM Judge: Grounded & Validated Answer", state="complete")

                # Visual Metric Dashboard Display
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Faithfulness", f"{faithfulness:.2f}")
                col2.metric("Relevance", f"{relevance:.2f}")
                col3.metric("Completeness", f"{completeness:.2f}")
                col4.metric("Overall Score", f"{overall:.2f}")

                st.markdown("---")
                if is_hallucination:
                    st.error(f"**Hallucination Status:** `TRUE` ⚠️\n\n**Judge Analysis:** {reasoning}")
                else:
                    st.success(f"**Hallucination Status:** `FALSE` ✅\n\n**Judge Analysis:** {reasoning}")

        except Exception as e:
            st.error(f"An error occurred during response generation: {e}")
