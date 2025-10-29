import streamlit as st
import os
from datetime import datetime
import time
import hashlib
from pathlib import Path
import tempfile

# Document processing
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
import torch

# Set page config
st.set_page_config(
    page_title="Document Q&A System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Modern, professional color scheme
st.markdown("""
<style>
    /* Main background - Clean white/light gray */
    .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%);
    }
    
    /* Hide sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }
    
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 1400px;
    }
    
    /* Headers */
    h1 {
        color: #1e293b;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    
    h2 {
        color: #334155;
        font-weight: 600;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    
    h3 {
        color: #475569;
        font-weight: 600;
    }
    
    /* Cards and containers */
    .stAlert {
        background-color: white;
        border-radius: 12px;
        padding: 1rem;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        border: 1px solid #e2e8f0;
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #0ea5e9 0%, #06b6d4 100%);
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 1.5rem;
        font-weight: 600;
        transition: all 0.3s;
        box-shadow: 0 2px 4px rgba(14, 165, 233, 0.3);
    }
    
    .stButton>button:hover {
        background: linear-gradient(135deg, #0284c7 0%, #0891b2 100%);
        box-shadow: 0 4px 6px rgba(14, 165, 233, 0.4);
        transform: translateY(-1px);
    }
    
    /* File uploader */
    [data-testid="stFileUploader"] {
        background-color: white;
        border-radius: 12px;
        padding: 1.5rem;
        border: 2px dashed #cbd5e1;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #0ea5e9;
    }
    
    /* Text input */
    .stTextInput>div>div>input {
        background-color: white;
        border-radius: 8px;
        border: 1px solid #cbd5e1;
        padding: 0.75rem;
        font-size: 1rem;
    }
    
    .stTextInput>div>div>input:focus {
        border-color: #0ea5e9;
        box-shadow: 0 0 0 3px rgba(14, 165, 233, 0.1);
    }
    
    /* Chat messages */
    .user-message {
        background: linear-gradient(135deg, #0ea5e9 0%, #06b6d4 100%);
        color: white;
        padding: 1rem 1.25rem;
        border-radius: 16px 16px 4px 16px;
        margin: 0.75rem 0;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        max-width: 80%;
        margin-left: auto;
    }
    
    .assistant-message {
        background: white;
        color: #1e293b;
        padding: 1rem 1.25rem;
        border-radius: 16px 16px 16px 4px;
        margin: 0.75rem 0;
        border-left: 4px solid #0ea5e9;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        max-width: 80%;
    }
    
    .system-message {
        background: #dbeafe;
        color: #1e40af;
        padding: 0.75rem 1rem;
        border-radius: 8px;
        margin: 0.75rem 0;
        font-size: 0.9em;
        border-left: 3px solid #3b82f6;
        text-align: center;
    }
    
    /* Document cards */
    .doc-card {
        background: white;
        padding: 1.25rem;
        border-radius: 12px;
        margin: 0.75rem 0;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        transition: all 0.3s;
    }
    
    .doc-card:hover {
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-color: #0ea5e9;
    }
    
    /* Progress bars */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #0ea5e9 0%, #06b6d4 100%);
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        color: #0ea5e9;
        font-size: 1.5rem;
        font-weight: 700;
    }
    
    /* Info boxes */
    .info-box {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        margin: 1rem 0;
    }
    
    /* Header section */
    .header-section {
        background: linear-gradient(135deg, #0ea5e9 0%, #06b6d4 100%);
        padding: 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    /* Stats container */
    .stats-container {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'vectorstore' not in st.session_state:
    st.session_state.vectorstore = None
if 'documents' not in st.session_state:
    st.session_state.documents = []
if 'embeddings' not in st.session_state:
    st.session_state.embeddings = None
if 'rag_chain' not in st.session_state:
    st.session_state.rag_chain = None
if 'response_times' not in st.session_state:
    st.session_state.response_times = []
if 'cache' not in st.session_state:
    st.session_state.cache = {}
if 'total_chunks' not in st.session_state:
    st.session_state.total_chunks = 0
if 'llm_loaded' not in st.session_state:
    st.session_state.llm_loaded = False
if 'llm' not in st.session_state:
    st.session_state.llm = None

# Default configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "google/flan-t5-base"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
K_DOCUMENTS = 3

def format_docs(docs):
    """Format retrieved documents for context"""
    return "\n\n".join(doc.page_content for doc in docs)

@st.cache_resource
def load_local_llm(model_name):
    """Load local LLM model - cached to prevent reloading"""
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float32
        )
        pipe = pipeline(
            "text2text-generation",
            model=model,
            tokenizer=tokenizer,
            max_length=512,
            temperature=0.3,
            do_sample=True
        )
        return HuggingFacePipeline(pipeline=pipe)
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

# Header
st.markdown("""
<div class="header-section">
    <h1 style="color: white; margin: 0;">📚 Document Q&A System</h1>
    <p style="margin: 0.5rem 0 0 0; font-size: 1.1rem; opacity: 0.95;">
        RAG Application using LangChain & ChromaDB
    </p>
</div>
""", unsafe_allow_html=True)

# Auto-load model on first run
if not st.session_state.llm_loaded:
    with st.spinner("🔄 Initializing AI model... Please wait..."):
        llm = load_local_llm(LLM_MODEL)
        if llm:
            st.session_state.llm = llm
            st.session_state.llm_loaded = True
            st.success("✅ AI Model loaded successfully!")
            time.sleep(1)
            st.rerun()

# Statistics Dashboard
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("📄 Documents", len(st.session_state.documents))
with col2:
    st.metric("🧩 Chunks", st.session_state.total_chunks)
with col3:
    st.metric("💬 Messages", len(st.session_state.messages))
with col4:
    avg_time = sum(st.session_state.response_times) / len(st.session_state.response_times) if st.session_state.response_times else 0
    st.metric("⚡ Avg Response", f"{avg_time:.2f}s")

st.markdown("---")

# Document upload section
st.markdown("## 📁 Upload Documents")
st.markdown("Upload your documents to build the knowledge base for Q&A")

col1, col2 = st.columns([3, 1])
with col1:
    uploaded_files = st.file_uploader(
        "Supported formats: PDF, TXT, DOCX",
        type=['pdf', 'txt', 'docx'],
        accept_multiple_files=True,
        label_visibility="collapsed"
    )

with col2:
    process_button = st.button("🚀 Process Documents", use_container_width=True, disabled=not uploaded_files)

# Process documents
if process_button and uploaded_files:
    with st.spinner("Processing documents..."):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            # Initialize embeddings
            status_text.text("Loading embedding model...")
            progress_bar.progress(10)
            
            if st.session_state.embeddings is None:
                st.session_state.embeddings = HuggingFaceEmbeddings(
                    model_name=EMBEDDING_MODEL,
                    model_kwargs={'device': 'cpu'},
                    encode_kwargs={'normalize_embeddings': True}
                )
            
            # Process each file
            all_documents = []
            for idx, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")
                progress_bar.progress(20 + (idx * 40 // len(uploaded_files)))
                
                # Save to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_path = tmp_file.name
                
                # Load document based on type
                try:
                    if uploaded_file.name.endswith('.pdf'):
                        loader = PyPDFLoader(tmp_path)
                    elif uploaded_file.name.endswith('.txt'):
                        loader = TextLoader(tmp_path)
                    elif uploaded_file.name.endswith('.docx'):
                        loader = Docx2txtLoader(tmp_path)
                    
                    documents = loader.load()
                    
                    # Store document info
                    st.session_state.documents.append({
                        'name': uploaded_file.name,
                        'size': len(uploaded_file.getvalue()),
                        'pages': len(documents),
                        'uploaded_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    })
                    
                    all_documents.extend(documents)
                finally:
                    os.unlink(tmp_path)
            
            # Split documents
            status_text.text("Splitting documents into chunks...")
            progress_bar.progress(60)
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                length_function=len
            )
            splits = text_splitter.split_documents(all_documents)
            st.session_state.total_chunks = len(splits)
            
            # Create vector store
            status_text.text("Creating vector embeddings...")
            progress_bar.progress(80)
            
            if st.session_state.vectorstore is None:
                st.session_state.vectorstore = Chroma.from_documents(
                    documents=splits,
                    embedding=st.session_state.embeddings,
                    persist_directory="./chroma_db"
                )
            else:
                st.session_state.vectorstore.add_documents(splits)
            
            # Create RAG chain
            status_text.text("Setting up Q&A system...")
            progress_bar.progress(90)
            
            # Create prompt template
            template = """Answer the question based on the following context. If you cannot answer based on the context, say "I don't have enough information to answer that."

Context: {context}

Question: {question}

Answer:"""
            
            prompt = PromptTemplate.from_template(template)
            
            # Create retriever
            retriever = st.session_state.vectorstore.as_retriever(
                search_kwargs={"k": K_DOCUMENTS}
            )
            
            # Create RAG chain
            st.session_state.rag_chain = (
                {"context": retriever | format_docs, "question": RunnablePassthrough()}
                | prompt
                | st.session_state.llm
                | StrOutputParser()
            )
            
            progress_bar.progress(100)
            status_text.text("✅ Processing complete!")
            time.sleep(1)
            st.success(f"✅ Successfully processed {len(uploaded_files)} document(s) with {len(splits)} chunks!")
            st.balloons()
            
        except Exception as e:
            st.error(f"❌ Error processing documents: {str(e)}")
            import traceback
            st.code(traceback.format_exc())

# Display uploaded documents
if st.session_state.documents:
    st.markdown("## 📚 Loaded Documents")
    
    for doc in st.session_state.documents:
        st.markdown(f"""
        <div class="doc-card">
            <strong>📄 {doc['name']}</strong><br>
            <span style="color: #64748b;">
                Size: {doc['size'] / 1024:.2f} KB | Pages/Sections: {doc['pages']} | Uploaded: {doc['uploaded_at']}
            </span>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# Chat interface
st.markdown("## 💬 Ask Questions About Your Documents")

# Action buttons
col1, col2, col3 = st.columns([1, 1, 4])
with col1:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.cache = {}
        st.rerun()

with col2:
    if st.button("📥 Export Chat", use_container_width=True, disabled=not st.session_state.messages):
        chat_export = "\n\n".join([
            f"[{msg['timestamp']}] {msg['role'].upper()}: {msg['content']}"
            for msg in st.session_state.messages
        ])
        st.download_button(
            "Download",
            chat_export,
            file_name=f"chat_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True
        )

# Display chat messages
chat_container = st.container()
with chat_container:
    for message in st.session_state.messages:
        if message['role'] == 'system':
            st.markdown(f"""
            <div class="system-message">
                ℹ️ {message['content']}
            </div>
            """, unsafe_allow_html=True)
        elif message['role'] == 'user':
            st.markdown(f"""
            <div class="user-message">
                <strong>You:</strong> {message['content']}<br>
                <small style="opacity: 0.8;">{message['timestamp']}</small>
            </div>
            """, unsafe_allow_html=True)
        else:
            response_time = message.get('response_time', '')
            st.markdown(f"""
            <div class="assistant-message">
                <strong>🤖 Assistant:</strong> {message['content']}<br>
                <small style="opacity: 0.7; color: #64748b;">{message['timestamp']} {response_time}</small>
            </div>
            """, unsafe_allow_html=True)

# Chat input
if st.session_state.rag_chain is not None:
    st.markdown("### Ask a Question")
    
    col1, col2 = st.columns([5, 1])
    with col1:
        user_query = st.text_input(
            "Type your question here...",
            placeholder="e.g., What are the main topics discussed in the documents?",
            label_visibility="collapsed",
            key="user_input"
        )
    
    with col2:
        send_button = st.button("🚀 Send", use_container_width=True)
    
    use_cache = st.checkbox("⚡ Use cached responses for faster answers", value=True)
    
    if send_button and user_query:
        # Add user message
        st.session_state.messages.append({
            'role': 'user',
            'content': user_query,
            'timestamp': datetime.now().strftime("%H:%M:%S")
        })
        
        # Check cache
        cache_key = hashlib.md5(user_query.lower().encode()).hexdigest()
        
        if use_cache and cache_key in st.session_state.cache:
            # Use cached response
            cached_response = st.session_state.cache[cache_key]
            st.session_state.messages.append({
                'role': 'assistant',
                'content': f"⚡ (Cached) {cached_response}",
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'response_time': '(0.01s)'
            })
            st.rerun()
        else:
            # Generate new response
            with st.spinner("🤔 Analyzing documents and generating response..."):
                start_time = time.time()
                
                try:
                    answer = st.session_state.rag_chain.invoke(user_query)
                    
                    # Clean up the answer
                    if isinstance(answer, str):
                        answer = answer.strip()
                        if "Answer:" in answer:
                            answer = answer.split("Answer:")[-1].strip()
                    
                    response_time = time.time() - start_time
                    st.session_state.response_times.append(response_time)
                    
                    # Cache the response
                    st.session_state.cache[cache_key] = answer
                    
                    # Add assistant message
                    st.session_state.messages.append({
                        'role': 'assistant',
                        'content': answer,
                        'timestamp': datetime.now().strftime("%H:%M:%S"),
                        'response_time': f"({response_time:.2f}s)"
                    })
                    
                    st.rerun()
                    
                except Exception as e:
                    st.error(f"❌ Error generating response: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
else:
    st.info("👆 Please upload and process documents to start asking questions!")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #64748b; font-size: 0.9em; padding: 1rem;'>
    <p><strong>RAG Document Q&A System</strong> - Powered by LangChain & ChromaDB</p>
    <p>🔒 Fully local processing | 🚀 Fast retrieval | 💾 Smart caching</p>
</div>
""", unsafe_allow_html=True)