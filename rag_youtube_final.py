import streamlit as st
import os
import time
from youtube_transcript_api import YouTubeTranscriptApi
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
# from dotenv import load_dotenv

# Load environment variables
# load_dotenv()

# Page configuration
st.set_page_config(
    page_title="YouTube RAG Q&A",
    page_icon="🎥",
    layout="wide"
)

# Title and description
st.title("🎥 YouTube Video Q&A with RAG")
st.markdown("Ask questions about any YouTube video using AI-powered search!")

# Sidebar for configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key input
    st.subheader("🔑 API Key")
    api_key_input = st.text_input(
        "Google Gemini API Key",
        value="",
        type="password",
        placeholder="Enter your API key here",
        help="Get your API key from https://aistudio.google.com/app/apikey"
    )
    
    # Store API key in session state
    if api_key_input:
        st.session_state['gemini_api_key'] = api_key_input
        st.success("✅ API Key set!")
    elif 'gemini_api_key' not in st.session_state:
        st.warning("⚠️ Please enter your Gemini API key to continue")
    
    st.divider()
    
    # Video configuration
    st.subheader("📹 Video Settings")
    video_id = st.text_input(
        "YouTube Video ID", 
        value="",
        placeholder="e.g., Yi-Kv882umU",
        help="Enter the YouTube video ID (the part after 'v=' in the URL)"
    )
    
    st.divider()
    
    # Advanced settings
    st.subheader("⚙️ Advanced Settings")
    
    chunk_size = st.slider("Chunk Size", 300, 2000, 800, 100)
    chunk_overlap = st.slider("Chunk Overlap", 50, 400, 150, 50)
    
    # Always use all chunks
    use_all_chunks = True
    num_chunks = None
    
    st.info("ℹ️ Using ALL chunks for comprehensive answers")
    
    # Debug mode toggle
    show_debug = st.checkbox(
        "🔍 Show Retrieved Chunks (Debug)",
        value=False,
        help="Display which chunks were retrieved for each question"
    )
    
    load_button = st.button("� Load Video", type="primary", use_container_width=True)
    
    if load_button and video_id:
        # Clear ALL vector stores and session data
        keys_to_delete = [key for key in st.session_state.keys() if key.startswith('vs_')]
        for key in keys_to_delete:
            del st.session_state[key]
        
        if 'vector_store' in st.session_state:
            del st.session_state['vector_store']
        if 'current_video_id' in st.session_state:
            del st.session_state['current_video_id']
        if 'messages' in st.session_state:
            st.session_state.messages = []
        
        # Mark that user wants to load this video
        st.session_state['load_requested'] = True
        st.rerun()
    
    if load_button and not video_id:
        st.error("⚠️ Please enter a video ID first!")

# Initialize session state
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'current_video_id' not in st.session_state:
    st.session_state.current_video_id = None

# Functions from rag_youtube.py
def get_transcript(vid_id):
    """Fetch YouTube transcript with better error handling and multiple methods"""
    try:
        # Use the correct API method with instance
        ytt_api = YouTubeTranscriptApi()
        
        # Try to fetch transcript with English as default
        fetched_transcript = ytt_api.fetch(vid_id, languages=['en'])
        
        # Convert to raw data and combine text
        transcript_data = fetched_transcript.to_raw_data()
        full_transcript = " ".join(chunk["text"] for chunk in transcript_data)
        
        return full_transcript, len(full_transcript)
        
    except Exception as e:
        error_msg = str(e)
        
        # Try with other language options if English fails
        try:
            ytt_api = YouTubeTranscriptApi()
            # Try without specifying language (auto-detect)
            fetched_transcript = ytt_api.fetch(vid_id)
            transcript_data = fetched_transcript.to_raw_data()
            full_transcript = " ".join(chunk["text"] for chunk in transcript_data)
            return full_transcript, len(full_transcript)
        except:
            pass
        
        # Provide helpful error messages
        if "Too Many Requests" in error_msg or "Could not retrieve" in error_msg or "blocking requests" in error_msg:
            return None, """⚠️ YouTube is blocking requests. This usually happens because:

1. Too many requests from your IP
2. Using a cloud provider IP (AWS, Google Cloud, Azure, etc.)

**Solutions:**
- Wait 5-10 minutes and try again
- Use a different network/VPN
- Try a different video ID to test
- The video might not have transcripts enabled"""
        
        elif "TranscriptsDisabled" in error_msg or "Subtitles are disabled" in error_msg or "disabled" in error_msg.lower():
            return None, "❌ This video has transcripts/captions disabled by the creator."
        
        elif "VideoUnavailable" in error_msg or "Video unavailable" in error_msg or "does not exist" in error_msg:
            return None, "❌ This video is unavailable, private, or doesn't exist."
        
        else:
            return None, f"❌ Error: {error_msg}\n\nTip: Make sure the video ID is correct and the video has captions enabled."

def create_chunks(transcript, _chunk_size, _chunk_overlap):
    """Create document chunks from transcript"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=_chunk_size, 
        chunk_overlap=_chunk_overlap
    )
    chunks = splitter.create_documents([transcript])
    return chunks

def get_vector_store(vid_id, _chunk_size, _chunk_overlap):
    """Create vector store in session state (browser memory only)"""
    # Check if we already have this video's vector store in session
    cache_key = f"vs_{vid_id}_{_chunk_size}_{_chunk_overlap}"
    
    if cache_key in st.session_state:
        return st.session_state[cache_key]
    
    # Create new vector store
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    transcript, length = get_transcript(vid_id)
    if transcript is None:
        st.error(f"Failed to fetch transcript: {length}")
        return None
    
    chunks = create_chunks(transcript, _chunk_size, _chunk_overlap)
    vector_store = FAISS.from_documents(chunks, embeddings)
    
    # Store in session state (browser memory)
    st.session_state[cache_key] = vector_store
    
    return vector_store

def format_docs(retrieved_docs):
    """Format retrieved documents with numbering"""
    formatted_chunks = []
    for i, doc in enumerate(retrieved_docs, 1):
        formatted_chunks.append(f"[Chunk {i}]\n{doc.page_content}")
    
    # Store retrieved docs in session for optional debug display
    st.session_state['last_retrieved_chunks'] = retrieved_docs
    
    return "\n\n---\n\n".join(formatted_chunks)

def get_all_chunks_from_vectorstore(vector_store):
    """Get all chunks from vector store without retrieval/search"""
    # Get all documents directly from the FAISS index
    all_docs = []
    try:
        # Access the docstore to get all documents
        for doc_id in vector_store.index_to_docstore_id.values():
            doc = vector_store.docstore.search(doc_id)
            if doc:
                all_docs.append(doc)
    except:
        # Fallback: use similarity search with very high k
        all_docs = vector_store.similarity_search("", k=100)
    
    return all_docs

def process_question_and_respond(question, response_placeholder, debug_key_prefix):
    """Process a question and stream the response - shared logic for both pending and typed questions"""
    try:
        # Get ALL chunks directly without retrieval
        all_docs = get_all_chunks_from_vectorstore(st.session_state.vector_store)
        context = format_docs(all_docs)
        st.info(f"📚 Using ALL {len(all_docs)} chunks for comprehensive answer")
        
        # Check if API key is available
        if 'gemini_api_key' not in st.session_state or not st.session_state['gemini_api_key']:
            st.error("❌ Please enter your Gemini API key in the sidebar!")
            st.stop()
        
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=st.session_state['gemini_api_key'],
            temperature=0.7
        )
        
        prompt = PromptTemplate(
            template="""You are a helpful assistant that answers questions based on a YouTube video transcript.

IMPORTANT INSTRUCTIONS:
- Read ALL the chunks carefully before answering
- If the answer is in ANY chunk, provide it
- For questions about "intro", "beginning", or "first", look for early/opening statements
- For questions about "speaker" or "who", look for names, introductions, or self-references
- If information is partial, provide what you know and state what's missing
- Be specific and quote relevant parts when possible

Context from the video (multiple chunks):
{context}

Question: {question}

Answer based on the context above:""",
            input_variables=["context", "question"]
        )
        
        # Build chain with pre-fetched context
        chain_input = {"context": context, "question": question}
        main_chain = prompt | llm | StrOutputParser()
        
        # Stream response
        full_response = ""
        for chunk in main_chain.stream(chain_input):
            full_response += chunk
            response_placeholder.markdown(full_response + "▌")
        
        response_placeholder.markdown(full_response)
        
        # Show debug info if enabled
        if show_debug and 'last_retrieved_chunks' in st.session_state:
            with st.expander("🔍 Debug: Retrieved Chunks", expanded=False):
                for i, doc in enumerate(st.session_state['last_retrieved_chunks'], 1):
                    st.text_area(f"Chunk {i}", doc.page_content, height=100, key=f"{debug_key_prefix}_{i}")
        
        return full_response
        
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        return None

# Main application logic
def main():
    # Check if no video is loaded yet
    if not video_id:
        st.info("👈 Enter a YouTube Video ID in the sidebar and click '🚀 Load Video' to get started!")
        st.markdown("""
        ### 📝 How to use:
        1. Go to any YouTube video
        2. Copy the video ID from the URL (the part after `v=`)
        3. Paste it in the sidebar
        4. Click **Load Video**
        5. Ask questions about the video!
        
        ### 💡 Example Video IDs:
        - `Yi-Kv882umU` - Python Software Foundation interview
        - `dQw4w9WgXcQ` - Popular music video
        """)
        return
    
    # Check if user requested to load video
    if st.session_state.get('load_requested', False):
        st.session_state['load_requested'] = False
        
        # Clear old vector stores when video changes
        if st.session_state.current_video_id != video_id:
            keys_to_delete = [key for key in st.session_state.keys() if key.startswith('vs_') and video_id not in key]
            for key in keys_to_delete:
                del st.session_state[key]
        
        with st.spinner(f"🔄 Loading video {video_id}..."):
            # Get transcript info
            transcript, length = get_transcript(video_id)
            if transcript is None:
                # Display formatted error message
                st.error(length)
                
                # Show helpful tips
                with st.expander("💡 Troubleshooting Tips"):
                    st.markdown("""
                    ### Common Issues and Solutions:
                    
                    **1. IP Blocking**
                    - Wait 5-10 minutes before trying again
                    - Use a VPN or different network
                    - Avoid making too many requests in a short time
                    
                    **2. Video Issues**
                    - Check if the video ID is correct
                    - Verify the video exists and is public
                    - Ensure transcripts/captions are enabled
                    
                    **3. Alternative Videos to Test**
                    Try these known working video IDs:
                    - `dQw4w9WgXcQ`
                    - `jNQXAC9IVRw`
                    - `9bZkp7q19f0`
                    """)
                
                st.session_state.current_video_id = None
                return
            
            st.success(f"✅ Transcript loaded: {length} characters")
            
            # Create vector store (stored in session state)
            vector_store = get_vector_store(video_id, chunk_size, chunk_overlap)
            if vector_store is None:
                st.session_state.current_video_id = None
                return
            
            st.session_state.vector_store = vector_store
            st.session_state.current_video_id = video_id
            
            # Display video info
            st.info(f"📊 Created {len(create_chunks(transcript, chunk_size, chunk_overlap))} chunks")
            
            # Clear chat history when video changes
            st.session_state.messages = []
    
    # Check if vector store is ready
    if 'vector_store' not in st.session_state or st.session_state.current_video_id != video_id:
        st.warning("⚠️ Please click '🚀 Load Video' to process this video.")
        return
    
    # Display video preview
    col1, col2 = st.columns([2, 1])
    with col1:
        st.video(f"https://www.youtube.com/watch?v={video_id}")
    with col2:
        st.markdown("### 💡 Quick Actions")
        if st.button("📝 Summarize Video"):
            st.session_state['pending_question'] = "Summarize the main points of this video"
            st.rerun()
        if st.button("🎯 Key Topics"):
            st.session_state['pending_question'] = "What are the key topics discussed?"
            st.rerun()
        if st.button("👤 Who is speaking?"):
            st.session_state['pending_question'] = "Who is the speaker in this video?"
            st.rerun()
    
    st.divider()
    
    # Chat interface
    st.markdown("### 💬 Ask Questions")
    
    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Process pending question from quick actions
    pending_question = st.session_state.get('pending_question', None)
    if pending_question:
        st.session_state['pending_question'] = None
        
        # Add user message
        st.session_state.messages.append({"role": "user", "content": pending_question})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(pending_question)
        
        # Generate response for pending question
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                response_placeholder = st.empty()
                full_response = process_question_and_respond(
                    pending_question, 
                    response_placeholder, 
                    "debug_pending"
                )
                
                if full_response:
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response
                    })
    
    # Chat input - always visible
    question = st.chat_input("Ask a question about the video...")
    
    if question:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🤔 Thinking..."):
                response_placeholder = st.empty()
                full_response = process_question_and_respond(
                    question, 
                    response_placeholder, 
                    "debug_typed"
                )
                
                if full_response:
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": full_response
                    })
    
    # Clear chat button
    if st.session_state.messages:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

if __name__ == "__main__":
    main()
