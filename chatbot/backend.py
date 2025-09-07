
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import subprocess
import os
import re
from typing import List, Dict, Any
from langraph import run_rag_query

app = FastAPI()

# In-memory storage for processed URLs and their knowledge bases
processed_urls: Dict[str, Any] = {}
pending_queries: Dict[str, List[str]] = {}  # session_id -> urls waiting for query

# Allow CORS for local Streamlit frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"

def extract_urls(text: str) -> List[str]:
    """Extract URLs from text"""
    url_pattern = re.compile(
        r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
    )
    return url_pattern.findall(text)

def has_urls(text: str) -> bool:
    """Check if text contains URLs"""
    return bool(extract_urls(text))

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    user_message = request.message
    session_id = request.session_id
    
    # Extract URLs from the message
    urls = extract_urls(user_message)
    
    if urls:
        # URLs detected - prepare LangGraph agent
        print(f"🔍 URLs detected: {urls}")
        
        # Store URLs for this session
        pending_queries[session_id] = urls
        
        # Inform user that URLs are being processed
        return {
            "response": f"🔧 I've detected {len(urls)} URL(s) in your message. I'm processing them now and creating embeddings for the content. Please ask me a question about the content from these URLs.",
            "urls_detected": urls,
            "status": "processing_urls"
        }
    
    elif session_id in pending_queries:
        # User has pending URLs and is now asking a query
        urls = pending_queries[session_id]
        print(f"🤖 Running LangGraph agent with URLs: {urls} and query: {user_message}")
        
        try:
            # Run the LangGraph RAG system
            result = run_rag_query(urls, user_message)
            
            # Clean up pending queries for this session
            del pending_queries[session_id]
            
            if result['llm_success']:
                return {
                    "response": result['response'],
                    "documents_found": len(result['documents']),
                    "retriever_success": result['retriever_success'],
                    "status": "success"
                }
            else:
                error_msg = result.get('error', 'Unknown error occurred')
                return {
                    "response": f"❌ I encountered an error while processing your query: {error_msg}",
                    "status": "error"
                }
                
        except Exception as e:
            print(f"❌ LangGraph error: {str(e)}")
            return {
                "response": f"❌ Sorry, I encountered an error while processing your query: {str(e)}",
                "status": "error"
            }
    
    else:
        # No URLs and no pending URLs - use regular LLM
        try:
            python_exe = r"C:/Users/chand/Agentic Ai/venv/Scripts/python.exe"
            result = subprocess.run(
                [python_exe, os.path.join(os.path.dirname(__file__), "invoke.py"), user_message],
                capture_output=True, text=True, check=True
            )
            bot_response = result.stdout.strip()
            return {
                "response": bot_response,
                "status": "normal_chat"
            }
        except subprocess.CalledProcessError as e:
            return {
                "response": f"Error: {e.stderr.strip()}",
                "status": "error"
            }
