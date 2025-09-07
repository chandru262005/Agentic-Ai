"""
LangGraph implementation with Retriever Tool and LLM as nodes
"""

from typing import Dict, Any, List, Literal
from langgraph.graph import StateGraph, START,END
from typing_extensions import TypedDict
from retriever_tool import RetrieverTool
import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Define the state
class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    query: str
    urls: List[str]
    documents: List[Dict[str, Any]]
    response: str
    retriever_success: bool
    llm_success: bool
    error: str

class RAGNodes:
    """
    RAG nodes for LangGraph
    """
    
    def __init__(self):
        """Initialize the nodes"""
        # Initialize retriever tool
        self.retriever_tool = RetrieverTool()
        
        # Initialize LLM (Google Gemini)
        self.llm = self._setup_llm()
    
    def _setup_llm(self):
        """Setup Google Gemini LLM"""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found in environment variables")
        
        genai.configure(api_key=api_key)
        
        # Create model
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash-lite",
            generation_config=genai.types.GenerationConfig(
                temperature=0.7,
                max_output_tokens=1000,
            )
        )
        
        return model
    
    def retriever_tool_node(self, state: GraphState) -> GraphState:
        """
        Retriever Tool Node - processes URLs, creates embeddings, and retrieves documents
        """
        print("� Retriever Tool Node: Processing URLs and retrieving documents...")
        
        query = state.get('query', '')
        urls = state.get('urls', [])
        
        if not query:
            print("❌ No query provided")
            state['error'] = "No query provided"
            state['retriever_success'] = False
            return state
        
        if not urls:
            print("❌ No URLs provided")
            state['error'] = "No URLs provided"
            state['retriever_success'] = False
            return state
        
        try:
            print(f"   Processing {len(urls)} URLs...")
            
            # Create temporary knowledge base with URLs
            result = self.retriever_tool.create_knowledge_base(
                name="temp_kb",
                urls=urls
            )
            
            if result['errors']:
                print(f"⚠️  Some URLs had errors: {result['errors']}")
            
            print(f"   Created embeddings for {result['total_embeddings']} chunks")
            
            # Now search using the retriever tool
            print(f"   Searching for: '{query}'")
            documents = self.retriever_tool.search("temp_kb", query, k=4)
            
            print(f"   Found {len(documents)} relevant documents")
            
            # Format documents
            formatted_docs = []
            for i, doc in enumerate(documents, 1):
                formatted_docs.append({
                    'id': i,
                    'text': doc['text'],
                    'score': doc['score'],
                    'metadata': doc.get('metadata', {})
                })
            
            state['documents'] = formatted_docs
            state['retriever_success'] = True
            
        except Exception as e:
            print(f"❌ Retriever Tool error: {str(e)}")
            state['documents'] = []
            state['error'] = str(e)
            state['retriever_success'] = False
        
        return state
    
    def llm_node(self, state: GraphState) -> GraphState:
        """
        LLM Node - generates response using retrieved documents
        """
        print("🤖 LLM Node: Generating response...")
        
        query = state.get('query', '')
        documents = state.get('documents', [])
        
        if not query:
            state['response'] = "No query provided"
            state['error'] = "No query provided"
            state['llm_success'] = False
            return state
        
        try:
            # Prepare context from documents
            context = ""
            if documents:
                context = "Here are some relevant documents:\n\n"
                for doc in documents:
                    context += f"Document {doc['id']} (Score: {doc['score']:.4f}):\n"
                    context += f"{doc['text']}\n\n"
            else:
                context = "No relevant documents found.\n\n"
            
            # Create prompt
            prompt = f"""Based on the following context, answer the user's question.

Context:
{context}

Question: {query}

Answer the question based on the provided context. If the context doesn't contain enough information, say you don't know."""
            
            # Generate response
            response = self.llm.generate_content(prompt)
            
            print(f"   Generated response ({len(response.text)} characters)")
            
            state['response'] = response.text
            state['llm_success'] = True
            
        except Exception as e:
            print(f"❌ LLM error: {str(e)}")
            state['response'] = f"Error generating response: {str(e)}"
            state['error'] = str(e)
            state['llm_success'] = False
        
        return state

def create_rag_graph() -> StateGraph:
    """
    Create the RAG graph with retriever tool and LLM as nodes
    """
    # Initialize nodes
    nodes = RAGNodes()
    
    # Create the graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("retriever_tool", nodes.retriever_tool_node)
    workflow.add_node("llm", nodes.llm_node)
    
    # Add edges
    workflow.add_edge(START,"retriever_tool")
    workflow.add_edge("retriever_tool", "llm")
    workflow.add_edge("llm", END)
    
    # Compile the graph
    return workflow.compile()

def run_rag_query(urls: List[str], query: str) -> Dict[str, Any]:
    """
    Run a RAG query using the LangGraph
    
    Args:
        urls: List of URLs to process
        query: User query  
        knowledge_base_name: Name for knowledge base
        k: Number of documents to retrieve
        
    Returns:
        Final state with response
    """
    # Create graph
    graph = create_rag_graph()
    
    # Initial state
    initial_state = {
        "urls": urls,
        "query": query,
        "documents": [],
        "response": "",
        "retriever_success": False,
        "llm_success": False,
        "error": ""
    }
    
    # Run the graph
    print("� Starting RAG LangGraph...")
    final_state = graph.invoke(initial_state)
    print("✅ RAG LangGraph Complete!")
    
    return final_state
