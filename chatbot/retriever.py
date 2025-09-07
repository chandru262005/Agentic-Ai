"""
Simple retriever using InMemoryVectorStore with Qdrant-like interface
"""

from embedding import InMemoryVectorStore, ContentEmbeddingProcessor

class Retriever:
    """
    Retriever class that mimics Qdrant's as_retriever interface
    """
    
    def __init__(self, vector_store: InMemoryVectorStore, processor: ContentEmbeddingProcessor = None, search_type: str = "similarity", search_kwargs: dict = None):
        """
        Initialize retriever
        
        Args:
            vector_store: The InMemoryVectorStore object
            processor: ContentEmbeddingProcessor for creating query embeddings
            search_type: Type of search ("similarity")
            search_kwargs: Search parameters like {"k": 1}
        """
        self.vector_store = vector_store
        self.processor = processor
        self.search_type = search_type
        self.search_kwargs = search_kwargs or {"k": 4}
    
    def invoke(self, query: str):
        """
        Invoke the retriever with a query
        
        Args:
            query: Search query string
            
        Returns:
            List of relevant documents
        """
        if self.processor:
            k = self.search_kwargs.get("k", 4)
            return self.processor.search_similar_chunks(query, k=k)
        else:
            # Fallback - return first k texts
            k = self.search_kwargs.get("k", 4)
            return [{'text': text, 'score': 0.0} for text in self.vector_store.texts[:k]]

def as_retriever(vector_store: InMemoryVectorStore, processor: ContentEmbeddingProcessor = None, search_type: str = "similarity", search_kwargs: dict = None):
    """
    Create a retriever from InMemoryVectorStore with Qdrant-like interface
    
    Args:
        vector_store: The InMemoryVectorStore object
        processor: ContentEmbeddingProcessor for creating query embeddings
        search_type: Type of search ("similarity")
        search_kwargs: Search parameters like {"k": 1}
    
    Returns:
        Retriever: Configured retriever object
    """
    return Retriever(vector_store, processor, search_type, search_kwargs)

# Usage example matching Qdrant pattern
if __name__ == "__main__":
    # Create and populate vector store
    processor = ContentEmbeddingProcessor()
    processor.process_url("https://en.wikipedia.org/wiki/Spider-Man")
    processor.create_embeddings()
    
    # Get the vector store
    vector_store = processor.vector_store
    
    # Create retriever with Qdrant-like interface
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 2},
    )
    
    # Alternative way (direct function call)
    # retriever = as_retriever(
    #     vector_store, 
    #     processor,
    #     search_type="similarity",
    #     search_kwargs={"k": 2}
    # )
    
    # Use retriever
    results = retriever.invoke("What are Spider-Man's powers?")
    print(f"✅ Found {len(results)} results")
    
    for i, result in enumerate(results, 1):
        print(f"{i}. Score: {result['score']:.4f}")
        print(f"   Text: {result['text'][:80]}...")
