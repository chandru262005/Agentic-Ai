"""
Retriever Tool - High-level interface for vector retrieval operations
"""

from embedding import ContentEmbeddingProcessor
from typing import List, Dict, Any, Optional

class RetrieverTool:
    """
    High-level tool for creating and managing retrievers
    Provides simple methods for common retrieval operations
    """
    
    def __init__(self):
        """Initialize the retriever tool"""
        self.processors = {}  # Store multiple processors by name
        self.active_processor = None
        
    def create_knowledge_base(self, name: str, urls: List[str] = None, chunk_size: int = 500, chunk_overlap: int = 100) -> Dict[str, Any]:
        """
        Create a new knowledge base from URLs
        
        Args:
            name: Name for the knowledge base
            urls: List of URLs to process (optional)
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            
        Returns:
            Dictionary with creation results
        """
        print(f"Creating knowledge base: '{name}'")
        
        # Create processor
        processor = ContentEmbeddingProcessor(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.processors[name] = processor
        self.active_processor = processor
        
        results = {
            'name': name,
            'urls_processed': 0,
            'total_chunks': 0,
            'total_embeddings': 0,
            'errors': []
        }
        
        # Process URLs if provided
        if urls:
            for url in urls:
                try:
                    print(f"  Processing: {url}")
                    result = processor.process_url(url)
                    
                    if "error" not in result:
                        embeddings = processor.create_embeddings()
                        results['urls_processed'] += 1
                        results['total_chunks'] += result['chunk_count']
                        results['total_embeddings'] += len(embeddings)
                    else:
                        results['errors'].append(f"{url}: {result['error']}")
                        
                except Exception as e:
                    results['errors'].append(f"{url}: {str(e)}")
        
        print(f"✅ Knowledge base '{name}' created")
        print(f"   URLs processed: {results['urls_processed']}")
        print(f"   Total chunks: {results['total_chunks']}")
        print(f"   Total embeddings: {results['total_embeddings']}")
        
        return results
    
    def add_content(self, knowledge_base: str, urls: List[str]) -> Dict[str, Any]:
        """
        Add more content to existing knowledge base
        
        Args:
            knowledge_base: Name of existing knowledge base
            urls: List of URLs to add
            
        Returns:
            Dictionary with results
        """
        if knowledge_base not in self.processors:
            return {'error': f"Knowledge base '{knowledge_base}' not found"}
        
        processor = self.processors[knowledge_base]
        results = {
            'knowledge_base': knowledge_base,
            'urls_added': 0,
            'chunks_added': 0,
            'embeddings_added': 0,
            'errors': []
        }
        
        for url in urls:
            try:
                print(f"Adding to '{knowledge_base}': {url}")
                result = processor.process_url(url)
                
                if "error" not in result:
                    embeddings = processor.create_embeddings()
                    results['urls_added'] += 1
                    results['chunks_added'] += result['chunk_count']
                    results['embeddings_added'] += len(embeddings)
                else:
                    results['errors'].append(f"{url}: {result['error']}")
                    
            except Exception as e:
                results['errors'].append(f"{url}: {str(e)}")
        
        return results
    
    def get_retriever(self, knowledge_base: str, search_type: str = "similarity", k: int = 4):
        """
        Get a retriever for a knowledge base
        
        Args:
            knowledge_base: Name of knowledge base
            search_type: Type of search ("similarity")
            k: Number of results to return
            
        Returns:
            Retriever object or None if knowledge base not found
        """
        if knowledge_base not in self.processors:
            print(f"❌ Knowledge base '{knowledge_base}' not found")
            return None
        
        processor = self.processors[knowledge_base]
        vector_store = processor.vector_store
        
        retriever = vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k}
        )
        
        print(f"✅ Created retriever for '{knowledge_base}' (k={k})")
        return retriever
    
    def search(self, knowledge_base: str, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Quick search in a knowledge base
        
        Args:
            knowledge_base: Name of knowledge base
            query: Search query
            k: Number of results to return
            
        Returns:
            List of search results
        """
        retriever = self.get_retriever(knowledge_base, k=k)
        if retriever is None:
            return []
        
        return retriever.invoke(query)
    
    def list_knowledge_bases(self) -> List[Dict[str, Any]]:
        """
        List all available knowledge bases
        
        Returns:
            List of knowledge base information
        """
        bases = []
        for name, processor in self.processors.items():
            stats = processor.vector_store.get_stats()
            bases.append({
                'name': name,
                'total_vectors': stats['total_vectors'],
                'vector_dimension': stats['vector_dimension'],
                'chunk_size': processor.chunk_size,
                'chunk_overlap': processor.chunk_overlap
            })
        return bases
    
    def get_stats(self, knowledge_base: str = None) -> Dict[str, Any]:
        """
        Get statistics for knowledge base(s)
        
        Args:
            knowledge_base: Specific knowledge base name (optional)
            
        Returns:
            Statistics dictionary
        """
        if knowledge_base:
            if knowledge_base not in self.processors:
                return {'error': f"Knowledge base '{knowledge_base}' not found"}
            
            processor = self.processors[knowledge_base]
            return {
                'name': knowledge_base,
                'stats': processor.vector_store.get_stats(),
                'chunk_config': {
                    'chunk_size': processor.chunk_size,
                    'chunk_overlap': processor.chunk_overlap
                }
            }
        else:
            # Return stats for all knowledge bases
            all_stats = {}
            for name, processor in self.processors.items():
                all_stats[name] = processor.vector_store.get_stats()
            return all_stats
    
    def clear_knowledge_base(self, knowledge_base: str) -> bool:
        """
        Clear a knowledge base
        
        Args:
            knowledge_base: Name of knowledge base to clear
            
        Returns:
            True if cleared successfully
        """
        if knowledge_base not in self.processors:
            print(f"❌ Knowledge base '{knowledge_base}' not found")
            return False
        
        self.processors[knowledge_base].vector_store.clear()
        print(f"✅ Cleared knowledge base '{knowledge_base}'")
        return True
    
    def delete_knowledge_base(self, knowledge_base: str) -> bool:
        """
        Delete a knowledge base entirely
        
        Args:
            knowledge_base: Name of knowledge base to delete
            
        Returns:
            True if deleted successfully
        """
        if knowledge_base not in self.processors:
            print(f"❌ Knowledge base '{knowledge_base}' not found")
            return False
        
        del self.processors[knowledge_base]
        if self.active_processor and hasattr(self.active_processor, 'vector_store'):
            if id(self.active_processor.vector_store) == id(self.processors.get(knowledge_base, {}).get('vector_store')):
                self.active_processor = None
        
        print(f"✅ Deleted knowledge base '{knowledge_base}'")
        return True

# Convenience functions
def create_retriever_tool() -> RetrieverTool:
    """Create a new retriever tool instance"""
    return RetrieverTool()

def quick_search(urls: List[str], query: str, k: int = 3) -> List[Dict[str, Any]]:
    """
    Quick one-time search across URLs
    
    Args:
        urls: List of URLs to search
        query: Search query
        k: Number of results
        
    Returns:
        List of search results
    """
    tool = RetrieverTool()
    tool.create_knowledge_base("temp", urls)
    results = tool.search("temp", query, k)
    return results
