from langchain_text_splitters import RecursiveCharacterTextSplitter
from web_extrct import WebContentExtractor
from typing import List, Dict, Any, Optional
import os
import google.generativeai as genai
from dotenv import load_dotenv
import numpy as np

# Load environment variables
load_dotenv()

class InMemoryVectorStore:
    """
    Simple in-memory vector store for storing and retrieving embeddings
    """
    
    def __init__(self):
        self.vectors = []
        self.texts = []
        self.metadata = []
        self.ids = []
    
    def add_vectors(self, vectors: List[List[float]], texts: List[str], metadata: List[Dict] = None, ids: List[str] = None):
        """
        Add vectors with their corresponding texts and metadata
        Prevents adding duplicate texts
        
        Args:
            vectors: List of embedding vectors
            texts: List of original text chunks
            metadata: Optional metadata for each vector
            ids: Optional IDs for each vector
        """
        if not metadata:
            metadata = [{}] * len(vectors)
        if not ids:
            ids = [f"doc_{len(self.vectors) + i}" for i in range(len(vectors))]
        
        # Filter out duplicates based on text content
        new_vectors = []
        new_texts = []
        new_metadata = []
        new_ids = []
        
        for i, text in enumerate(texts):
            if text not in self.texts:  # Simple duplicate check
                new_vectors.append(vectors[i])
                new_texts.append(text)
                new_metadata.append(metadata[i])
                new_ids.append(ids[i])
        
        if new_vectors:
            self.vectors.extend(new_vectors)
            self.texts.extend(new_texts)
            self.metadata.extend(new_metadata)
            self.ids.extend(new_ids)
            
            print(f"Added {len(new_vectors)} new vectors to in-memory store")
            print(f"Total vectors in store: {len(self.vectors)}")
        else:
            print("No new vectors added - all were duplicates")
            print(f"Total vectors in store: {len(self.vectors)}")
    
    def similarity_search(self, query_vector: List[float], k: int = 3) -> List[Dict]:
        """
        Find most similar vectors using cosine similarity
        
        Args:
            query_vector: Query embedding vector
            k: Number of similar results to return
            
        Returns:
            List of similar documents with scores
        """
        if not self.vectors:
            return []
        
        # Convert to numpy arrays for efficient computation
        query_arr = np.array(query_vector)
        vectors_arr = np.array(self.vectors)
        
        # Calculate cosine similarities
        similarities = []
        for i, vector in enumerate(vectors_arr):
            # Cosine similarity = dot product / (norm1 * norm2)
            similarity = np.dot(query_arr, vector) / (np.linalg.norm(query_arr) * np.linalg.norm(vector))
            similarities.append((similarity, i))
        
        # Sort by similarity (highest first)
        similarities.sort(reverse=True)
        
        # Return top k results
        results = []
        for similarity, idx in similarities[:k]:
            results.append({
                "text": self.texts[idx],
                "score": float(similarity),
                "metadata": self.metadata[idx],
                "id": self.ids[idx],
                "index": idx
            })
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        return {
            "total_vectors": len(self.vectors),
            "vector_dimension": len(self.vectors[0]) if self.vectors else 0,
            "total_texts": len(self.texts),
            "total_metadata": len(self.metadata),
            "total_ids": len(self.ids)
        }
    
    def clear(self):
        """Clear all stored vectors"""
        self.vectors.clear()
        self.texts.clear()
        self.metadata.clear()
        self.ids.clear()
        print("Vector store cleared")
    
    def as_retriever(self, search_type: str = "similarity", search_kwargs: dict = None):
        """
        Create a retriever interface like Qdrant
        
        Args:
            search_type: Type of search ("similarity")
            search_kwargs: Search parameters like {"k": 1}
            
        Returns:
            Retriever object
        """
        # Import here to avoid circular imports
        from retriever import Retriever
        
        # Use the processor reference if available
        processor = getattr(self, 'processor', None)
        return Retriever(self, processor, search_type, search_kwargs)

class ContentEmbeddingProcessor:


    """
    Processes web content and splits it into chunks for embedding
    Uses WebContentExtractor and LangChain text splitter
    """
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 100):
        """
        Initialize the embedding processor
        
        Args:
            chunk_size: Size of each text chunk in characters
            chunk_overlap: Number of characters to overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        self.web_extractor = None
        self.chunks = []
        self.embeddings = []
        self.vector_store = InMemoryVectorStore()
        self.vector_store.processor = self  # Add reference to processor
        self.metadata = {}
    
    def process_url(self, url: str) -> Dict[str, Any]:
        """
        Extract content from URL and split into chunks
        
        Args:
            url: The URL to process
            
        Returns:
            Dictionary containing chunks and metadata
        """
        print(f"Processing URL: {url}")
        
        # Create web extractor object
        self.web_extractor = WebContentExtractor(url)
        
        # Extract content
        print("Extracting content...")
        extracted_data = self.web_extractor.extract_content()
        
        if "error" in extracted_data:
            return {"error": extracted_data["error"], "chunks": [], "chunk_count": 0}
        
        # Get text content
        text_content = self.web_extractor.get_text_content()
        
        if not text_content:
            return {"error": "No text content extracted", "chunks": [], "chunk_count": 0}
        
        print(f"Extracted {len(text_content)} characters of content")
        
        # Split content into chunks
        print("Splitting content into chunks...")
        self.chunks = self.text_splitter.split_text(text_content)
        
        # Store metadata
        self.metadata = {
            "url": url,
            "title": self.web_extractor.title,
            "content_length": len(text_content),
            "chunk_count": len(self.chunks),
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "description": self.web_extractor.metadata.get("description", "")
        }
        
        # Display results
        print(f"\n{'='*50}")
        print(f"CONTENT CHUNKING RESULTS")
        print(f"{'='*50}")
        print(f"URL: {url}")
        print(f"Title: {self.web_extractor.title}")
        print(f"Original content length: {len(text_content)} characters")
        print(f"Number of chunks created: {len(self.chunks)}")
        print(f"Chunk size: {self.chunk_size} characters")
        print(f"Chunk overlap: {self.chunk_overlap} characters")
        print(f"Average chunk length: {sum(len(chunk) for chunk in self.chunks) // len(self.chunks) if self.chunks else 0} characters")
        print(f"{'='*50}")
        
        return {
            "chunks": self.chunks,
            "metadata": self.metadata,
            "chunk_count": len(self.chunks),
            "web_data": extracted_data
        }
    
    def get_chunk_preview(self, num_previews: int = 3) -> List[str]:
        """
        Get preview of first few chunks
        
        Args:
            num_previews: Number of chunks to preview
            
        Returns:
            List of chunk previews
        """
        if not self.chunks:
            return []
        
        previews = []
        for i, chunk in enumerate(self.chunks[:num_previews]):
            preview = chunk[:200] + "..." if len(chunk) > 200 else chunk
            previews.append(f"Chunk {i+1}: {preview}")
        
        return previews
    
    def get_chunk_stats(self) -> Dict[str, Any]:
        """
        Get detailed statistics about the chunks
        
        Returns:
            Dictionary with chunk statistics
        """
        if not self.chunks:
            return {"error": "No chunks available"}
        
        chunk_lengths = [len(chunk) for chunk in self.chunks]
        
        return {
            "total_chunks": len(self.chunks),
            "min_chunk_length": min(chunk_lengths),
            "max_chunk_length": max(chunk_lengths),
            "average_chunk_length": sum(chunk_lengths) // len(chunk_lengths),
            "total_characters": sum(chunk_lengths),
            "chunk_size_setting": self.chunk_size,
            "overlap_setting": self.chunk_overlap
        }
    
    def save_chunks_to_file(self, filename: str = None) -> str:
        """
        Save chunks to a text file
        
        Args:
            filename: Optional filename, auto-generated if not provided
            
        Returns:
            Path to saved file
        """
        if not self.chunks:
            return "No chunks to save"
        
        if not filename:
            # Generate filename from URL
            url_safe = self.metadata.get("url", "content").replace("https://", "").replace("http://", "").replace("/", "_").replace(":", "")[:50]
            filename = f"chunks_{url_safe}.txt"
        
        filepath = os.path.join(os.getcwd(), filename)
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                f.write(f"Content Chunks from: {self.metadata.get('url', 'Unknown')}\n")
                f.write(f"Title: {self.metadata.get('title', 'Unknown')}\n")
                f.write(f"Total Chunks: {len(self.chunks)}\n")
                f.write(f"Chunk Size: {self.chunk_size}, Overlap: {self.chunk_overlap}\n")
                f.write(f"{'='*60}\n\n")
                
                for i, chunk in enumerate(self.chunks, 1):
                    f.write(f"CHUNK {i}:\n")
                    f.write(f"{'-'*40}\n")
                    f.write(f"{chunk}\n")
                    f.write(f"\n{'='*60}\n\n")
            
            print(f"Chunks saved to: {filepath}")
            return filepath
        except Exception as e:
            return f"Error saving chunks: {str(e)}"
    
    def search_in_chunks(self, search_term: str) -> List[Dict[str, Any]]:
        """
        Search for a term across all chunks
        
        Args:
            search_term: Term to search for
            
        Returns:
            List of matching chunks with metadata
        """
        if not self.chunks:
            return []
        
        matches = []
        search_term = search_term.lower()
        
        for i, chunk in enumerate(self.chunks):
            if search_term in chunk.lower():
                matches.append({
                    "chunk_index": i + 1,
                    "chunk_content": chunk,
                    "chunk_preview": chunk[:300] + "..." if len(chunk) > 300 else chunk
                })
        
        return matches
    
    def create_embeddings(self) -> List[List[float]]:
        """
        Convert chunks into vector embeddings using Google GenAI
        
        Returns:
            List of embedding vectors for each chunk
        """
        if not self.chunks:
            print("No chunks available. Please process a URL first.")
            return []
        
        # Configure Google GenAI with API key
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            print("Error: GEMINI_API_KEY not found in environment variables")
            return []
        
        genai.configure(api_key=api_key)
        
        print(f"Creating embeddings for {len(self.chunks)} chunks...")
        
        embeddings = []
        try:
            for i, chunk in enumerate(self.chunks):
                print(f"Processing chunk {i+1}/{len(self.chunks)}")
                
                # Use Google's embedding model
                result = genai.embed_content(
                    model="models/embedding-001",
                    content=chunk,
                    task_type="retrieval_document"
                )
                
                embeddings.append(result['embedding'])
            
            self.embeddings = embeddings
            print(f"Successfully created {len(embeddings)} embeddings!")
            
            # Show embedding statistics
            if embeddings:
                embedding_dim = len(embeddings[0])
                print(f"Embedding dimension: {embedding_dim}")
                print(f"Total embeddings: {len(embeddings)}")
            
            # Store embeddings in vector store
            self.store_embeddings_in_memory()
            
            return embeddings
            
        except Exception as e:
            print(f"Error creating embeddings: {str(e)}")
            return []
    
    def get_embedding_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the created embeddings
        
        Returns:
            Dictionary with embedding statistics
        """
        if not self.embeddings:
            return {"error": "No embeddings available"}
        
        return {
            "total_embeddings": len(self.embeddings),
            "embedding_dimension": len(self.embeddings[0]) if self.embeddings else 0,
            "chunks_count": len(self.chunks),
            "embeddings_created": len(self.embeddings) == len(self.chunks)
        }
    
    def store_embeddings_in_memory(self):
        """
        Store the created embeddings in the in-memory vector store
        """
        if not self.embeddings or not self.chunks:
            print("No embeddings or chunks to store")
            return False
        
        # Create metadata for each chunk
        metadata_list = []
        for i, chunk in enumerate(self.chunks):
            metadata_list.append({
                "chunk_index": i + 1,
                "chunk_length": len(chunk),
                "url": self.metadata.get("url", ""),
                "title": self.metadata.get("title", "")
            })
        
        # Create IDs for each chunk
        ids = [f"chunk_{i+1}" for i in range(len(self.chunks))]
        
        # Store in vector store
        self.vector_store.add_vectors(
            vectors=self.embeddings,
            texts=self.chunks,
            metadata=metadata_list,
            ids=ids
        )
        
        print(f"✅ Stored {len(self.embeddings)} embeddings in memory vector store")
        return True
    
    def search_similar_chunks(self, query_text: str, k: int = 3) -> List[Dict]:
        """
        Search for similar chunks using semantic similarity
        
        Args:
            query_text: Text to search for
            k: Number of similar chunks to return
            
        Returns:
            List of similar chunks with similarity scores
        """
        if not self.embeddings:
            print("No embeddings available. Create embeddings first.")
            return []
        
        # Create embedding for query text
        try:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                print("Error: GEMINI_API_KEY not found")
                return []
            
            genai.configure(api_key=api_key)
            
            print(f"Creating embedding for query: '{query_text[:50]}...'")
            
            result = genai.embed_content(
                model="models/embedding-001",
                content=query_text,
                task_type="retrieval_query"
            )
            
            query_vector = result['embedding']
            
            # Search in vector store
            similar_chunks = self.vector_store.similarity_search(query_vector, k=k)
            
            print(f"Found {len(similar_chunks)} similar chunks")
            return similar_chunks
            
        except Exception as e:
            print(f"Error searching similar chunks: {str(e)}")
            return []
    
    def get_vector_store_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store"""
        return self.vector_store.get_stats()

def main():
    """
    Simplified main function for creating embeddings from web content
    """
    print("Content Embedding Processor - Vector Embeddings")
    print("=" * 50)
    
    # Get URL from user
    url = input("Enter URL to process: ").strip()
    
    if not url:
        print("No URL provided")
        return
    
    # Add http:// if not present
    if not url.startswith(('http://', 'https://')):
        url = 'http://' + url
    
    # Create processor with default settings
    processor = ContentEmbeddingProcessor()
    
    # Process URL and create chunks
    result = processor.process_url(url)
    
    if "error" in result:
        print(f"Error: {result['error']}")
        return
    
    # Create embeddings from chunks
    embeddings = processor.create_embeddings()
    
    if embeddings:
        # Show embedding statistics
        print(f"\nEmbedding Statistics:")
        stats = processor.get_embedding_stats()
        for key, value in stats.items():
            print(f"  {key}: {value}")
        
        # Show a preview of the first embedding
        if len(embeddings) > 0:
            print(f"\nFirst embedding preview (first 10 values):")
            print(embeddings[0][:10])
    
    else:
        print("Failed to create embeddings")

if __name__ == "__main__":
    # Create a ContentEmbeddingProcessor object
    processor = ContentEmbeddingProcessor(chunk_size=500, chunk_overlap=100)
    
    # Object is ready to use
    print("ContentEmbeddingProcessor object created successfully!")
    print("Available methods:")
    print("- process_url(url): Extract and chunk content from URL")
    print("- create_embeddings(): Convert chunks to vector embeddings")
    print("- get_embedding_stats(): Get embedding statistics")
    print("- get_chunk_preview(num): Get preview of chunks")
    print("- get_chunk_stats(): Get chunking statistics")
    print(f"Default settings: chunk_size={processor.chunk_size}, chunk_overlap={processor.chunk_overlap}")
