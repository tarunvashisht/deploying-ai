"""
Semantic Search Service
Provides semantic search capabilities using ChromaDB.
"""

import chromadb
from chromadb.config import Settings
import os
from typing import List, Optional

class SemanticService:
    """
    Service for semantic search over embedded documents using ChromaDB.
    """
    
    def __init__(self, persist_directory: str = "./chroma_db"):
        """
        Initialize the semantic search service.
        
        Args:
            persist_directory: Directory for ChromaDB persistence
        """
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_db()
    
    def _initialize_db(self):
        """
        Initialize ChromaDB with persistent storage.
        """
        try:
            # Initialize client with persistent storage
            self.client = chromadb.PersistentClient(path=self.persist_directory)
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name="knowledge_base",
                metadata={"description": "Semantic search knowledge base"}
            )
            
            # If collection is empty, add some sample data
            if self.collection.count() == 0:
                self._add_sample_data()
                
        except Exception as e:
            print(f"Error initializing ChromaDB: {e}")
            self.client = None
            self.collection = None
    
    def _add_sample_data(self):
        """
        Add sample documents to the collection.
        You should replace this with your actual dataset.
        """
        sample_docs = [
            {
                "id": "doc1",
                "text": "Prompt engineering is the practice of designing and refining prompts to get better responses from language models. It involves clear instructions, examples, and context.",
                "metadata": {"topic": "AI", "type": "definition"}
            },
            {
                "id": "doc2", 
                "text": "Best practices for AI deployment include monitoring model performance, implementing guardrails, managing costs, and ensuring data privacy.",
                "metadata": {"topic": "AI", "type": "best_practices"}
            },
            {
                "id": "doc3",
                "text": "Semantic search uses embeddings to find relevant documents based on meaning rather than exact keyword matches.",
                "metadata": {"topic": "search", "type": "definition"}
            }
        ]
        
        self.collection.add(
            documents=[doc["text"] for doc in sample_docs],
            ids=[doc["id"] for doc in sample_docs],
            metadatas=[doc["metadata"] for doc in sample_docs]
        )
    
    def search(self, query: str, n_results: int = 3) -> Optional[str]:
        """
        Search for relevant documents based on semantic similarity.
        
        Args:
            query: Search query
            n_results: Number of results to return
            
        Returns:
            Natural language response based on search results
        """
        if not self.collection:
            return "Semantic search service is not available."
        
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=n_results
            )
            
            if not results["documents"] or not results["documents"][0]:
                return "I couldn't find relevant information for your question in my knowledge base."
            
            return self._transform_results(results, query)
            
        except Exception as e:
            return f"An error occurred during search: {str(e)}"
    
    def _transform_results(self, results: dict, query: str) -> str:
        """
        Transform search results into natural language response.
        
        Args:
            results: ChromaDB query results
            query: Original query
            
        Returns:
            Natural language response
        """
        documents = results["documents"][0]
        
        if len(documents) == 0:
            return "I don't have information about that topic."
        
        # Combine top results
        response = f"Based on what I know about '{query}', here's what I found:\n\n"
        
        for i, doc in enumerate(documents[:3], 1):
            response += f"{doc}\n\n"
        
        return response.strip()
    
    def add_document(self, doc_id: str, text: str, metadata: dict = None):
        """
        Add a document to the collection.
        
        Args:
            doc_id: Unique document ID
            text: Document text
            metadata: Optional metadata dictionary
        """
        if self.collection:
            self.collection.add(
                documents=[text],
                ids=[doc_id],
                metadatas=[metadata] if metadata else None
            )
