import sys
import os
from typing import Dict, Any, List, Tuple
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import semantic_search as sbert_search
import numpy as np
import torch
import random
import sys

# ----------------------------------------------------------------------
# 2. FPML SEMANTIC SEARCH MODEL (Embedding and Search)
# ----------------------------------------------------------------------

class HuggingFaceSemanticSearchModel:
    """
    Uses sentence-transformers to create a semantic search index 
    over FpML tag descriptions. It loads the specialized model directly
    from the Hugging Face Hub for optimized and fast startup.
    """
    # NOTE: This is the Hugging Face ID. Replace 'thelocalhost' with your actual username.
    MODEL_ID = 'thelocalhost/fpml-semantic-model' 

    def __init__(self, structural_model_data: Dict[str, Any]):
        """
        Initializes the model, loads the transformer, and builds the corpus.
        """
        self.structural_data = structural_model_data
        self.model = None
        self.corpus: List[str] = []
        self.corpus_embeddings: np.ndarray = np.array([])
        self.tag_map: List[str] = []
        self.is_ready = False
        
        print(f"\nInitializing Semantic Search Model...")
        self.initialize_model()

    def initialize_model(self):
        """
        Loads the specialized SBERT model from the Hugging Face Hub.
        """
        try:
            print(f"Loading specialized model from Hugging Face Hub: {self.MODEL_ID}...")
            # SentenceTransformer automatically handles downloading and caching the model weights 
            # when given a Hugging Face model ID (like 'all-MiniLM-L6-v2').
            self.model = SentenceTransformer(self.MODEL_ID)
            
            # 3. Build the searchable corpus
            self.corpus = []
            self.tag_map = []
            
            # ... (Corpus building logic - Unchanged) ...
            for tag_name, details in self.structural_data.items():
                description = details.get('description', 'No description provided.')
                corpus_document = f"[{tag_name}]: {description}"
                
                self.corpus.append(corpus_document)
                self.tag_map.append(tag_name) 

            # 4. Compute embeddings for the entire corpus
            print(f"Computing embeddings for {len(self.corpus)} FpML tags...")
            self.corpus_embeddings = self.model.encode(
                self.corpus, 
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True 
            )
            
            self.is_ready = True
            print("✅ Semantic Search Model is ready.")

        except Exception as e:
            print(f"Error during model initialization or embedding: {e}", file=sys.stderr)
            self.is_ready = False

    def semantic_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        # ... (semantic_search function body - Unchanged) ...
        """
        Performs a semantic search against the FpML corpus.
        """
        if not self.is_ready:
            return [{"status": "Semantic search model is not initialized."}]

        query_embedding = self.model.encode(query, convert_to_tensor=True, normalize_embeddings=True)

        hits = sbert_search(query_embedding, self.corpus_embeddings, top_k=top_k)
        
        results = []
        structural_model = self.structural_data
        
        for hit in hits[0]:
            score = hit['score']
            index = hit['corpus_id']
            tag_name = self.tag_map[index]
            details = structural_model.get(tag_name, {})

            results.append({
                'Tag Name': tag_name,
                'Score': f"{score:.4f}",
                'Description': details.get('description', 'N/A'),
                'Location': details.get('location_type', 'N/A'),
                'Source XSD': details.get('source_xsd', 'N/A')
            })
            
        return results