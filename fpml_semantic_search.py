from typing import Dict, Any, List, Tuple
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import semantic_search as sbert_search
import numpy as np
import torch
import sys
import random
import os

# ----------------------------------------------------------------------
# 2. FPML SEMANTIC SEARCH MODEL (Embedding and Search)
# ----------------------------------------------------------------------

class GenerateAndSearchSemanticSearchModel:
    """
    Uses sentence-transformers to create a semantic search index 
    over FpML tag descriptions. It prioritizes loading a locally 
    fine-tuned FpML model for optimized performance.
    """
    MODEL_NAME = 'all-MiniLM-L6-v2'
    # Define the expected path for the locally fine-tuned model
    MODEL_PATH = os.path.join("model", "fpml-semantic-model")

    def __init__(self, structural_model_data: Dict[str, Any]):
        """
        Initializes the model, loads the transformer, and builds the corpus.
        
        Args:
            structural_model_data: The .data dictionary from StructuralModel.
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
        Loads the SBERT model, prioritizing the locally saved fine-tuned version,
        and builds the corpus index.
        """
        try:
            # 1. Attempt to load the locally fine-tuned model (fast and optimized)
            if os.path.exists(self.MODEL_PATH):
                print(f"Loading fine-tuned model from local path: {self.MODEL_PATH}...")
                self.model = SentenceTransformer(self.MODEL_PATH)
            else:
                # 2. Fallback: Load the base model (slower, unspecialized)
                print(f"Local fine-tuned model not found. Loading base model: {self.MODEL_NAME}...")
                self.model = SentenceTransformer(self.MODEL_NAME)
            
            # 3. Build the searchable corpus
            self.corpus = []
            self.tag_map = []
            
            # Iterate through the structural data to create rich, searchable documents
            for tag_name, details in self.structural_data.items():
                description = details.get('description', 'No description provided.')
                # Create an enriched document: [TAG_NAME]: DESCRIPTION
                corpus_document = f"[{tag_name}]: {description}"
                
                self.corpus.append(corpus_document)
                self.tag_map.append(tag_name) # Keep track of the original tag name

            # 4. Compute embeddings for the entire corpus
            print(f"Computing embeddings for {len(self.corpus)} FpML tags...")
            # Use multi-process encoding if available, or standard if not
            self.corpus_embeddings = self.model.encode(
                self.corpus, 
                convert_to_tensor=True,
                show_progress_bar=False,
                normalize_embeddings=True # Crucial for cosine similarity
            )
            save_data_to_json(self.corpus_embeddings.cpu().numpy().tolist(), 'fpml_corpus_embeddings.json')
            self.is_ready = True
            print("✅ Semantic Search Model is ready.")

        except ImportError as e:
            print(f"Error: Missing ML dependency ({e}). Please run 'pip install -r requirements.txt'", file=sys.stderr)
            self.is_ready = False
        except Exception as e:
            print(f"Error during model initialization or embedding: {e}", file=sys.stderr)
            self.is_ready = False

    def save_data_to_json(data: Dict[str, List[float]], filename: str):
        """Saves the Python dictionary of embeddings to a JSON file."""
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                # indent=4 makes the file readable
                json.dump(data, f, indent=4)
            print(f"\n✅ All embeddings successfully saved to '{filename}'.")
        except IOError as e:
            print(f"❌ Error: Could not write to file '{filename}'. Reason: {e}")

    def generate_training_data(self, samples: int = 5) -> List[Tuple[str, str]]:
        """
        Generates sample training data pairs for potential model fine-tuning.
        The queries are randomized and more realistic.
        
        The pairs simulate (Query, Positive Example).
        The Positive Example is the enriched corpus document.
        """
        if not self.is_ready:
            print("Model not ready. Cannot generate data.", file=sys.stderr)
            return []
            
        training_pairs = []
        
        # Templates for generating diverse queries
        query_templates = [
            "What is the tag for {description_core}?",
            "How to define a {description_core} in FpML?",
            "Find the element that handles {description_core}.",
            "I need the FpML tag related to {tag_name} and {description_core}.",
            "Show me the definition for {description_core}.",
            "Which element is responsible for {description_core}?",
            "Can you give me the FpML tag for {tag_name}?",
            "What is the structure of {tag_name}?",
            "The FpML tag for {description_core}."
        ]
        
        tag_items = list(self.structural_data.items())
        
        for i, (tag_name, details) in enumerate(tag_items):
            if i >= samples:
                break
                
            raw_description = details.get('description', f'FpML element {tag_name}.')
            
            # 1. Process description to create a 'core' phrase for the query
            description_core = raw_description.lower()
            for phrase in ["a code.", "the time.", "the date.", "an indication."]:
                description_core = description_core.replace(phrase, "")
            
            description_core = description_core.strip().split('.')[0] # Use only the first sentence
            
            # 2. Select a random template and format the query
            template = random.choice(query_templates)
            
            try:
                # Use format to insert tag_name and description_core dynamically
                query = template.format(
                    description_core=description_core,
                    tag_name=tag_name
                ).capitalize()
            except KeyError:
                 # Fallback if a template tries to use a variable not present
                query = f"Find the element related to {description_core.capitalize()}."
                
            # 3. Define the target (positive) document from the corpus
            positive_example = f"[{tag_name}]: {raw_description}"
            
            training_pairs.append((query, positive_example))
            
        return training_pairs

    def semantic_search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Performs a semantic search against the FpML corpus.
        
        Args:
            query (str): Natural language query (e.g., "how to represent a currency trade").
            top_k (int): Number of top results to return.
            
        Returns:
            List[Dict]: List of best-matching tags with their score and structural details.
        """
        if not self.is_ready:
            return [{"status": "Semantic search model is not initialized."}]

        # 1. Encode the query
        query_embedding = self.model.encode(query, convert_to_tensor=True, normalize_embeddings=True)

        # 2. Calculate cosine similarity (or use the built-in utility)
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