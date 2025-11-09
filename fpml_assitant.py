import sys
import os
import importlib.resources as resources
from typing import Dict, Any, List
from fpml_semantic_model import FpMLBaseModel
from fpml_semantic_search_model import SemanticSearchModel
from fpml_semantic_search import GenerateAndSearchSemanticSearchModel
from fpml_semantic_model_hugging_face import HuggingFaceSemanticSearchModel

if __name__ == "__main__":
    
    # 1. Locate the data file
    FPML_FILE_PATH = "all_xsd_data.json" 
    
    # Check if the data file exists in the current directory for easy testing
    if not os.path.exists(FPML_FILE_PATH):
        print(f"❌ Error: Data file '{FPML_FILE_PATH}' not found in the current directory.")
        print("Please ensure you have 'all_xsd_data.json' available to run the models.")
        sys.exit(1)
    
    # 2. Initialize the FpML Structural Model
    print("\n" + "="*80)
    print("INITIALIZING STRUCTURAL AND SEMANTIC MODELS")
    print("="*80)
    
    structural_model = FpMLBaseModel(file_path=FPML_FILE_PATH)
    
  # Initialize Semantic Model using the structural data
    semantic_model = HuggingFaceSemanticSearchModel(structural_model_data=structural_model.data)

    # --- Structural Lookup Demo ---
    print("\n" + "#"*80)
    print("STRUCTURAL LOOKUP DEMONSTRATION")
    print("#"*80)
    
    tag_name = "loanTradeNotification"
    tag_details = structural_model.lookup_tag(tag_name)
    print(f"\nDETAILS FOR TAG: {tag_name}")
    if 'status' not in tag_details:
        for key, value in tag_details.items():
            print(f"  {key}: {value}")
    else:
        print(f"  {tag_details['status']}")


    # --- XML Generation Demo ---
    print("\n" + "#"*80)
    print("XML MESSAGE GENERATION DEMONSTRATION")
    print("#"*80)
    
    xml_output = structural_model.generate_xml_message("requestTradeConfirm")
    if 'xml_snippet' in xml_output:
        print("\nGENERATED XML SNIPPET (requestTradeConfirm):")
        print("----------------------------------------")
        print(xml_output['xml_snippet'])
        print("----------------------------------------")
    else:
        print(f"XML Generation Error: {xml_output['status']}")


    # --- Semantic Search Demo with 5 Queries ---
    print("\n" + "#"*80)
    print("SEMANTIC SEARCH DEMONSTRATION (5 Queries)")
    print("#"*80)
    
    search_queries = [
        "What is the message for reporting a security trade?",
        "How do I represent collateral held by a party?",
        "Find the tag used to define the currency amount for payment.",
        "A notification about changes to a loan agreement.",
        "Define the identifier for a party involved in a transaction."
    ]

    for i, search_query in enumerate(search_queries):
        search_results = semantic_model.semantic_search(search_query, top_k=3)
        
        print(f"\n--- QUERY {i+1} ---")
        print(f"QUERY: '{search_query}'")
        print("-----------------------------------------------------------------")
        
        for j, result in enumerate(search_results):
            print(f"Result {j+1} (Score: {result['Score']}): {result['Tag Name']}")
            print(f"  Source: {result['Source XSD']}")
            print(f"  Description: {result['Description'][:100]}...")
            
    # --- Training Data Generation Demo ---
    # print("\n" + "#"*80)
    # print("SAMPLE TRAINING DATA GENERATION (Realistic Queries)")
    # print("#"*80)
    
    # # Generating 5 samples to show the diverse output
    # training_data = semantic_model.generate_training_data(samples=5)
    
    # print("Generated (Query, Positive Example) Pairs:")
    # for query, positive_example in training_data:
    #     print(f"\nQuery: {query}")
    #     print(f"Positive Example (Tag + Description): {positive_example}")