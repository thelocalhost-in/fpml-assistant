import sys
import os
import torch
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

# --- 1. Set up Path and Imports ---
# Ensure the local fpml_semantic_search package is accessible
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'fpml_semantic_search')))

try:
    from fpml_semantic_model import FpMLBaseModel as StructuralModel
    from fpml_semantic_search import  GenerateAndSearchSemanticSearchModel as SemanticSearchModel
    print("✅ Successfully imported FpML models.")
except ImportError as e:
    print(f"❌ Critical Import Error: {e}")
    print("Please ensure your project structure is correct and all dependencies are installed.")
    sys.exit(1)

# --- Configuration ---
FPML_FILE_PATH = "all_xsd_data.json"
MODEL_NAME = SemanticSearchModel.MODEL_NAME
OUTPUT_PATH = SemanticSearchModel.MODEL_PATH
NUM_EPOCHS = 3          # Common starting point for fine-tuning
TRAIN_BATCH_SIZE = 16
TRAINING_SAMPLES = 500  # Number of data points to generate for training

if __name__ == "__main__":
    
    # 2. Check for data file existence
    if not os.path.exists(FPML_FILE_PATH):
        print(f"❌ Error: Data file '{FPML_FILE_PATH}' not found. Cannot proceed.")
        sys.exit(1)

    # 3. Initialize Models to Generate Data
    print("\n" + "="*80)
    print("STEP 1: Generating Training Data")
    print("="*80)
    
    structural_model = StructuralModel(file_path=FPML_FILE_PATH)
    semantic_model = SemanticSearchModel(structural_model_data=structural_model.data)

    # Generate the realistic query/positive example pairs
    raw_data = semantic_model.generate_training_data(samples=TRAINING_SAMPLES)
    print(f"✅ Generated {len(raw_data)} training examples.")
    
    # 4. Convert Raw Data to SBERT InputExample Format
    train_examples = []
    for query, positive_example in raw_data:
        # InputExample requires texts=[query, positive_example] for MNRL loss
        train_examples.append(InputExample(texts=[query, positive_example]))
    
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=TRAIN_BATCH_SIZE)
    
    # 5. Initialize Model and Loss Function
    print("\n" + "="*80)
    print(f"STEP 2: Initializing Model for Fine-Tuning: {MODEL_NAME}")
    print("="*80)

    # Load the base model to start fine-tuning from
    model = SentenceTransformer(MODEL_NAME)
    
    # Use Multiple Negatives Ranking Loss
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    
    # 6. Train the Model
    print("\n" + "="*80)
    print(f"STEP 3: Starting Fine-Tuning for {NUM_EPOCHS} Epochs")
    print("This will take significant time.")
    print("="*80)

    # Fine-tuning process
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=NUM_EPOCHS,
        warmup_steps=int(len(train_dataloader) * NUM_EPOCHS * 0.1), # 10% of total training steps
        output_path=OUTPUT_PATH,
        show_progress_bar=True,
        use_amp=True,  # Use Automatic Mixed Precision for faster training on GPU/modern CPU
        checkpoint_save_steps=len(train_dataloader), # Save checkpoint after each epoch
        optimizer_params={'lr': 2e-5}
    )

    # 7. Final Save (Optional, as model.fit saves checkpoints, but ensures final version is in place)
    print("\n" + "="*80)
    print(f"STEP 4: Fine-Tuning Complete. Saving Final Model to: {OUTPUT_PATH}")
    print("="*80)
    
    model.save(OUTPUT_PATH)
    print("\n✅ FpML Semantic Model successfully fine-tuned and saved.")
    print("You can now run 'python test_search.py' to use the optimized model.")