import sys
import os
import torch
# Need to install huggingface_hub: pip install huggingface_hub
from huggingface_hub import HfApi 
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader


try:
    from fpml_semantic_model import FpMLBaseModel as StructuralModel
    from fpml_semantic_search import  GenerateAndSearchSemanticSearchModel as SemanticSearchModel
    print("✅ Successfully imported FpML models.")
except ImportError as e:
    print(f"❌ Critical Import Error: {e}")
    sys.exit(1)

# --- Configuration ---
FPML_FILE_PATH = "all_xsd_data.json"
MODEL_NAME = SemanticSearchModel.MODEL_NAME
OUTPUT_PATH = SemanticSearchModel.MODEL_PATH
NUM_EPOCHS = 3         
TRAIN_BATCH_SIZE = 16
TRAINING_SAMPLES = 500  # Number of data points to generate for training

# --- Hugging Face Configuration ---
# Set this to the repository ID you created on the Hugging Face Hub
REPO_ID = 'thelocalhost/fpml-semantic-model' 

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

    model = SentenceTransformer(MODEL_NAME)
    train_loss = losses.MultipleNegativesRankingLoss(model=model)
    
    # 6. Train the Model (Unchanged)
    print("\n" + "="*80)
    print(f"STEP 3: Starting Fine-Tuning for {NUM_EPOCHS} Epochs")
    print("="*80)

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=NUM_EPOCHS,
        warmup_steps=int(len(train_dataloader) * NUM_EPOCHS * 0.1),
        output_path=OUTPUT_PATH,
        show_progress_bar=True,
        use_amp=True,
        checkpoint_save_steps=len(train_dataloader),
        optimizer_params={'lr': 2e-5}
    )

    # 7. Final Save AND PUBLISH TO HUGGING FACE
    print("\n" + "="*80)
    print(f"STEP 4: Fine-Tuning Complete. Publishing to Hugging Face Hub: {REPO_ID}")
    print("="*80)
    
    # 7a. Save locally (optional, but good practice)
    model.save(OUTPUT_PATH)
    
    # 7b. Push the model to the Hugging Face Hub
    # This requires you to be logged in via 'huggingface-cli login'
    try:
        model.push_to_hub(REPO_ID)
        print(f"\n✅ FpML Semantic Model successfully published to {REPO_ID}.")
    except Exception as e:
        print(f"\n❌ Error during push_to_hub. Did you run 'huggingface-cli login'? Error: {e}")