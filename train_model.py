import torch
from transformers import LayoutLMTokenizer, LayoutLMForTokenClassification
from torch.optim.lr_scheduler import ReduceLROnPlateau  # Make sure this is imported
import pickle
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import random


class EnhancedHeaderDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=128):
        print("🔄 Loading expanded dataset...")
        
        # Try to load expanded data first, fallback to original
        expanded_path = str(data_path).replace('.pkl', '_expanded.pkl')
        if Path(expanded_path).exists():
            data_path = expanded_path
            print(f"📊 Loading expanded dataset: {expanded_path}")
        
        with open(data_path, 'rb') as f:
            raw_examples = pickle.load(f)
        
        print(f"📈 Total raw examples: {len(raw_examples)}")
        
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []
        
        # Process more examples now
        max_examples = min(len(raw_examples), 100)  # Use up to 100 examples
        
        for i, ex in enumerate(raw_examples[:max_examples]):
            try:
                processed = self.preprocess_example_enhanced(ex, i)
                if processed:
                    self.examples.append(processed)
                    
                if (i + 1) % 10 == 0:
                    print(f"  Processed {i + 1}/{max_examples} examples...")
                    
            except Exception as e:
                print(f"⚠️ Skipping example {i}: {e}")
                continue
        
        print(f"✅ Successfully processed {len(self.examples)} examples")
        
        # Print label distribution
        self.print_label_distribution()
    
    def print_label_distribution(self):
        """Print distribution of labels"""
        label_counts = {}
        label_names = ['O', 'B-H1', 'I-H1', 'B-H2', 'I-H2', 'B-H3', 'I-H3', 'B-H4', 'I-H4']
        
        for example in self.examples:
            for label in example['labels']:
                if label != -100:
                    label_name = label_names[label] if label < len(label_names) else f'UNK-{label}'
                    label_counts[label_name] = label_counts.get(label_name, 0) + 1
        
        print("📊 Label Distribution:")
        for label, count in label_counts.items():
            print(f"  {label}: {count}")
    
    def preprocess_example_enhanced(self, example, idx):
        """Enhanced preprocessing with better error handling"""
        
        # Get data with reasonable limits
        words = example['words'][:50]  # Increased from 15
        boxes = example['boxes'][:50]
        labels = example['labels'][:50]
        
        # Ensure data consistency
        min_len = min(len(words), len(boxes), len(labels))
        words = words[:min_len]
        boxes = boxes[:min_len]
        labels = labels[:min_len]
        
        # Validate and fix boxes
        safe_boxes = []
        for box in boxes:
            if len(box) == 4 and all(isinstance(x, (int, float)) for x in box):
                safe_box = [max(0, min(999, int(x))) for x in box]
                # Ensure box is valid (left < right, top < bottom)
                if safe_box[0] < safe_box[2] and safe_box[1] < safe_box[3]:
                    safe_boxes.append(safe_box)
                else:
                    safe_boxes.append([0, 0, 50, 20])
            else:
                safe_boxes.append([0, 0, 50, 20])
        
        try:
            # Tokenize
            encoding = self.tokenizer(
                words,
                truncation=True,
                padding='max_length',
                max_length=self.max_length,
                is_split_into_words=True,
                return_tensors=None
            )
            
            input_ids = encoding['input_ids']
            attention_mask = encoding['attention_mask']
            
            # Create aligned bbox and labels
            bbox_array = []
            label_array = []
            
            word_idx = 0
            for i, input_id in enumerate(input_ids):
                if i == 0:  # [CLS] token
                    bbox_array.append([0, 0, 0, 0])
                    label_array.append(-100)
                elif input_id == self.tokenizer.sep_token_id or input_id == self.tokenizer.pad_token_id:
                    bbox_array.append([0, 0, 0, 0])
                    label_array.append(-100)
                elif word_idx < len(safe_boxes):
                    bbox_array.append(safe_boxes[word_idx])
                    label_array.append(labels[word_idx])
                    word_idx += 1
                else:
                    bbox_array.append([0, 0, 0, 0])
                    label_array.append(-100)
            
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'bbox': bbox_array,
                'labels': label_array,
                'idx': idx
            }
            
        except Exception as e:
            print(f"⚠️ Enhanced tokenization failed for example {idx}: {e}")
            return None
    
    def __len__(self):
        return len(self.examples)
    
    def __getitem__(self, idx):
        example = self.examples[idx]
        return {
            'input_ids': torch.tensor(example['input_ids'], dtype=torch.long),
            'attention_mask': torch.tensor(example['attention_mask'], dtype=torch.long),
            'bbox': torch.tensor(example['bbox'], dtype=torch.long),
            'labels': torch.tensor(example['labels'], dtype=torch.long)
        }

def train_enhanced_model():
    """Enhanced training with more epochs and validation"""
    print("🚀 Starting enhanced training...")
    
    # Model setup
    model_name = "microsoft/layoutlm-base-uncased"
    tokenizer = LayoutLMTokenizer.from_pretrained(model_name)
    model = LayoutLMForTokenClassification.from_pretrained(model_name, num_labels=9)
    
    print(f"📝 Model info: {model_name} with 9 labels")
    
    # Create dataset
    data_path = "data/processed/layoutlm_training_data.pkl"
    full_dataset = EnhancedHeaderDataset(data_path, tokenizer, max_length=128)
    
    if len(full_dataset) < 10:
        print("❌ Insufficient training data! Need at least 10 examples.")
        print("   Run the data preparation script first to generate synthetic data.")
        return
    
    # Split into train/validation
    val_size = max(2, len(full_dataset) // 5)  # 20% for validation, minimum 2
    train_size = len(full_dataset) - val_size
    
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, len(full_dataset)))
    
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
    print(f"📊 Training samples: {len(train_dataset)}")
    print(f"📊 Validation samples: {len(val_dataset)}")
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)
    
    # Training setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training loop with validation
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 5
    num_epochs = 15  # Increased epochs
    
    print(f"\n🎯 Starting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_steps = 0
        
        for batch in train_loader:
            try:
                outputs = model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    bbox=batch['bbox'],
                    labels=batch['labels']
                )
                
                loss = outputs.loss
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                
                train_loss += loss.item()
                train_steps += 1
                
            except Exception as e:
                print(f"⚠️ Training step error: {e}")
                continue
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_steps = 0
        
        with torch.no_grad():
            for batch in val_loader:
                try:
                    outputs = model(
                        input_ids=batch['input_ids'],
                        attention_mask=batch['attention_mask'],
                        bbox=batch['bbox'],
                        labels=batch['labels']
                    )
                    
                    val_loss += outputs.loss.item()
                    val_steps += 1
                    
                except Exception as e:
                    print(f"⚠️ Validation step error: {e}")
                    continue
        
        # Calculate averages
        avg_train_loss = train_loss / train_steps if train_steps > 0 else float('inf')
        avg_val_loss = val_loss / val_steps if val_steps > 0 else float('inf')
        
        print(f"🔄 Epoch {epoch+1}/{num_epochs}:")
        print(f"   Train Loss: {avg_train_loss:.4f}")
        print(f"   Val Loss: {avg_val_loss:.4f}")
        
        # Learning rate scheduling
        scheduler.step(avg_val_loss)
        
        # Early stopping and save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            
            # Save best model
            model_dir = Path("./models/header-classifier-enhanced")
            model_dir.mkdir(parents=True, exist_ok=True)
            
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            
            print(f"   ✅ New best model saved! (Val Loss: {avg_val_loss:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"   ⏳ Patience: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print(f"   ⏹️ Early stopping triggered at epoch {epoch+1}")
                break
    
    print(f"\n🎉 Training complete!")
    print(f"💾 Best model saved to ./models/header-classifier-enhanced")
    print(f"🏆 Best validation loss: {best_val_loss:.4f}")

def save_model_properly():
    """Properly save both model and tokenizer with all required files"""
    import json
    import os
    
    print("💾 Ensuring model and tokenizer are saved properly...")
    
    model_dir = Path("./models/header-classifier-enhanced")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Check if the training was completed and model exists
    model_files_exist = (
        (model_dir / "pytorch_model.bin").exists() or 
        (model_dir / "config.json").exists()
    )
    
    if not model_files_exist:
        print("⚠️ No trained model found. Please run training first!")
        return False
    
    try:
        # Load the base tokenizer and save it to the model directory
        print("🔄 Saving tokenizer...")
        tokenizer = LayoutLMTokenizer.from_pretrained("microsoft/layoutlm-base-uncased")
        tokenizer.save_pretrained(model_dir)
        
        # Verify model config exists
        if not (model_dir / "config.json").exists():
            print("🔄 Creating model config...")
            model = LayoutLMForTokenClassification.from_pretrained(
                "microsoft/layoutlm-base-uncased", 
                num_labels=9
            )
            model.save_pretrained(model_dir)
            print("✅ Model config created")
        
        # Create additional training config
        training_config = {
            "model_type": "layoutlm",
            "num_labels": 9,
            "label_names": ['O', 'B-H1', 'I-H1', 'B-H2', 'I-H2', 'B-H3', 'I-H3', 'B-H4', 'I-H4'],
            "base_model": "microsoft/layoutlm-base-uncased",
            "task": "header_classification",
            "training_completed": True
        }
        
        with open(model_dir / "training_config.json", 'w') as f:
            json.dump(training_config, f, indent=2)
        
        # Verify all required files exist
        required_files = [
            "config.json",
            "pytorch_model.bin", 
            "tokenizer_config.json",
            "vocab.txt",
            "training_config.json"
        ]
        
        missing_files = []
        for file in required_files:
            if not (model_dir / file).exists():
                missing_files.append(file)
        
        if missing_files:
            print(f"⚠️ Missing files: {missing_files}")
        else:
            print("✅ All required model files are present!")
        
        print(f"✅ Model properly saved to {model_dir}")
        print("📁 Model directory contents:")
        for file in sorted(model_dir.iterdir()):
            print(f"  📄 {file.name}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error saving model properly: {e}")
        return False

def verify_model_loading():
    """Test if the model can be loaded properly"""
    print("\n🧪 Testing model loading...")
    
    try:
        model_path = "./models/header-classifier-enhanced"
        tokenizer = LayoutLMTokenizer.from_pretrained(model_path)
        model = LayoutLMForTokenClassification.from_pretrained(model_path)
        
        print("✅ Model loads successfully!")
        print(f"📊 Model has {model.config.num_labels} labels")
        print(f"🔤 Tokenizer vocab size: {tokenizer.vocab_size}")
        return True
        
    except Exception as e:
        print(f"❌ Model loading test failed: {e}")
        return False

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "fix-model":
        # Just fix the model saving without retraining
        print("🔧 Fixing model saving...")
        success = save_model_properly()
        if success:
            verify_model_loading()
    elif len(sys.argv) > 1 and sys.argv[1] == "test-loading":
        # Just test model loading
        verify_model_loading()
    else:
        # Normal training
        train_enhanced_model()
        
        # After training, ensure model is saved properly
        print("\n🔧 Post-training: Ensuring proper model saving...")
        save_model_properly()
        verify_model_loading()

