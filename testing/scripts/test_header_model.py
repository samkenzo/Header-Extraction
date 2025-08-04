import torch
from transformers import LayoutLMTokenizer, LayoutLMForTokenClassification
from PIL import Image
import pytesseract
import json
import os
from pathlib import Path
import time

class AdvancedHeaderExtractor:
    def __init__(self, model_path="./models/header-classifier-enhanced"):
        print("🚀 Loading trained header classification model...")
        
        self.model_path = model_path
        self.tokenizer = LayoutLMTokenizer.from_pretrained(model_path)
        self.model = LayoutLMForTokenClassification.from_pretrained(model_path)
        self.model.eval()
        
        self.label_names = ['O', 'B-H1', 'I-H1', 'B-H2', 'I-H2', 'B-H3', 'I-H3', 'B-H4', 'I-H4']
        
        print("✅ Model loaded successfully!")
        print(f"📊 Model path: {model_path}")
        print(f"🏷️ Labels: {self.label_names}")
        
        # Add model verification
        self._verify_model_weights()
        
    def _verify_model_weights(self):
        """Verify if model has trained weights"""
        try:
            classifier_weights = self.model.classifier.weight.data
            weight_std = classifier_weights.std().item()
            
            if weight_std < 0.01:
                print("⚠️ WARNING: Model weights appear uninitialized - may not detect headers!")
            else:
                print(f"✅ Model weights verified (std: {weight_std:.4f})")
                
        except Exception as e:
            print(f"⚠️ Could not verify model weights: {e}")
    
    def debug_model_predictions(self, image_path):
        """FIXED: Debug what the model is actually predicting"""
        print(f"\n🔍 DEBUG MODE: Analyzing {os.path.basename(image_path)}")
        
        # Load image and run OCR
        image = Image.open(image_path)
        width, height = image.size
        
        ocr_data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        words, boxes = [], []
        
        for i in range(len(ocr_data['text'])):
            if int(ocr_data['conf'][i]) > 30:
                word = ocr_data['text'][i].strip()
                if word:
                    words.append(word)
                    left = int(1000 * ocr_data['left'][i] / width)
                    top = int(1000 * ocr_data['top'][i] / height)
                    right = int(1000 * (ocr_data['left'][i] + ocr_data['width'][i]) / width)
                    bottom = int(1000 * (ocr_data['top'][i] + ocr_data['height'][i]) / height)
                    boxes.append([left, top, right, bottom])
        
        print(f"📝 OCR found {len(words)} words: {words[:10]}...")
        
        if not words:
            print("❌ No words found by OCR!")
            return
        
        # FIXED: Model prediction without boxes parameter
        print("🧠 Running FIXED model inference...")
        try:
            # Create input text
            input_text = ' '.join(words)
            
            # Tokenize WITHOUT boxes parameter
            tokenized = self.tokenizer(
                input_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            )
            
            # Create bbox tensor manually
            seq_len = tokenized['input_ids'].shape[1]
            bbox_tensor = torch.zeros((1, seq_len, 4), dtype=torch.long)
            
            # Fill bbox tensor with word positions
            word_idx = 0
            for token_idx in range(1, seq_len - 1):  # Skip CLS and SEP tokens
                if word_idx < len(boxes):
                    bbox_tensor[0, token_idx] = torch.tensor(boxes[word_idx], dtype=torch.long)
                    word_idx += 1
            
            # Model inference
            inputs = {
                'input_ids': tokenized['input_ids'],
                'attention_mask': tokenized['attention_mask'],
                'bbox': bbox_tensor
            }
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.argmax(outputs.logits, dim=2)
                probabilities = torch.softmax(outputs.logits, dim=2)
            
            print("✅ Model inference successful!")
            
        except Exception as e:
            print(f"❌ Model inference failed: {e}")
            return
        
        # Analyze raw predictions
        print(f"\n📊 RAW PREDICTION ANALYSIS:")
        pred_labels = []
        
        # Skip [CLS] token, match with words
        for i in range(1, min(len(predictions[0]), len(words) + 1)):
            word_idx = i - 1
            if word_idx < len(words):
                pred_id = predictions[0][i].item()
                confidence = probabilities[0][i][pred_id].item()
                
                label = self.label_names[pred_id] if pred_id < len(self.label_names) else f'UNK-{pred_id}'
                pred_labels.append(label)
                
                # Print first 10 predictions
                if word_idx < 10:
                    print(f"  '{words[word_idx]}' → {label} (conf: {confidence:.3f})")
        
        # Count label distribution
        label_counts = {}
        for label in pred_labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        
        print(f"\n📈 LABEL DISTRIBUTION:")
        for label, count in label_counts.items():
            print(f"  {label}: {count} predictions")
        
        # Check for header predictions
        header_predictions = [l for l in pred_labels if l.startswith(('B-H', 'I-H'))]
        print(f"\n🎯 HEADER PREDICTIONS: {len(header_predictions)}")
        
        if header_predictions:
            for hp in set(header_predictions):
                print(f"  ✅ Found: {hp}")
        else:
            print("  ❌ NO HEADER PREDICTIONS FOUND!")
            print("  💡 Possible issues:")
            print("     - Model using untrained weights")
            print("     - Training data quality issues")  
            print("     - Model not learning header patterns")
            
            # Show highest confidence non-O predictions
            print(f"\n🔍 TOP NON-'O' PREDICTIONS:")
            non_o_preds = []
            for i in range(1, min(len(predictions[0]), len(words) + 1)):
                word_idx = i - 1
                if word_idx < len(words):
                    for label_idx in range(1, len(self.label_names)):  # Skip 'O' at index 0
                        conf = probabilities[0][i][label_idx].item()
                        if conf > 0.01:  # Show any non-trivial confidence
                            non_o_preds.append((words[word_idx], self.label_names[label_idx], conf))
            
            non_o_preds.sort(key=lambda x: x[2], reverse=True)
            for word, label, conf in non_o_preds[:5]:
                print(f"    '{word}' → {label} (conf: {conf:.3f})")

    def extract_headers_with_confidence(self, image_path):
        """FIXED: Extract headers with confidence scores"""
        start_time = time.time()
        
        print(f"\n🔍 Processing: {os.path.basename(image_path)}")
        
        # Load and validate image
        try:
            image = Image.open(image_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            width, height = image.size
            print(f"📐 Image size: {width}x{height}")
        except Exception as e:
            return {'error': f'Image loading failed: {str(e)}'}
        
        # OCR extraction
        print("🔤 Running OCR...")
        ocr_data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        
        words, boxes, confidences = [], [], []
        for i in range(len(ocr_data['text'])):
            conf = int(ocr_data['conf'][i])
            if conf > 30:
                word = ocr_data['text'][i].strip()
                if word:
                    words.append(word)
                    confidences.append(conf)
                    
                    # Normalize coordinates to 0-1000 scale
                    left = int(1000 * ocr_data['left'][i] / width)
                    top = int(1000 * ocr_data['top'][i] / height)
                    right = int(1000 * (ocr_data['left'][i] + ocr_data['width'][i]) / width)
                    bottom = int(1000 * (ocr_data['top'][i] + ocr_data['height'][i]) / height)
                    boxes.append([left, top, right, bottom])
        
        print(f"📝 OCR extracted {len(words)} words (avg confidence: {sum(confidences)/len(confidences):.1f})")
        
        if not words:
            return {
                'headers': {'H1': [], 'H2': [], 'H3': [], 'H4': []},
                'processing_time': time.time() - start_time,
                'word_count': 0,
                'error': 'No text detected by OCR'
            }
        
        # FIXED: Model prediction with confidence
        print("🧠 Running FIXED model inference...")
        try:
            # Create input text
            input_text = ' '.join(words)
            
            # Tokenize WITHOUT boxes parameter
            tokenized = self.tokenizer(
                input_text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            )
            
            # Create bbox tensor manually
            seq_len = tokenized['input_ids'].shape[1]
            bbox_tensor = torch.zeros((1, seq_len, 4), dtype=torch.long)
            
            # Fill bbox tensor with word positions
            word_idx = 0
            for token_idx in range(1, seq_len - 1):  # Skip CLS and SEP tokens
                if word_idx < len(boxes):
                    bbox_tensor[0, token_idx] = torch.tensor(boxes[word_idx], dtype=torch.long)
                    word_idx += 1
            
            # Model inference
            inputs = {
                'input_ids': tokenized['input_ids'],
                'attention_mask': tokenized['attention_mask'],
                'bbox': bbox_tensor
            }
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                predictions = torch.argmax(outputs.logits, dim=2)
                prediction_scores = torch.softmax(outputs.logits, dim=2)
                
            print("✅ Model inference successful!")
        
        except Exception as e:
            print(f"❌ Model inference failed: {e}")
            return {'error': f'Model inference failed: {str(e)}'}
        
        # Parse predictions with confidence scores
        headers, word_predictions = self.parse_predictions_with_confidence(
            words, predictions[0], prediction_scores[0]
        )
        
        processing_time = time.time() - start_time
        
        # Detailed results
        result = {
            'headers': headers,
            'processing_info': {
                'processing_time': round(processing_time, 2),
                'word_count': len(words),
                'avg_ocr_confidence': round(sum(confidences)/len(confidences), 1),
                'image_dimensions': f"{width}x{height}",
                'model_path': self.model_path
            },
            'word_level_predictions': word_predictions[:20],  # First 20 for debugging
            'header_counts': {level: len(headers[level]) for level in headers},
            'success': True
        }
        
        print(f"✅ Processing complete in {processing_time:.2f}s")
        print(f"🎯 Found headers: {result['header_counts']}")
        
        return result
    
    def parse_predictions_with_confidence(self, words, predictions, scores):
        """Enhanced prediction parsing with debug output"""
        headers = {'H1': [], 'H2': [], 'H3': [], 'H4': []}
        word_predictions = []
        
        # Debug: Show prediction details
        print(f"🔍 Parsing {len(words)} words with {len(predictions)} predictions")
        
        current_header = ""
        current_type = None
        header_confidence = []
        
        # Skip [CLS] token at index 0, process up to number of words
        for i in range(1, min(len(predictions), len(words) + 1)):
            word_idx = i - 1
            
            if word_idx >= len(words):
                break
                
            word = words[word_idx]
            pred_id = predictions[i].item()
            confidence = scores[i][pred_id].item()
            
            label = self.label_names[pred_id] if pred_id < len(self.label_names) else 'O'
            
            # Store word-level predictions for debugging
            word_predictions.append({
                'word': word,
                'predicted_label': label,
                'confidence': round(confidence, 3)
            })
            
            # Debug: Print any header predictions found
            if label.startswith(('B-H', 'I-H')):
                print(f"🎯 HEADER DETECTED: '{word}' → {label} (conf: {confidence:.3f})")
            
            if label.startswith('B-'):  # Beginning of header
                # Save previous header
                if current_header and current_type:
                    avg_conf = sum(header_confidence) / len(header_confidence)
                    headers[current_type].append({
                        'text': current_header.strip(),
                        'confidence': round(avg_conf, 3)
                    })
                    print(f"✅ Header saved: {current_type} = '{current_header.strip()}'")
                
                current_header = word
                current_type = label[2:]  # Extract H1, H2, etc.
                header_confidence = [confidence]
                
            elif label.startswith('I-') and current_type:  # Inside header
                current_header += " " + word
                header_confidence.append(confidence)
                
            else:  # End of header or other text
                if current_header and current_type:
                    avg_conf = sum(header_confidence) / len(header_confidence)
                    headers[current_type].append({
                        'text': current_header.strip(),
                        'confidence': round(avg_conf, 3)
                    })
                    print(f"✅ Header completed: {current_type} = '{current_header.strip()}'")
                current_header = ""
                current_type = None
                header_confidence = []
        
        # Don't forget the last header
        if current_header and current_type:
            avg_conf = sum(header_confidence) / len(header_confidence)
            headers[current_type].append({
                'text': current_header.strip(),
                'confidence': round(avg_conf, 3)
            })
            print(f"✅ Final header saved: {current_type} = '{current_header.strip()}'")
        
        return headers, word_predictions

# Keep your existing functions unchanged
def run_comprehensive_testing():
    """Run comprehensive testing with debug mode"""
    print("🧪 Starting comprehensive model testing...\n")
    
    extractor = AdvancedHeaderExtractor()
    
    # Test directories
    test_dirs = [
        'data/raw_documents/synthetic_docs',
        'testing/sample_docs'
    ]
    
    # FIRST: Run debug on one document to see what's happening
    debug_doc = None
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            for filename in sorted(os.listdir(test_dir)):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    debug_doc = os.path.join(test_dir, filename)
                    break
            if debug_doc:
                break
    
    if debug_doc:
        print("🔍 RUNNING DEBUG MODE ON FIRST DOCUMENT:")
        extractor.debug_model_predictions(debug_doc)
        print("\n" + "="*60 + "\n")
    
    # Now run normal testing (rest of function unchanged)
    all_results = []
    
    for test_dir in test_dirs:
        if not os.path.exists(test_dir):
            print(f"⚠️ Test directory not found: {test_dir}")
            continue
            
        print(f"📁 Testing documents in: {test_dir}")
        
        processed_count = 0
        for filename in sorted(os.listdir(test_dir)):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                if processed_count >= 5:
                    print(f"⏸️ Limited to 5 documents for debugging")
                    break
                    
                image_path = os.path.join(test_dir, filename)
                
                try:
                    result = extractor.extract_headers_with_confidence(image_path)
                    result['source_file'] = filename
                    result['source_dir'] = test_dir
                    all_results.append(result)
                    processed_count += 1
                    
                    if result.get('success'):
                        print(f"\n📄 {filename}:")
                        total_headers = sum(len(result['headers'][level]) for level in result['headers'])
                        if total_headers > 0:
                            for level in ['H1', 'H2', 'H3', 'H4']:
                                if result['headers'][level]:
                                    print(f"  {level}:")
                                    for header in result['headers'][level]:
                                        if isinstance(header, dict):
                                            print(f"    • \"{header['text']}\" (conf: {header['confidence']})")
                                        else:
                                            print(f"    • \"{header}\"")
                        else:
                            print("  ❌ No headers detected")
                    else:
                        print(f"❌ {filename}: {result.get('error', 'Unknown error')}")
                        
                except Exception as e:
                    print(f"❌ Error processing {filename}: {str(e)}")
                    all_results.append({
                        'source_file': filename,
                        'source_dir': test_dir,
                        'error': str(e),
                        'success': False
                    })
    
    # Save detailed results
    results_file = 'testing/results/comprehensive_test_results.json'
    os.makedirs(os.path.dirname(results_file), exist_ok=True)
    
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"\n💾 Detailed results saved to: {results_file}")
    
    # Generate summary statistics
    generate_test_summary(all_results)
    
    return all_results

def generate_test_summary(results):
    """Generate comprehensive test summary with safe division"""
    print("\n" + "="*60)
    print("📊 COMPREHENSIVE TEST SUMMARY")
    print("="*60)
    
    total_docs = len(results)
    successful_docs = len([r for r in results if r.get('success')])
    failed_docs = total_docs - successful_docs
    
    success_percent = (successful_docs/total_docs*100) if total_docs > 0 else 0
    
    print(f"📈 Documents processed: {total_docs}")
    print(f"✅ Successful: {successful_docs} ({success_percent:.1f}%)")
    print(f"❌ Failed: {failed_docs} ({(failed_docs/total_docs*100) if total_docs > 0 else 0:.1f}%)")
    
    # Header detection statistics
    header_stats = {'H1': 0, 'H2': 0, 'H3': 0, 'H4': 0}
    total_processing_time = 0
    confidence_scores = []
    
    for result in results:
        if result.get('success'):
            for level in header_stats:
                header_stats[level] += len(result['headers'][level])
            
            if 'processing_info' in result:
                total_processing_time += result['processing_info']['processing_time']
            
            for level in result['headers']:
                for header in result['headers'][level]:
                    if isinstance(header, dict) and 'confidence' in header:
                        confidence_scores.append(header['confidence'])
    
    print(f"\n🎯 Header Detection Results:")
    total_headers_found = sum(header_stats.values())
    for level, count in header_stats.items():
        print(f"  {level}: {count} headers detected")
    
    if total_headers_found == 0:
        print("\n❌ CRITICAL: NO HEADERS DETECTED AT ALL!")
        print("💡 Next steps:")
        print("   1. Check if model has trained weights (see debug output above)")
        print("   2. Verify training data was processed correctly")
        print("   3. Consider retraining the model")
        print("   4. Check synthetic document quality")
    else:
        print(f"\n🎉 SUCCESS: {total_headers_found} total headers detected!")
    
    print(f"\n⏱️ Performance:")
    if successful_docs > 0:
        avg_time = total_processing_time / successful_docs
        print(f"  Average processing time: {avg_time:.2f}s per document")
    
    if confidence_scores:
        avg_confidence = sum(confidence_scores) / len(confidence_scores)
        print(f"  Average header confidence: {avg_confidence:.3f}")
        print(f"  Confidence range: {min(confidence_scores):.3f} - {max(confidence_scores):.3f}")

if __name__ == "__main__":
    run_comprehensive_testing()
