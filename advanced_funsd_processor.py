import json
import os
from pathlib import Path
import pandas as pd
from collections import defaultdict
import re
from PIL import Image

class AdvancedFUNSDProcessor:
    def __init__(self, funsd_path, output_path):
        self.funsd_path = Path(funsd_path)
        self.output_path = Path(output_path)
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Enhanced header classification rules
        self.header_rules = {
            'main_title_patterns': [
                r'^[A-Z\s]{5,}$',  # All caps text
                r'^FORM\s+\d+',     # Form titles
                r'^APPLICATION',    # Application titles
                r'^REPORT',         # Report titles
            ],
            'section_patterns': [
                r'SECTION\s+[A-Z0-9]',
                r'PART\s+[A-Z0-9]',
                r'GENERAL\s+INFORMATION',
                r'PERSONAL\s+DATA',
                r'EMPLOYMENT',
                r'EDUCATION',
                r'BACKGROUND'
            ],
            'subsection_patterns': [
                r'^\d+\.\s',        # 1. 2. 3.
                r'^[A-Z]\.\s',      # A. B. C.
                r'^\([a-z]\)',      # (a) (b) (c)
                r'NAME:',
                r'ADDRESS:',
                r'DATE:',
                r'SIGNATURE:'
            ]
        }
    
    def process_all_documents(self):
        """Process all FUNSD documents with enhanced header classification"""
        print("🚀 Processing FUNSD with enhanced header classification...")
        
        # Process training data
        train_headers = self.process_split('training_data')
        test_headers = self.process_split('testing_data')
        
        # Save processed data
        self.save_training_data(train_headers, test_headers)
        
        # Create analysis
        self.analyze_results(train_headers, test_headers)
        
        return train_headers, test_headers
    
    def process_split(self, split_name):
        """Process documents from training or testing split"""
        split_path = self.funsd_path / "dataset" / split_name
        annotations_path = split_path / "annotations"
        images_path = split_path / "images"
        
        all_headers = []
        processed_docs = []
        
        json_files = list(annotations_path.glob("*.json"))
        print(f"Processing {len(json_files)} files from {split_name}...")
        
        for json_file in json_files:
            image_file = images_path / f"{json_file.stem}.png"
            
            if not image_file.exists():
                continue
                
            doc_headers = self.process_single_document(json_file, image_file)
            if doc_headers:
                all_headers.extend(doc_headers)
                processed_docs.append({
                    'document_id': json_file.stem,
                    'headers': doc_headers,
                    'image_path': str(image_file)
                })
        
        print(f"✅ Processed {len(processed_docs)} documents, found {len(all_headers)} headers")
        return processed_docs
    
    def process_single_document(self, json_file, image_file):
        """Process a single document and classify headers"""
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Get image dimensions for position-based classification
            image = Image.open(image_file)
            img_width, img_height = image.size
            
            headers = []
            
            for item in data.get('form', []):
                # Only process items labeled as headers, questions, or other potential headers
                if item.get('label') in ['header', 'question', 'other']:
                    text = item['text'].strip()
                    bbox = item['box']  # [x1, y1, x2, y2]
                    
                    # Classify header level
                    header_level = self.classify_header_level(
                        text, bbox, img_width, img_height, item.get('label')
                    )
                    
                    if header_level != 'O':  # Only keep actual headers
                        headers.append({
                            'text': text,
                            'level': header_level,
                            'bbox': bbox,
                            'bbox_normalized': self.normalize_bbox(bbox, img_width, img_height),
                            'original_label': item.get('label'),
                            'confidence': self.calculate_confidence(text, header_level),
                            'words': self.extract_word_level_data(item.get('words', []))
                        })
            
            return headers
            
        except Exception as e:
            print(f"❌ Error processing {json_file}: {e}")
            return []
    
    def classify_header_level(self, text, bbox, img_width, img_height, original_label):
        """Advanced header level classification"""
        
        # Calculate relative position
        y_center = (bbox[1] + bbox[3]) / 2
        relative_y = y_center / img_height
        text_height = bbox[3] - bbox[1]
        
        # H1: Main titles (top of document, all caps, large)
        if self.is_main_title(text, relative_y, text_height):
            return 'H1'
        
        # H2: Section headers (clear section indicators)
        elif self.is_section_header(text):
            return 'H2'
        
        # H3: Subsection headers (numbered, lettered, or field labels)
        elif self.is_subsection_header(text):
            return 'H3'
        
        # H4: Minor headers (questions, small field labels)
        elif original_label == 'question' and len(text.split()) <= 5:
            return 'H4'
        
        # Not a header
        else:
            return 'O'
    
    def is_main_title(self, text, relative_y, text_height):
        """Check if text is a main title (H1)"""
        # Must be in top 30% of document
        if relative_y > 0.3:
            return False
        
        # Check against main title patterns
        for pattern in self.header_rules['main_title_patterns']:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        # All caps and short
        if text.isupper() and len(text.split()) <= 6:
            return True
            
        return False
    
    def is_section_header(self, text):
        """Check if text is a section header (H2)"""
        for pattern in self.header_rules['section_patterns']:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def is_subsection_header(self, text):
        """Check if text is a subsection header (H3)"""
        for pattern in self.header_rules['subsection_patterns']:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        return False
    
    def normalize_bbox(self, bbox, img_width, img_height):
        """Normalize bounding box to 0-1000 scale for LayoutLM"""
        return [
            int(1000 * bbox[0] / img_width),
            int(1000 * bbox[1] / img_height),
            int(1000 * bbox[2] / img_width),
            int(1000 * bbox[3] / img_height)
        ]
    
    def extract_word_level_data(self, words):
        """Extract word-level information for LayoutLM training"""
        word_data = []
        for word in words:
            word_data.append({
                'text': word['text'],
                'bbox': word['box']
            })
        return word_data
    
    def calculate_confidence(self, text, header_level):
        """Calculate confidence score for header classification"""
        confidence = 0.6  # Base confidence
        
        # Boost confidence for clear indicators
        if header_level == 'H1' and text.isupper():
            confidence += 0.3
        elif header_level == 'H2' and any(word in text.lower() for word in ['section', 'part', 'information']):
            confidence += 0.2
        elif header_level == 'H3' and re.match(r'^\d+\.', text):
            confidence += 0.2
        
        return min(confidence, 1.0)
    
    def save_training_data(self, train_headers, test_headers):
        """Save data in LayoutLM training format"""
        
        # Combine all documents
        all_docs = train_headers + test_headers
        
        # Create LayoutLM training format
        training_data = []
        for doc in all_docs:
            if doc['headers']:  # Only include documents with headers
                training_data.append({
                    'document_id': doc['document_id'],
                    'image_path': doc['image_path'],
                    'headers': doc['headers']
                })
        
        # Save training data
        output_file = self.output_path / "funsd_headers_processed.json"
        with open(output_file, 'w') as f:
            json.dump(training_data, f, indent=2)
        
        # Create CSV for analysis
        self.create_analysis_csv(all_docs)
        
        print(f"✅ Saved {len(training_data)} documents to {output_file}")
    
    def create_analysis_csv(self, all_docs):
        csv_data = []
        
        for doc in all_docs:
            for header in doc['headers']:
                csv_data.append({
                    'document_id': doc['document_id'],
                    'header_text': header['text'],
                    'header_level': header['level'],
                    'confidence': header['confidence'],
                    'original_label': header['original_label'],
                    'bbox': str(header['bbox']),
                    'y_position': header['bbox'][1]  # For position analysis
                })
        
        if csv_data:
            df = pd.DataFrame(csv_data)
            csv_file = self.output_path / "header_analysis.csv"
            df.to_csv(csv_file, index=False)
            print(f"✅ Saved header analysis to {csv_file}")
        else:
            print("⚠️ No CSV data to save")
    
    def analyze_results(self, train_headers, test_headers):
        """Analyze header classification results"""
        all_docs = train_headers + test_headers
        
        # Count headers by level
        level_counts = defaultdict(int)
        total_headers = 0
        
        for doc in all_docs:
            for header in doc['headers']:
                level_counts[header['level']] += 1
                total_headers += 1
        
        print("\n📊 Header Classification Results:")
        print(f"Total documents processed: {len(all_docs)}")
        print(f"Total headers found: {total_headers}")
        print(f"Average headers per document: {total_headers/len(all_docs):.1f}")
        
        print("\nHeader level distribution:")
        for level in ['H1', 'H2', 'H3', 'H4']:
            count = level_counts[level]
            percentage = (count / total_headers * 100) if total_headers > 0 else 0
            print(f"  {level}: {count} ({percentage:.1f}%)")
        
        # Show some examples
        print("\n📝 Sample headers by level:")
        for doc in all_docs[:3]:  # First 3 documents
            for header in doc['headers'][:2]:  # First 2 headers per doc
                print(f"  {header['level']}: '{header['text'][:50]}...' (conf: {header['confidence']:.2f})")

if __name__ == "__main__":
    processor = AdvancedFUNSDProcessor("data/funsd_original", "data/processed")
    train_data, test_data = processor.process_all_documents()
