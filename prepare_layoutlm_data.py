import json
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import pickle
import random
import os

class LayoutLMDataPreparator:
    def __init__(self, processed_data_path):
        self.data_path = Path(processed_data_path)
        self.label_map = {
            'O': 0,
            'B-H1': 1, 'I-H1': 2,
            'B-H2': 3, 'I-H2': 4,
            'B-H3': 5, 'I-H3': 6,
            'B-H4': 7, 'I-H4': 8
        }
        
    def prepare_training_data(self):
        """Prepare expanded data including synthetic documents"""
        print("🔄 Preparing expanded data for LayoutLM training...")
        
        training_examples = []
        
        # 1. Process existing FUNSD data
        funsd_examples = self.process_funsd_data()
        training_examples.extend(funsd_examples)
        print(f"📊 FUNSD examples: {len(funsd_examples)}")
        
        # 2. Generate synthetic data
        synthetic_examples = self.generate_synthetic_data(num_docs=50)
        training_examples.extend(synthetic_examples)
        print(f"🤖 Synthetic examples: {len(synthetic_examples)}")
        
        # 3. Create augmented versions
        augmented_examples = self.create_augmented_data(training_examples[:10])
        training_examples.extend(augmented_examples)
        print(f"🔄 Augmented examples: {len(augmented_examples)}")
        
        # Save training data
        output_file = self.data_path / "layoutlm_training_data_expanded.pkl"
        with open(output_file, 'wb') as f:
            pickle.dump(training_examples, f)
        
        print(f"✅ Total prepared examples: {len(training_examples)}")
        print(f"💾 Saved to {output_file}")
        
        return training_examples
    
    def process_funsd_data(self):
        """Process existing FUNSD data"""
        try:
            processed_file = self.data_path / "funsd_headers_processed.json"
            with open(processed_file, 'r') as f:
                documents = json.load(f)
            
            examples = []
            for doc in documents:
                example = self.create_training_example(doc)
                if example:
                    examples.append(example)
            return examples
        except:
            print("⚠️ No FUNSD data found, continuing with synthetic data only")
            return []
    
    def generate_synthetic_data(self, num_docs=50):
        """Generate synthetic documents with headers"""
        print(f"🤖 Generating {num_docs} synthetic documents...")
        synthetic_examples = []
        
        # Header content templates
        header_templates = {
            'H1': ['Introduction', 'Methodology', 'Results', 'Discussion', 'Conclusion', 
                   'Background', 'Literature Review', 'Analysis', 'Overview', 'Summary'],
            'H2': ['Data Collection', 'Statistical Analysis', 'Key Findings', 'Implementation',
                   'Related Work', 'Experimental Setup', 'Evaluation', 'Design', 'Framework'],
            'H3': ['Sample Selection', 'Performance Metrics', 'Error Analysis', 'Validation',
                   'Technical Details', 'Limitations', 'Future Work', 'Comparison'],
            'H4': ['Implementation Notes', 'Configuration', 'Parameters', 'Specifications',
                   'Error Handling', 'Optimization', 'Testing', 'Documentation']
        }
        
        for doc_id in range(num_docs):
            # Generate document image and annotations
            img, annotations = self.create_synthetic_document(doc_id, header_templates)
            
            # Convert to training example format
            synthetic_doc = {
                'document_id': f'synthetic_{doc_id:03d}',
                'image': img,
                'headers': annotations
            }
            
            example = self.create_synthetic_training_example(synthetic_doc)
            if example:
                synthetic_examples.append(example)
        
        return synthetic_examples
    
    def create_synthetic_document(self, doc_id, header_templates):
        """Create a synthetic document image with headers"""
        width, height = 800, 1000
        img = Image.new('RGB', (width, height), 'white')
        draw = ImageDraw.Draw(img)
        
        # Font sizes and positions
        font_sizes = {'H1': 24, 'H2': 20, 'H3': 16, 'H4': 14}
        indents = {'H1': 20, 'H2': 40, 'H3': 60, 'H4': 80}
        
        annotations = []
        y_pos = 50
        
        # Generate realistic document structure
        num_headers = random.randint(8, 15)
        
        for i in range(num_headers):
            # Choose header level based on realistic distribution
            if i == 0:
                level = 'H1'  # Start with H1
            elif i % 5 == 0:
                level = 'H1'
            elif i % 3 == 0:
                level = 'H2'
            elif random.random() > 0.6:
                level = 'H3'
            else:
                level = 'H4'
            
            # Select header text
            text = random.choice(header_templates[level])
            if random.random() > 0.7:
                text = f"{i+1}. {text}"  # Add numbering sometimes
            
            font_size = font_sizes[level]
            x_pos = indents[level]
            
            try:
                font = ImageFont.truetype("arial.ttf", font_size)
            except:
                font = ImageFont.load_default()
            
            # Draw header text
            draw.text((x_pos, y_pos), text, fill='black', font=font)
            
            # Calculate bounding box
            bbox = draw.textbbox((x_pos, y_pos), text, font=font)
            
            annotations.append({
                'text': text,
                'bbox': [bbox[0], bbox[1], bbox[2], bbox[3]],
                'level': level,
                'words': text.split()
            })
            
            y_pos += font_size + 20
            
            # Add some body text occasionally
            if random.random() > 0.6 and y_pos < height - 100:
                body_text = "This is body text that follows the header section."
                draw.text((x_pos + 20, y_pos), body_text, fill='gray', font=font)
                y_pos += 15
        
        return img, annotations
    
    def create_synthetic_training_example(self, doc):
        """Create training example from synthetic document"""
        try:
            image = doc['image']
            width, height = image.size
            
            # Simulate OCR by using the known text positions
            words = []
            word_boxes = []
            header_info = []
            
            for header in doc['headers']:
                for i, word in enumerate(header['words']):
                    words.append(word)
                    
                    # Approximate word-level bounding boxes
                    word_width = (header['bbox'][2] - header['bbox'][0]) / len(header['words'])
                    word_x = header['bbox'][0] + (i * word_width)
                    
                    word_box = [
                        int(word_x),
                        header['bbox'][1],
                        int(word_x + word_width),
                        header['bbox'][3]
                    ]
                    word_boxes.append(word_box)
                    header_info.append(header['level'])
            
            # Create BIO labels
            word_labels = self.create_bio_labels(header_info)
            
            return {
                'document_id': doc['document_id'],
                'words': words,
                'boxes': [self.normalize_box(box, width, height) for box in word_boxes],
                'labels': word_labels,
                'image': image
            }
            
        except Exception as e:
            print(f"❌ Error creating synthetic example: {e}")
            return None
    
    def create_bio_labels(self, header_levels):
        """Convert header levels to BIO format"""
        bio_labels = []
        prev_level = None
        
        for level in header_levels:
            if level != prev_level:
                bio_labels.append(f'B-{level}')
            else:
                bio_labels.append(f'I-{level}')
            prev_level = level
        
        return [self.label_map[label] for label in bio_labels]
    
    def create_augmented_data(self, base_examples):
        """Create augmented versions of existing examples"""
        augmented = []
        
        for example in base_examples:
            # Create 3 augmented versions per example
            for aug_type in ['rotate', 'brightness', 'noise']:
                aug_example = self.augment_example(example, aug_type)
                if aug_example:
                    augmented.append(aug_example)
        
        return augmented
    
    def augment_example(self, example, aug_type):
        """Apply specific augmentation"""
        try:
            new_example = example.copy()
            image = example['image']
            
            if aug_type == 'rotate':
                angle = random.choice([-1, 1])
                augmented_image = image.rotate(angle, expand=True, fillcolor='white')
            elif aug_type == 'brightness':
                from PIL import ImageEnhance
                enhancer = ImageEnhance.Brightness(image)
                augmented_image = enhancer.enhance(random.uniform(0.8, 1.2))
            elif aug_type == 'noise':
                # Add slight noise
                import numpy as np
                img_array = np.array(image)
                noise = np.random.normal(0, 5, img_array.shape).astype(np.uint8)
                augmented_image = Image.fromarray(np.clip(img_array + noise, 0, 255))
            
            new_example['image'] = augmented_image
            new_example['document_id'] = f"{example['document_id']}_{aug_type}"
            
            return new_example
            
        except Exception as e:
            print(f"⚠️ Augmentation failed: {e}")
            return None
    
    # Keep your existing helper methods
    def create_training_example(self, doc):
        """Original method for FUNSD data"""
        try:
            if 'image_path' in doc:
                image = Image.open(doc['image_path'])
            else:
                image = doc.get('image')
                
            width, height = image.size
            words, word_boxes = self.get_ocr_data_from_image(image)
            word_labels = self.assign_word_labels(words, word_boxes, doc['headers'])
            
            return {
                'document_id': doc['document_id'],
                'words': words,
                'boxes': [self.normalize_box(box, width, height) for box in word_boxes],
                'labels': word_labels,
                'image': image
            }
        except Exception as e:
            print(f"❌ Error creating example for {doc.get('document_id', 'unknown')}: {e}")
            return None
    
    def get_ocr_data_from_image(self, image):
        """Extract OCR from image"""
        ocr_data = pytesseract.image_to_data(
            image, output_type=pytesseract.Output.DICT, config='--psm 6'
        )
        
        words, boxes = [], []
        for i in range(len(ocr_data['text'])):
            if int(ocr_data['conf'][i]) > 30:
                word = ocr_data['text'][i].strip()
                if word:
                    words.append(word)
                    boxes.append([
                        ocr_data['left'][i], ocr_data['top'][i],
                        ocr_data['left'][i] + ocr_data['width'][i],
                        ocr_data['top'][i] + ocr_data['height'][i]
                    ])
        return words, boxes
    
    def assign_word_labels(self, words, word_boxes, headers):
        labels = [0] * len(words)  # Default to 'O'
        for header in headers:
            header_bbox = header['bbox']
            header_level = header['level']
            for i, word_box in enumerate(word_boxes):
                if self.boxes_overlap(word_box, header_bbox):
                    labels[i] = self.label_map.get(f'B-{header_level}', 0)
        return labels
    
    def boxes_overlap(self, box1, box2, threshold=0.5):
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        if x2 <= x1 or y2 <= y1:
            return False
        
        intersection = (x2 - x1) * (y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        return (intersection / box1_area) > threshold
    
    def normalize_box(self, box, width, height):
        return [
            int(1000 * box[0] / width), int(1000 * box[1] / height),
            int(1000 * box[2] / width), int(1000 * box[3] / height)
        ]

if __name__ == "__main__":
    preparator = LayoutLMDataPreparator("data/processed")
    training_data = preparator.prepare_training_data()
