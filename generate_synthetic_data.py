from PIL import Image, ImageDraw, ImageFont
import json
import random
import os

def generate_synthetic_document(doc_id, num_headers=10):
    """Generate synthetic document with clear header hierarchy"""
    width, height = 800, 1200
    img = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(img)
    
    # Header templates with realistic content
    header_content = {
        'H1': ['Introduction', 'Methodology', 'Results', 'Conclusion', 'Literature Review'],
        'H2': ['Data Collection', 'Analysis Methods', 'Key Findings', 'Discussion', 'Background'],
        'H3': ['Statistical Tests', 'Sample Size', 'Limitations', 'Implementation', 'Related Work'],
        'H4': ['Error Handling', 'Performance Metrics', 'Technical Details', 'Validation']
    }
    
    font_sizes = {'H1': 24, 'H2': 20, 'H3': 16, 'H4': 14}
    indents = {'H1': 20, 'H2': 40, 'H3': 60, 'H4': 80}
    
    annotations = []
    y_pos = 50
    
    for i in range(num_headers):
        # Create realistic header hierarchy
        if i == 0:
            level = 'H1'
        elif i % 4 == 0:
            level = 'H1'
        elif i % 3 == 0:
            level = 'H2'
        elif i % 2 == 0:
            level = 'H3'
        else:
            level = 'H4'
        
        text = random.choice(header_content[level])
        font_size = font_sizes[level]
        x_pos = indents[level]
        
        # Draw text (use default font for now)
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except:
            font = ImageFont.load_default()
            
        draw.text((x_pos, y_pos), text, fill='black', font=font)
        
        # Calculate bounding box
        bbox = draw.textbbox((x_pos, y_pos), text, font=font)
        
        annotations.append({
            'text': text,
            'bbox': [bbox[0], bbox[1], bbox[2], bbox[3]],
            'label': level,
            'words': text.split()
        })
        
        y_pos += font_size + 25
        
        # Add some body text occasionally
        if random.random() > 0.7:
            body_text = "This is some body text content that follows the header."
            draw.text((x_pos + 20, y_pos), body_text, fill='gray', font=font)
            y_pos += 20
    
    return img, annotations

# Generate 50 synthetic documents
for i in range(50):
    img, annotations = generate_synthetic_document(i)
    
    # Save image
    img.save(f'data/raw_documents/synthetic_docs/doc_{i:03d}.png')
    
    # Save annotations
    with open(f'data/raw_documents/synthetic_docs/doc_{i:03d}.json', 'w') as f:
        json.dump(annotations, f, indent=2)

print("✅ Generated 50 synthetic documents!")
