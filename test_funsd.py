import json
import os
from pathlib import Path
import pandas as pd

# Simple FUNSD test
def process_funsd_simple():
    print("🚀 Testing FUNSD processing...")
    
    # Check if FUNSD exists
    funsd_path = Path("data/funsd_original/dataset/training_data/annotations")
    
    if not funsd_path.exists():
        print(f"❌ FUNSD not found at {funsd_path}")
        return
    
    # Get first 5 files to test
    json_files = list(funsd_path.glob("*.json"))[:5]
    print(f"Found {len(json_files)} files to test")
    
    headers_found = []
    
    for json_file in json_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)
            
            # Find headers in this document
            for item in data.get('form', []):
                if item.get('label') == 'header':
                    headers_found.append({
                        'file': json_file.name,
                        'text': item['text'],
                        'bbox': item['box']
                    })
            
            print(f"✅ {json_file.name}: Processed successfully")
            
        except Exception as e:
            print(f"❌ {json_file.name}: {e}")
    
    print(f"\n🎯 Found {len(headers_found)} headers total")
    
    # Show some examples
    for i, header in enumerate(headers_found[:3]):
        print(f"  {i+1}. '{header['text']}'")
    
    return headers_found

if __name__ == "__main__":
    headers = process_funsd_simple()
