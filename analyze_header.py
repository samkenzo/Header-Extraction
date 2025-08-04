import pandas as pd
import json
from pathlib import Path
import matplotlib.pyplot as plt

def analyze_header_quality():
    """Analyze the quality of header classification"""
    
    # Load processed data
    csv_file = Path("data/processed/header_analysis.csv")
    
    if not csv_file.exists():
        print("❌ Header analysis file not found. Run advanced_funsd_processor.py first.")
        return
    
    df = pd.read_csv(csv_file)
    
    print("📊 Header Quality Analysis:")
    print(f"Total headers: {len(df)}")
    
    # Distribution by level
    print(f"\nHeader level distribution:")
    level_dist = df['header_level'].value_counts().sort_index()
    for level, count in level_dist.items():
        percentage = count / len(df) * 100
        print(f"  {level}: {count} ({percentage:.1f}%)")
    
    # Confidence analysis
    print(f"\nConfidence analysis:")
    print(f"  Average confidence: {df['confidence'].mean():.2f}")
    print(f"  High confidence (>0.8): {len(df[df['confidence'] > 0.8])} headers")
    print(f"  Low confidence (<0.6): {len(df[df['confidence'] < 0.6])} headers")
    
    # Sample high-confidence headers by level
    print(f"\n🎯 High-confidence header examples:")
    for level in ['H1', 'H2', 'H3', 'H4']:
        level_headers = df[(df['header_level'] == level) & (df['confidence'] > 0.8)]
        if not level_headers.empty:
            sample = level_headers['header_text'].head(2)
            print(f"\n{level} examples:")
            for text in sample:
                print(f"  • {text[:60]}...")
    
    # Position analysis (Y coordinate)
    print(f"\n📍 Position analysis:")
    for level in ['H1', 'H2', 'H3']:
        level_data = df[df['header_level'] == level]
        if not level_data.empty:
            avg_y = level_data['y_position'].mean()
            print(f"  {level} average Y position: {avg_y:.0f}")

if __name__ == "__main__":
    analyze_header_quality()
