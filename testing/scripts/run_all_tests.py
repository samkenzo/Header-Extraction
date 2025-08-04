#!/usr/bin/env python3
"""
Comprehensive testing suite for header extraction model
"""
import os
import sys
import json
from pathlib import Path

# Add the testing scripts directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from test_header_model import AdvancedHeaderExtractor, run_comprehensive_testing
from evaluate_model import ModelEvaluator, run_full_evaluation

def main():
    """Run complete testing suite"""
    print("🧪 STARTING COMPREHENSIVE TESTING SUITE")
    print("="*60)
    
    # Ensure directories exist
    os.makedirs('testing/results', exist_ok=True)
    os.makedirs('testing/sample_docs', exist_ok=True)
    
    # Copy some test documents if they don't exist
    sample_dir = Path('testing/sample_docs')
    synthetic_dir = Path('data/raw_documents/synthetic_docs')
    
    if synthetic_dir.exists() and not any(sample_dir.glob('*.png')):
        print("📂 Copying test documents...")
        import shutil
        for i, doc in enumerate(synthetic_dir.glob('doc_*.png')):
            if i < 5:  # Copy first 5 documents
                shutil.copy(doc, sample_dir / doc.name)
        print(f"✅ Copied {min(5, len(list(synthetic_dir.glob('doc_*.png'))))} test documents")
    
    # Test 1: Basic model functionality
    print("\n" + "="*60)
    print("🔬 TEST 1: Basic Model Functionality")
    print("="*60)
    
    try:
        extractor = AdvancedHeaderExtractor()
        
        # Find a test image
        test_image = None
        for test_dir in ['testing/sample_docs', 'data/raw_documents/synthetic_docs']:
            test_path = Path(test_dir)
            if test_path.exists():
                png_files = list(test_path.glob('*.png'))
                if png_files:
                    test_image = str(png_files[0])
                    break
        
        if test_image:
            print(f"🎯 Testing with: {test_image}")
            result = extractor.extract_headers_with_confidence(test_image)
            
            if result.get('success'):
                print("✅ Basic extraction successful!")
                total_headers = sum(len(headers) for headers in result['headers'].values())
                print(f"📊 Found {total_headers} total headers")
                print(f"⏱️ Processing time: {result['processing_info']['processing_time']:.2f}s")
                
                # Run debug mode
                print("\n🔍 Running debug analysis...")
                words, predictions, probabilities = extractor.debug_model_predictions(test_image)
                
            else:
                print(f"❌ Basic test failed: {result.get('error')}")
                return False
        else:
            print("⚠️ No test images found - skipping basic test")
    
    except Exception as e:
        print(f"❌ Basic test error: {str(e)}")
        return False
    
    # Test 2: Comprehensive testing
    print("\n" + "="*60)
    print("🔬 TEST 2: Comprehensive Document Testing")
    print("="*60)
    
    try:
        comprehensive_results = run_comprehensive_testing()
        print("✅ Comprehensive testing completed!")
    except Exception as e:
        print(f"❌ Comprehensive testing failed: {str(e)}")
    
    # Test 3: Performance evaluation
    print("\n" + "="*60)
    print("🔬 TEST 3: Performance Evaluation")
    print("="*60)
    
    try:
        evaluation_results = run_full_evaluation()
        print("✅ Performance evaluation completed!")
    except Exception as e:
        print(f"❌ Performance evaluation failed: {str(e)}")
    
    # Test 4: Model robustness check
    print("\n" + "="*60)
    print("🔬 TEST 4: Model Robustness Check")
    print("="*60)
    
    robustness_check(extractor)
    
    print("\n" + "="*60)
    print("🎉 TESTING SUITE COMPLETE!")
    print("="*60)
    print("📁 Check testing/results/ for detailed reports")
    print("📊 Review the output above for any issues")
    
    return True

def robustness_check(extractor):
    """Check model robustness with edge cases"""
    print("🔧 Running robustness checks...")
    
    # Check 1: Non-existent file
    try:
        result = extractor.extract_headers_with_confidence("non_existent_file.png")
        if 'error' in result:
            print("✅ Handles non-existent files correctly")
        else:
            print("⚠️ Should return error for non-existent files")
    except Exception:
        print("✅ Properly throws exception for non-existent files")
    
    # Check 2: Model memory usage
    try:
        import psutil
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024 / 1024
        
        # Load model multiple times
        for i in range(3):
            temp_extractor = AdvancedHeaderExtractor()
            del temp_extractor
        
        mem_after = process.memory_info().rss / 1024 / 1024
        mem_diff = mem_after - mem_before
        
        if mem_diff < 500:  # Less than 500MB increase
            print(f"✅ Memory usage reasonable: +{mem_diff:.1f}MB")
        else:
            print(f"⚠️ High memory usage: +{mem_diff:.1f}MB")
            
    except ImportError:
        print("⚠️ psutil not available - skipping memory check")
    except Exception as e:
        print(f"⚠️ Memory check failed: {e}")

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
