import time
import json
import os
from test_header_model import AdvancedHeaderExtractor

def test_production_readiness():
    """Test if model is ready for production deployment"""
    print("🚀 PRODUCTION READINESS TEST")
    print("="*50)
    
    try:
        extractor = AdvancedHeaderExtractor()
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return False
    
    # Find test documents
    test_docs = []
    for test_dir in ['testing/sample_docs', 'data/raw_documents/synthetic_docs']:
        if os.path.exists(test_dir):
            for file in os.listdir(test_dir):
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    test_docs.append(os.path.join(test_dir, file))
                    if len(test_docs) >= 5:  # Test with 5 documents
                        break
            if test_docs:
                break
    
    if not test_docs:
        print("❌ No test documents found!")
        return False
    
    print(f"🎯 Testing with {len(test_docs)} documents...")
    
    # Performance benchmarks
    processing_times = []
    success_count = 0
    total_headers = 0
    error_details = []
    
    for i, doc_path in enumerate(test_docs, 1):
        print(f"\n📄 Testing document {i}/{len(test_docs)}: {os.path.basename(doc_path)}")
        
        try:
            start_time = time.time()
            result = extractor.extract_headers_with_confidence(doc_path)
            end_time = time.time()
            
            processing_time = end_time - start_time
            processing_times.append(processing_time)
            
            if result and result.get('success'):
                success_count += 1
                doc_headers = sum(len(headers) for headers in result['headers'].values())
                total_headers += doc_headers
                
                print(f"  ✅ Success: {doc_headers} headers in {processing_time:.2f}s")
                
                # Check for specific header types
                for level in ['H1', 'H2', 'H3', 'H4']:
                    if result['headers'][level]:
                        print(f"    {level}: {len(result['headers'][level])} found")
            else:
                error_msg = result.get('error', 'Unknown error') if result else 'No result returned'
                print(f"  ❌ Failed: {error_msg}")
                error_details.append(f"{os.path.basename(doc_path)}: {error_msg}")
                
        except Exception as e:
            print(f"  ❌ Exception during processing: {str(e)}")
            error_details.append(f"{os.path.basename(doc_path)}: Exception - {str(e)}")
            # Still count processing time for failed attempts
            processing_times.append(0.1)  # Default minimal time
    
    # Ensure we have at least one successful processing for calculations
    if success_count == 0:
        print("\n❌ No documents processed successfully!")
        print("Errors encountered:")
        for error in error_details:
            print(f"  • {error}")
        return False
    
    # Calculate metrics
    success_rate = success_count / len(test_docs) * 100
    avg_time = sum(processing_times) / len(processing_times) if processing_times else 0
    throughput = 1 / avg_time if avg_time > 0 else 0
    
    print(f"\n📊 PRODUCTION READINESS RESULTS:")
    print(f"  Success Rate: {success_rate:.1f}% ({success_count}/{len(test_docs)})")
    print(f"  Average Processing Time: {avg_time:.2f}s")
    print(f"  Throughput: {throughput:.1f} docs/second")
    print(f"  Total Headers Found: {total_headers}")
    print(f"  Average Headers/Doc: {total_headers/success_count:.1f}" if success_count > 0 else "  No successful extractions")
    
    # Show errors if any
    if error_details:
        print(f"\n⚠️ Errors encountered ({len(error_details)}):")
        for error in error_details[:3]:  # Show first 3 errors
            print(f"  • {error}")
        if len(error_details) > 3:
            print(f"  • ... and {len(error_details) - 3} more errors")
    
    # Production readiness criteria
    criteria = {
        'success_rate': success_rate >= 70,  # At least 70% success
        'speed': avg_time <= 5.0,            # Under 5 seconds per doc
        'header_detection': total_headers > 0  # Must find some headers
    }
    
    print(f"\n🎯 PRODUCTION CRITERIA:")
    for criterion, passed in criteria.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {criterion.replace('_', ' ').title()}: {status}")
    
    overall_ready = all(criteria.values())
    
    if overall_ready:
        print(f"\n🎉 MODEL IS PRODUCTION READY! 🚀")
        print("Ready for API deployment and batch processing.")
    else:
        print(f"\n⚠️ MODEL NEEDS IMPROVEMENT")
        print("Consider retraining or adjusting parameters.")
        
        # Provide specific recommendations
        if not criteria['success_rate']:
            print("  💡 Low success rate - check model training or input data quality")
        if not criteria['speed']:
            print("  💡 Slow processing - optimize model inference or hardware")
        if not criteria['header_detection']:
            print("  💡 No headers detected - verify model training and test data")
    
    # Save results with error handling
    try:
        results = {
            'test_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'documents_tested': len(test_docs),
            'successful_extractions': success_count,
            'success_rate': success_rate,
            'avg_processing_time': avg_time,
            'throughput': throughput,
            'total_headers_found': total_headers,
            'avg_headers_per_doc': total_headers/success_count if success_count > 0 else 0,
            'production_ready': overall_ready,
            'criteria_results': criteria,
            'errors': error_details
        }
        
        os.makedirs('testing/results', exist_ok=True)
        with open('testing/results/production_readiness.json', 'w') as f:
            json.dump(results, f, indent=2)
            
        print(f"\n💾 Results saved to: testing/results/production_readiness.json")
        
    except Exception as e:
        print(f"⚠️ Could not save results: {e}")
    
    return overall_ready

def run_debug_analysis(extractor, doc_path):
    """Safe wrapper for debug analysis that handles None returns"""
    try:
        # Check if debug method exists
        if hasattr(extractor, 'debug_model_predictions'):
            result = extractor.debug_model_predictions(doc_path)
            
            # Handle potential None return
            if result is not None:
                words, predictions, probabilities = result
                print(f"🔍 Debug: Found {len(words) if words else 0} words")
                return True
            else:
                print("⚠️ Debug analysis returned None")
                return False
        else:
            print("⚠️ Debug method not available")
            return False
            
    except Exception as e:
        print(f"⚠️ Debug analysis failed: {e}")
        return False

if __name__ == "__main__":
    print("🧪 Starting Production Readiness Test...")
    print("="*60)
    
    is_ready = test_production_readiness()
    
    if is_ready:
        print("\n🎯 Next Steps:")
        print("  1. Deploy API server")
        print("  2. Set up batch processing")
        print("  3. Configure monitoring")
    else:
        print("\n🔧 Recommended Actions:")
        print("  1. Review error logs above")
        print("  2. Check model training")
        print("  3. Verify test documents")
        print("  4. Re-run tests after fixes")
    
    print(f"\n📋 Test completed with status: {'READY' if is_ready else 'NEEDS_WORK'}")
