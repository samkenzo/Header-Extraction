import json
import os
from collections import defaultdict
import matplotlib.pyplot as plt
from test_header_model import AdvancedHeaderExtractor

class ModelEvaluator:
    def __init__(self):
        self.extractor = AdvancedHeaderExtractor()
        
    def evaluate_with_ground_truth(self, test_data_file):
        """Evaluate model against known ground truth data"""
        print("📊 Starting quantitative evaluation...")
        
        # Load ground truth data (you'll need to create this)
        if not os.path.exists(test_data_file):
            print("⚠️ Ground truth file not found. Creating sample evaluation...")
            return self.evaluate_synthetic_documents()
        
        with open(test_data_file, 'r') as f:
            ground_truth = json.load(f)
        
        results = {
            'precision': {},
            'recall': {},
            'f1_score': {},
            'accuracy_by_level': {}
        }
        
        for level in ['H1', 'H2', 'H3', 'H4']:
            true_positives = 0
            false_positives = 0
            false_negatives = 0
            
            for doc_data in ground_truth:
                predicted = self.extractor.extract_headers_with_confidence(doc_data['image_path'])
                
                if not predicted.get('success'):
                    continue
                
                pred_headers = set()
                for header in predicted['headers'][level]:
                    if isinstance(header, dict):
                        pred_headers.add(header['text'].lower().strip())
                    else:
                        pred_headers.add(header.lower().strip())
                
                true_headers = set(h.lower().strip() for h in doc_data['true_headers'][level])
                
                true_positives += len(pred_headers & true_headers)
                false_positives += len(pred_headers - true_headers)
                false_negatives += len(true_headers - pred_headers)
            
            # Calculate metrics
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            
            results['precision'][level] = precision
            results['recall'][level] = recall
            results['f1_score'][level] = f1
            
            print(f"📊 {level}: Precision={precision:.3f}, Recall={recall:.3f}, F1={f1:.3f}")
        
        return results
    
    def evaluate_synthetic_documents(self):
        """Evaluate on synthetic documents where we know the structure"""
        print("🤖 Evaluating on synthetic documents...")
        
        synthetic_dir = 'data/raw_documents/synthetic_docs'
        if not os.path.exists(synthetic_dir):
            print("❌ Synthetic documents not found!")
            return {}
        
        results = defaultdict(list)
        processing_times = []
        confidence_scores = defaultdict(list)
        
        # Test on first 10 synthetic documents
        for i in range(min(10, len(os.listdir(synthetic_dir)))):
            doc_path = os.path.join(synthetic_dir, f'doc_{i:03d}.png')
            
            if not os.path.exists(doc_path):
                continue
            
            result = self.extractor.extract_headers_with_confidence(doc_path)
            
            if result.get('success'):
                processing_times.append(result['processing_info']['processing_time'])
                
                # Collect metrics
                for level in ['H1', 'H2', 'H3', 'H4']:
                    count = len(result['headers'][level])
                    results[f'{level}_count'].append(count)
                    
                    # Collect confidence scores
                    for header in result['headers'][level]:
                        if isinstance(header, dict) and 'confidence' in header:
                            confidence_scores[level].append(header['confidence'])
        
        # Generate evaluation report
        print("\n📈 SYNTHETIC DOCUMENT EVALUATION RESULTS")
        print("="*50)
        
        print(f"📊 Documents processed: {len(processing_times)}")
        print(f"⏱️ Average processing time: {sum(processing_times)/len(processing_times):.2f}s")
        
        for level in ['H1', 'H2', 'H3', 'H4']:
            if f'{level}_count' in results:
                counts = results[f'{level}_count']
                avg_count = sum(counts) / len(counts)
                print(f"🎯 {level}: Average {avg_count:.1f} headers per document")
                
                if level in confidence_scores and confidence_scores[level]:
                    avg_conf = sum(confidence_scores[level]) / len(confidence_scores[level])
                    print(f"   Confidence: {avg_conf:.3f} (±{self.std_dev(confidence_scores[level]):.3f})")
        
        return results
    
    def std_dev(self, values):
        """Calculate standard deviation"""
        if len(values) < 2:
            return 0
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        return variance ** 0.5
    
    def create_performance_report(self):
        """Create comprehensive performance report"""
        print("\n📋 Generating performance report...")
        
        report = {
            'model_info': {
                'model_path': './models/header-classifier-enhanced',
                'training_results': {
                    'final_train_loss': 0.27,
                    'final_val_loss': 0.99,
                    'epochs_trained': 8,
                    'early_stopping': True
                }
            },
            'evaluation_results': self.evaluate_synthetic_documents()
        }
        
        # Save report
        report_file = 'testing/results/performance_report.json'
        os.makedirs(os.path.dirname(report_file), exist_ok=True)
        
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"💾 Performance report saved to: {report_file}")
        return report

def run_full_evaluation():
    """Run complete model evaluation"""
    evaluator = ModelEvaluator()
    
    # Run synthetic evaluation
    evaluator.create_performance_report()
    
    print("\n✅ Evaluation complete!")
    print("📁 Check testing/results/ for detailed reports")

if __name__ == "__main__":
    run_full_evaluation()
