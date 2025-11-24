"""
Quick Start Script for Hybrid Recommender System
Run this to see the system in action with minimal setup
"""

import warnings
warnings.filterwarnings('ignore')

print("""
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║       HYBRID RECOMMENDER SYSTEM - QUICK START                    ║
║                                                                   ║
║  Real-Time Multi-Modal Recommendation Engine                     ║
║  Combining CF + CB + Deep Learning + Diversity Re-ranking        ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝
""")

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from main import HybridRecommenderPipeline

def main():
    """Run a quick demo of the system"""
    
    print("\n🚀 Starting Hybrid Recommender System Demo...")
    print("This will demonstrate the complete recommendation pipeline.\n")
    
    # Check if data already exists
    data_exists = os.path.exists('data/users.csv')
    
    if data_exists:
        print("📁 Found existing data. Skipping data generation...")
        skip_data = True
    else:
        print("📊 No existing data found. Will generate synthetic data...")
        skip_data = False
    
    try:
        # Initialize pipeline
        pipeline = HybridRecommenderPipeline(config_path='config/config.yaml')
        
        # Run full pipeline
        print("\n" + "="*80)
        print("RUNNING COMPLETE PIPELINE")
        print("="*80)
        print("\nThis may take 5-10 minutes depending on your hardware...")
        print("(GPU acceleration recommended for deep learning model)\n")
        
        results = pipeline.run_full_pipeline(skip_data_generation=skip_data)
        
        # Display results
        print("\n" + "="*80)
        print("FINAL RESULTS")
        print("="*80)
        
        print("\nKey Metrics:")
        print(f"  • Precision@10: {results.get('precision@10', 0):.4f}")
        print(f"  • Recall@10:    {results.get('recall@10', 0):.4f}")
        print(f"  • NDCG@10:      {results.get('ndcg@10', 0):.4f}")
        print(f"  • MAP:          {results.get('map', 0):.4f}")
        print(f"  • Coverage:     {results.get('coverage', 0):.4f}")
        print(f"  • Diversity:    {results.get('diversity', 0):.4f}")
        
        # Demo recommendations
        print("\n" + "="*80)
        print("SAMPLE RECOMMENDATIONS")
        print("="*80)
        
        pipeline.demo_recommendations(n_users=3)
        
        print("\n✅ Demo completed successfully!")
        print("\nNext steps:")
        print("  1. Check the 'models/' directory for trained models")
        print("  2. Check the 'results/' directory for evaluation metrics")
        print("  3. Run 'jupyter notebook notebooks/Hybrid_Recommender_Demo.ipynb' for interactive demo")
        print("  4. Modify 'config/config.yaml' to customize the system")
        
    except Exception as e:
        print(f"\n❌ Error occurred: {str(e)}")
        print("\nTroubleshooting:")
        print("  1. Ensure all dependencies are installed: pip install -r requirements.txt")
        print("  2. Check that Python 3.8+ is being used")
        print("  3. Verify sufficient disk space for data and models")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
