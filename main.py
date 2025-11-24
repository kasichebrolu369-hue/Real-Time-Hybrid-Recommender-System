"""
Main Pipeline for Hybrid Recommender System
Orchestrates the entire recommendation workflow:
1. Data Generation
2. Feature Engineering
3. Model Training (CF + CB + Deep Ranking)
4. Candidate Generation
5. Ranking
6. Re-ranking
7. Evaluation
"""

import os
import sys
import yaml
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import modules
from synthetic_data_generator import SyntheticDataGenerator
from feature_engineering import FeatureEngineering
from collaborative_filtering import CollaborativeFiltering
from content_based import ContentBasedFiltering
from reranker import DiversityReranker
from evaluator import RecommenderEvaluator

# Deep ranking model is optional (requires TensorFlow)
try:
    from deep_ranking_model import DeepRankingModel, TENSORFLOW_AVAILABLE
except ImportError:
    TENSORFLOW_AVAILABLE = False
    DeepRankingModel = None


class HybridRecommenderPipeline:
    """End-to-end hybrid recommender system pipeline"""
    
    def __init__(self, config_path='config/config.yaml'):
        """Initialize pipeline with configuration"""
        print("="*80)
        print(" HYBRID RECOMMENDER SYSTEM - PIPELINE")
        print("="*80)
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        print(f"\n✓ Configuration loaded from {config_path}")
        
        # Initialize components
        self.data_generator = None
        self.feature_eng = None
        self.cf_model = None
        self.cb_model = None
        self.ranking_model = None
        self.reranker = None
        self.evaluator = None
        
        # Data
        self.users_df = None
        self.products_df = None
        self.interactions_df = None
        self.text_embeddings = None
        self.image_embeddings = None
        
        # Features
        self.user_profiles = None
        self.interaction_matrix = None
        self.user_to_idx = None
        self.item_to_idx = None
        
    def step_1_generate_data(self):
        """Step 1: Generate synthetic data"""
        print("\n" + "="*80)
        print("STEP 1: SYNTHETIC DATA GENERATION")
        print("="*80)
        
        data_config = self.config['data']
        
        self.data_generator = SyntheticDataGenerator(
            num_users=data_config['num_users'],
            num_products=data_config['num_products'],
            num_interactions=data_config['num_interactions'],
            embedding_dim=data_config['embedding_dim'],
            seed=data_config['seed']
        )
        
        self.users_df, self.products_df, self.interactions_df = self.data_generator.generate_all(
            output_dir=self.config['paths']['data_dir']
        )
        
        print("\n✓ Step 1 completed: Data generated successfully")
        
    def step_2_feature_engineering(self):
        """Step 2: Extract and engineer features"""
        print("\n" + "="*80)
        print("STEP 2: FEATURE ENGINEERING")
        print("="*80)
        
        self.feature_eng = FeatureEngineering(
            embedding_dim=self.config['data']['embedding_dim']
        )
        
        # Load data if not already loaded
        if self.users_df is None:
            self.users_df, self.products_df, self.interactions_df, \
            self.text_embeddings, self.image_embeddings = self.feature_eng.load_data(
                data_dir=self.config['paths']['data_dir']
            )
        else:
            # Load embeddings
            data_dir = self.config['paths']['data_dir']
            self.text_embeddings = np.load(f'{data_dir}/text_embeddings.npy')
            self.image_embeddings = np.load(f'{data_dir}/image_embeddings.npy')
        
        # Build features
        print("\nBuilding features...")
        tfidf_matrix = self.feature_eng.build_tfidf_features(self.products_df)
        
        self.user_profiles = self.feature_eng.build_user_profiles(
            self.users_df, self.interactions_df, self.text_embeddings, self.products_df
        )
        
        self.interaction_matrix, self.user_to_idx, self.item_to_idx = \
            self.feature_eng.create_interaction_matrix(
                self.interactions_df, self.users_df, self.products_df
            )
        
        # Save features
        self.feature_eng.save_features(output_dir=self.config['paths']['data_dir'])
        
        print("\n✓ Step 2 completed: Features engineered successfully")
        
    def step_3_train_collaborative_filtering(self):
        """Step 3: Train collaborative filtering model"""
        print("\n" + "="*80)
        print("STEP 3: TRAIN COLLABORATIVE FILTERING (ALS)")
        print("="*80)
        
        cf_config = self.config['model']['cf']
        
        self.cf_model = CollaborativeFiltering(
            factors=cf_config['factors'],
            regularization=cf_config['regularization'],
            iterations=cf_config['iterations'],
            alpha=cf_config['alpha']
        )
        
        # Prepare and train
        interaction_matrix_sparse = self.cf_model.prepare_data(
            self.interaction_matrix, self.user_to_idx, self.item_to_idx
        )
        
        self.cf_model.train(interaction_matrix_sparse)
        
        # Save model
        self.cf_model.save_model(
            filepath=f"{self.config['paths']['models_dir']}/cf_model.pkl"
        )
        
        print("\n✓ Step 3 completed: CF model trained and saved")
        
    def step_4_train_content_based(self):
        """Step 4: Build content-based filtering"""
        print("\n" + "="*80)
        print("STEP 4: BUILD CONTENT-BASED FILTERING")
        print("="*80)
        
        cb_config = self.config['model']['cb']
        
        self.cb_model = ContentBasedFiltering(
            top_k_candidates=cb_config['top_k_candidates'],
            similarity_threshold=cb_config['similarity_threshold']
        )
        
        # Load features and precompute similarities
        self.cb_model.load_item_features(
            self.products_df, self.text_embeddings, self.image_embeddings
        )
        
        self.cb_model.precompute_similarity_matrices()
        
        # Save model
        self.cb_model.save_model(
            filepath=f"{self.config['paths']['models_dir']}/cb_model.pkl"
        )
        
        print("\n✓ Step 4 completed: CB model built and saved")
        
    def step_5_train_ranking_model(self):
        """Step 5: Train deep learning ranking model"""
        print("\n" + "="*80)
        print("STEP 5: TRAIN DEEP LEARNING RANKING MODEL")
        print("="*80)
        
        if not TENSORFLOW_AVAILABLE or DeepRankingModel is None:
            print("\n⚠️  TensorFlow not available. Skipping deep learning ranking model.")
            print("   The system will use CF + CB recommendations without neural ranking.")
            print("   To enable this feature, install TensorFlow: pip install tensorflow")
            print("\n✓ Step 5 skipped")
            return
        
        ranking_config = self.config['model']['ranking']
        
        # Prepare features for deep learning
        features_df = self.feature_eng.prepare_deep_learning_features(
            self.users_df, self.products_df, self.interactions_df,
            self.user_profiles, self.text_embeddings, self.image_embeddings
        )
        
        # Initialize and train model
        self.ranking_model = DeepRankingModel(
            embedding_dim=ranking_config['embedding_dim'],
            hidden_layers=ranking_config['hidden_layers'],
            dropout=ranking_config['dropout'],
            learning_rate=ranking_config['learning_rate']
        )
        
        X_train, X_test, y_train, y_test = self.ranking_model.prepare_data(
            features_df, test_size=self.config['evaluation']['test_size']
        )
        
        self.ranking_model.build_model()
        
        history = self.ranking_model.train(
            X_train, y_train, X_test, y_test,
            batch_size=ranking_config['batch_size'],
            epochs=ranking_config['epochs']
        )
        
        # Evaluate on test set
        test_metrics = self.ranking_model.model.evaluate(X_test, y_test, verbose=0)
        print("\nTest Set Performance:")
        print(f"  Loss: {test_metrics[0]:.4f}")
        print(f"  Accuracy: {test_metrics[1]:.4f}")
        print(f"  AUC: {test_metrics[2]:.4f}")
        print(f"  Precision: {test_metrics[3]:.4f}")
        print(f"  Recall: {test_metrics[4]:.4f}")
        
        # Save model
        self.ranking_model.save_model(
            filepath=f"{self.config['paths']['models_dir']}/ranking_model"
        )
        
        print("\n✓ Step 5 completed: Ranking model trained and saved")
        
    def step_6_initialize_reranker(self):
        """Step 6: Initialize diversity re-ranker"""
        print("\n" + "="*80)
        print("STEP 6: INITIALIZE DIVERSITY RE-RANKER")
        print("="*80)
        
        rerank_config = self.config['model']['reranking']
        
        self.reranker = DiversityReranker(
            lambda_diversity=rerank_config['lambda_diversity'],
            top_k_final=rerank_config['top_k_final']
        )
        
        self.reranker.load_item_embeddings(
            self.text_embeddings, self.item_to_idx, self.products_df
        )
        
        print("\n✓ Step 6 completed: Re-ranker initialized")
        
    def generate_recommendations_for_user(self, user_id: str, n_final=10) -> List[Tuple[str, float]]:
        """
        Generate recommendations for a single user using the full pipeline
        
        Args:
            user_id: User ID
            n_final: Number of final recommendations
            
        Returns:
            List of (item_id, score) tuples
        """
        # Step 1: Candidate Generation (CF)
        cf_candidates = self.cf_model.get_user_recommendations(
            user_id, n_recommendations=100, filter_already_liked=True
        )
        
        # Step 2: Candidate Generation (CB)
        if user_id in self.user_profiles:
            user_profile = self.user_profiles[user_id]
            cb_candidates = self.cb_model.get_user_recommendations(
                user_profile['embedding'],
                user_profile['favorite_categories'],
                n_recommendations=100
            )
        else:
            cb_candidates = []
        
        # Step 3: Merge candidates
        candidate_scores = {}
        
        # Add CF candidates (weight 0.6)
        for item_id, score in cf_candidates:
            candidate_scores[item_id] = score * 0.6
        
        # Add CB candidates (weight 0.4)
        for item_id, score in cb_candidates:
            if item_id in candidate_scores:
                candidate_scores[item_id] += score * 0.4
            else:
                candidate_scores[item_id] = score * 0.4
        
        # Sort by combined score
        merged_candidates = sorted(
            candidate_scores.items(), key=lambda x: x[1], reverse=True
        )[:50]  # Top 50 candidates for ranking
        
        # Step 4: Ranking (if we have trained ranking model and TensorFlow is available)
        if TENSORFLOW_AVAILABLE and self.ranking_model is not None and user_id in self.user_to_idx:
            # Prepare user features
            user_data = self.users_df[self.users_df['user_id'] == user_id].iloc[0]
            user_features = {
                'age': user_data['age'],
                'gender': 1 if user_data['gender'] == 'M' else 2,
                'num_interactions': self.user_profiles[user_id]['num_interactions'],
                'avg_price': self.user_profiles[user_id]['avg_price']
            }
            
            # Prepare item features
            item_features_df = self.products_df.copy()
            item_features_df['item_category'] = self.feature_eng.encode_categories(self.products_df)
            item_features_df['item_price'] = self.products_df['price']
            
            # Rank candidates
            candidate_items = [item_id for item_id, _ in merged_candidates]
            ranked = self.ranking_model.rank_candidates(
                user_id, candidate_items, user_features, item_features_df
            )
        else:
            ranked = merged_candidates[:20]
        
        # Step 5: Re-ranking for diversity
        final_recommendations = self.reranker.rerank_hybrid(
            ranked, use_mmr=True, use_category=True
        )
        
        return final_recommendations[:n_final]
    
    def step_7_evaluate_system(self):
        """Step 7: Evaluate the complete system"""
        print("\n" + "="*80)
        print("STEP 7: SYSTEM EVALUATION")
        print("="*80)
        
        eval_config = self.config['evaluation']
        
        # Initialize evaluator
        self.evaluator = RecommenderEvaluator(k_values=eval_config['k_values'])
        
        # Prepare test set (users with enough interactions)
        user_interaction_counts = self.interactions_df.groupby('user_id').size()
        test_users = user_interaction_counts[
            user_interaction_counts >= eval_config['min_interactions']
        ].index.tolist()
        
        # Sample test users
        np.random.seed(42)
        test_users = np.random.choice(test_users, size=min(500, len(test_users)), replace=False)
        
        print(f"\nEvaluating on {len(test_users)} test users...")
        
        # Generate recommendations
        recommendations_dict = {}
        for i, user_id in enumerate(test_users):
            if (i + 1) % 100 == 0:
                print(f"  Generated recommendations for {i + 1}/{len(test_users)} users")
            
            recs = self.generate_recommendations_for_user(user_id, n_final=20)
            recommendations_dict[user_id] = [item_id for item_id, _ in recs]
        
        # Prepare ground truth (held-out purchases/add_to_cart)
        ground_truth_dict = {}
        for user_id in test_users:
            user_interactions = self.interactions_df[
                (self.interactions_df['user_id'] == user_id) &
                (self.interactions_df['interaction_type'].isin(['purchase', 'add_to_cart']))
            ]
            ground_truth_dict[user_id] = user_interactions['item_id'].tolist()
        
        # Evaluate
        results = self.evaluator.evaluate_recommendations(
            recommendations_dict, ground_truth_dict
        )
        
        # Compute additional metrics
        all_recommendations = list(recommendations_dict.values())
        
        # Coverage
        coverage = self.evaluator.coverage(
            all_recommendations, len(self.products_df)
        )
        results['coverage'] = coverage
        
        # Diversity
        diversity = self.evaluator.diversity_score(
            all_recommendations, self.text_embeddings, self.item_to_idx
        )
        results['diversity'] = diversity
        
        # Novelty
        item_popularity = self.interactions_df.groupby('item_id').size().to_dict()
        novelty = self.evaluator.novelty_score(
            all_recommendations, item_popularity
        )
        results['novelty'] = novelty
        
        # Print results
        self.evaluator.print_results(results)
        
        # Save results
        self.evaluator.save_results(
            filepath=f"{self.config['paths']['results_dir']}/evaluation_results.json"
        )
        
        print("\n✓ Step 7 completed: System evaluated")
        
        return results
    
    def run_full_pipeline(self, skip_data_generation=False):
        """Run the complete pipeline"""
        print("\n" + "="*80)
        print(" RUNNING FULL HYBRID RECOMMENDER PIPELINE")
        print("="*80)
        
        # Step 1: Generate data (optional)
        if not skip_data_generation:
            self.step_1_generate_data()
        else:
            print("\nSkipping data generation (using existing data)...")
        
        # Step 2: Feature engineering
        self.step_2_feature_engineering()
        
        # Step 3: Train CF
        self.step_3_train_collaborative_filtering()
        
        # Step 4: Train CB
        self.step_4_train_content_based()
        
        # Step 5: Train ranking model
        self.step_5_train_ranking_model()
        
        # Step 6: Initialize re-ranker
        self.step_6_initialize_reranker()
        
        # Step 7: Evaluate
        results = self.step_7_evaluate_system()
        
        print("\n" + "="*80)
        print(" PIPELINE COMPLETED SUCCESSFULLY!")
        print("="*80)
        
        return results
    
    def demo_recommendations(self, n_users=5):
        """Demo recommendations for sample users"""
        print("\n" + "="*80)
        print(" DEMO: SAMPLE RECOMMENDATIONS")
        print("="*80)
        
        # Select random users
        sample_users = np.random.choice(self.users_df['user_id'].values, size=n_users, replace=False)
        
        for user_id in sample_users:
            print(f"\n{'='*80}")
            print(f"User: {user_id}")
            
            # User info
            user_data = self.users_df[self.users_df['user_id'] == user_id].iloc[0]
            print(f"Age: {user_data['age']}, Gender: {user_data['gender']}, Location: {user_data['location']}")
            
            # User history
            user_history = self.interactions_df[
                (self.interactions_df['user_id'] == user_id) &
                (self.interactions_df['interaction_type'] == 'purchase')
            ]
            
            print(f"\nPurchase History ({len(user_history)} items):")
            for _, interaction in user_history.head(3).iterrows():
                item_id = interaction['item_id']
                item_data = self.products_df[self.products_df['item_id'] == item_id].iloc[0]
                print(f"  - {item_id}: {item_data['category']}, ${item_data['price']:.2f}")
            
            # Generate recommendations
            recommendations = self.generate_recommendations_for_user(user_id, n_final=10)
            
            print(f"\nTop 10 Recommendations:")
            for i, (item_id, score) in enumerate(recommendations, 1):
                item_data = self.products_df[self.products_df['item_id'] == item_id].iloc[0]
                print(f"  {i}. {item_id}: {item_data['category']}, ${item_data['price']:.2f} (Score: {score:.4f})")


if __name__ == "__main__":
    # Run the full pipeline
    pipeline = HybridRecommenderPipeline(config_path='config/config.yaml')
    
    # Run full pipeline
    results = pipeline.run_full_pipeline(skip_data_generation=False)
    
    # Demo recommendations
    pipeline.demo_recommendations(n_users=3)
