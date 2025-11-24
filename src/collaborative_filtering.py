"""
Collaborative Filtering Module using Alternating Least Squares (ALS)
Implements implicit matrix factorization for recommendation
"""

import numpy as np
import pandas as pd
from implicit.als import AlternatingLeastSquares
try:
    from scipy.sparse import csr_matrix
except ImportError:
    # Fallback if scipy is not available
    from implicit.cpu.matrix_factorization_base import csr_matrix
import pickle
import os
from typing import List, Dict, Tuple


class CollaborativeFiltering:
    """Collaborative Filtering using ALS for implicit feedback"""
    
    def __init__(self, factors=50, regularization=0.01, iterations=15, alpha=40):
        """
        Initialize ALS model
        
        Args:
            factors: Number of latent factors
            regularization: Regularization parameter
            iterations: Number of ALS iterations
            alpha: Confidence weight for implicit feedback
        """
        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            calculate_training_loss=True,
            random_state=42
        )
        self.alpha = alpha
        self.user_to_idx = None
        self.item_to_idx = None
        self.idx_to_user = None
        self.idx_to_item = None
        self.interaction_matrix_sparse = None
        
    def prepare_data(self, interaction_matrix: np.ndarray, 
                     user_to_idx: Dict, item_to_idx: Dict) -> csr_matrix:
        """
        Prepare interaction matrix for ALS training
        
        Args:
            interaction_matrix: Dense user-item interaction matrix
            user_to_idx: User ID to index mapping
            item_to_idx: Item ID to index mapping
            
        Returns:
            Sparse interaction matrix in CSR format
        """
        print("Preparing data for collaborative filtering...")
        
        self.user_to_idx = user_to_idx
        self.item_to_idx = item_to_idx
        self.idx_to_user = {idx: user_id for user_id, idx in user_to_idx.items()}
        self.idx_to_item = {idx: item_id for item_id, idx in item_to_idx.items()}
        
        # Apply BM25 weighting for implicit feedback
        # This helps with popularity bias
        interaction_matrix_sparse = csr_matrix(interaction_matrix)
        
        # Weight by confidence (alpha parameter)
        interaction_matrix_sparse = (interaction_matrix_sparse * self.alpha).astype(np.float32)
        
        self.interaction_matrix_sparse = interaction_matrix_sparse
        
        print(f"✓ Prepared sparse matrix: {interaction_matrix_sparse.shape}")
        print(f"  Non-zero entries: {interaction_matrix_sparse.nnz:,}")
        print(f"  Sparsity: {1 - interaction_matrix_sparse.nnz / (interaction_matrix_sparse.shape[0] * interaction_matrix_sparse.shape[1]):.4%}")
        
        return interaction_matrix_sparse
    
    def train(self, interaction_matrix_sparse: csr_matrix = None):
        """Train the ALS model"""
        if interaction_matrix_sparse is None:
            interaction_matrix_sparse = self.interaction_matrix_sparse
            
        print("\nTraining Collaborative Filtering (ALS) model...")
        print(f"  Factors: {self.model.factors}")
        print(f"  Iterations: {self.model.iterations}")
        print(f"  Regularization: {self.model.regularization}")
        
        # Fit model with user-item matrix (implicit library handles it correctly)
        # Matrix shape should be (n_users, n_items)
        self.model.fit(interaction_matrix_sparse)
        
        print("✓ Model training completed!")
        
    def get_user_recommendations(self, user_id: str, n_recommendations=20, 
                                 filter_already_liked=True) -> List[Tuple[str, float]]:
        """
        Get recommendations for a specific user
        
        Args:
            user_id: User ID
            n_recommendations: Number of recommendations to return
            filter_already_liked: Whether to filter out items user has already interacted with
            
        Returns:
            List of (item_id, score) tuples
        """
        if user_id not in self.user_to_idx:
            # Cold start: return popular items
            return self._get_popular_items(n_recommendations)
        
        user_idx = self.user_to_idx[user_id]
        
        # Get recommendations
        ids, scores = self.model.recommend(
            user_idx,
            self.interaction_matrix_sparse[user_idx],
            N=n_recommendations,
            filter_already_liked_items=filter_already_liked
        )
        
        # Convert indices to item IDs (safely handle any out-of-range indices)
        recommendations = []
        for idx, score in zip(ids, scores):
            idx_int = int(idx)  # Convert numpy int to Python int
            if idx_int in self.idx_to_item:
                recommendations.append((self.idx_to_item[idx_int], float(score)))
        
        return recommendations
    
    def get_similar_items(self, item_id: str, n_similar=10) -> List[Tuple[str, float]]:
        """
        Get similar items using item embeddings
        
        Args:
            item_id: Item ID
            n_similar: Number of similar items to return
            
        Returns:
            List of (item_id, similarity_score) tuples
        """
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        
        # Get similar items
        ids, scores = self.model.similar_items(item_idx, N=n_similar + 1)
        
        # Filter out the item itself and convert to item IDs (safely)
        similar_items = []
        for idx, score in zip(ids, scores):
            idx_int = int(idx)  # Convert numpy int to Python int
            if idx_int != item_idx and idx_int in self.idx_to_item:
                similar_items.append((self.idx_to_item[idx_int], float(score)))
        
        return similar_items[:n_similar]
    
    def get_batch_recommendations(self, user_ids: List[str], 
                                  n_recommendations=20) -> Dict[str, List[Tuple[str, float]]]:
        """
        Get recommendations for multiple users efficiently
        
        Args:
            user_ids: List of user IDs
            n_recommendations: Number of recommendations per user
            
        Returns:
            Dictionary mapping user_id to list of (item_id, score) tuples
        """
        print(f"Generating recommendations for {len(user_ids)} users...")
        
        recommendations = {}
        
        for user_id in user_ids:
            recommendations[user_id] = self.get_user_recommendations(
                user_id, n_recommendations
            )
        
        print(f"✓ Generated recommendations for {len(recommendations)} users")
        
        return recommendations
    
    def _get_popular_items(self, n_items=20) -> List[Tuple[str, float]]:
        """Get most popular items (cold start fallback)"""
        if self.interaction_matrix_sparse is None:
            return []
        
        # Sum interactions per item
        item_popularity = np.array(self.interaction_matrix_sparse.sum(axis=0)).flatten()
        
        # Get top items
        top_indices = np.argsort(item_popularity)[::-1][:n_items]
        
        popular_items = [(self.idx_to_item[idx], float(item_popularity[idx])) 
                        for idx in top_indices]
        
        return popular_items
    
    def get_user_embedding(self, user_id: str) -> np.ndarray:
        """Get learned user embedding vector"""
        if user_id not in self.user_to_idx:
            return np.zeros(self.model.factors)
        
        user_idx = self.user_to_idx[user_id]
        return self.model.user_factors[user_idx]
    
    def get_item_embedding(self, item_id: str) -> np.ndarray:
        """Get learned item embedding vector"""
        if item_id not in self.item_to_idx:
            return np.zeros(self.model.factors)
        
        item_idx = self.item_to_idx[item_id]
        return self.model.item_factors[item_idx]
    
    def save_model(self, filepath='models/cf_model.pkl'):
        """Save the trained model"""
        print(f"Saving model to {filepath}...")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model': self.model,
            'user_to_idx': self.user_to_idx,
            'item_to_idx': self.item_to_idx,
            'idx_to_user': self.idx_to_user,
            'idx_to_item': self.idx_to_item,
            'alpha': self.alpha,
            'interaction_matrix_sparse': self.interaction_matrix_sparse
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath='models/cf_model.pkl'):
        """Load a trained model"""
        print(f"Loading model from {filepath}...")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.user_to_idx = model_data['user_to_idx']
        self.item_to_idx = model_data['item_to_idx']
        self.idx_to_user = model_data['idx_to_user']
        self.idx_to_item = model_data['idx_to_item']
        self.alpha = model_data['alpha']
        self.interaction_matrix_sparse = model_data['interaction_matrix_sparse']
        
        print(f"✓ Model loaded from {filepath}")


if __name__ == "__main__":
    # Test collaborative filtering
    from feature_engineering import FeatureEngineering
    
    # Load data and features
    fe = FeatureEngineering()
    users_df, products_df, interactions_df, _, _ = fe.load_data()
    interaction_matrix, user_to_idx, item_to_idx = fe.create_interaction_matrix(
        interactions_df, users_df, products_df
    )
    
    # Train CF model
    cf = CollaborativeFiltering(factors=50, iterations=15)
    interaction_matrix_sparse = cf.prepare_data(interaction_matrix, user_to_idx, item_to_idx)
    cf.train()
    
    # Test recommendations
    test_user = users_df['user_id'].iloc[0]
    recommendations = cf.get_user_recommendations(test_user, n_recommendations=10)
    
    print(f"\nTop 10 recommendations for user {test_user}:")
    for i, (item_id, score) in enumerate(recommendations, 1):
        item_info = products_df[products_df['item_id'] == item_id].iloc[0]
        print(f"{i}. {item_id} ({item_info['category']}) - Score: {score:.4f}")
    
    # Save model
    cf.save_model()
    
    print("\n✓ Collaborative filtering test completed!")
