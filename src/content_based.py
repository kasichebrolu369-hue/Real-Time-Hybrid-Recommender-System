"""
Content-Based Filtering Module
Implements similarity-based recommendations using embeddings and features
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from typing import List, Tuple, Dict
import pickle
import os


class ContentBasedFiltering:
    """Content-based recommender using item features and embeddings"""
    
    def __init__(self, top_k_candidates=200, similarity_threshold=0.1):
        """
        Initialize content-based filtering
        
        Args:
            top_k_candidates: Number of candidates to retrieve
            similarity_threshold: Minimum similarity score
        """
        self.top_k_candidates = top_k_candidates
        self.similarity_threshold = similarity_threshold
        
        # Embeddings and features
        self.text_embeddings = None
        self.image_embeddings = None
        self.tfidf_matrix = None
        self.category_similarity = None
        
        # Mappings
        self.item_to_idx = None
        self.idx_to_item = None
        self.products_df = None
        
        # Precomputed similarity matrices
        self.text_similarity_matrix = None
        self.image_similarity_matrix = None
        
    def load_item_features(self, products_df: pd.DataFrame, 
                          text_embeddings: np.ndarray,
                          image_embeddings: np.ndarray,
                          tfidf_matrix=None):
        """
        Load item features and embeddings
        
        Args:
            products_df: Products dataframe
            text_embeddings: Text embedding matrix
            image_embeddings: Image embedding matrix
            tfidf_matrix: Optional TF-IDF matrix
        """
        print("Loading item features for content-based filtering...")
        
        self.products_df = products_df
        self.text_embeddings = text_embeddings
        self.image_embeddings = image_embeddings
        self.tfidf_matrix = tfidf_matrix
        
        # Create mappings
        self.item_to_idx = {item_id: idx for idx, item_id in enumerate(products_df['item_id'])}
        self.idx_to_item = {idx: item_id for item_id, idx in self.item_to_idx.items()}
        
        # Build category similarity matrix
        self._build_category_similarity()
        
        print(f"✓ Loaded features for {len(products_df)} items")
        
    def _build_category_similarity(self):
        """Build category-based similarity matrix"""
        print("Building category similarity matrix...")
        
        categories = self.products_df['category'].values
        n_items = len(categories)
        
        # One-hot encode categories
        unique_categories = np.unique(categories)
        category_to_idx = {cat: idx for idx, cat in enumerate(unique_categories)}
        
        category_matrix = np.zeros((n_items, len(unique_categories)))
        for i, cat in enumerate(categories):
            category_matrix[i, category_to_idx[cat]] = 1
        
        # Compute similarity
        self.category_similarity = cosine_similarity(category_matrix)
        
        print(f"✓ Category similarity matrix shape: {self.category_similarity.shape}")
        
    def precompute_similarity_matrices(self):
        """Precompute similarity matrices for faster retrieval"""
        print("Precomputing similarity matrices...")
        
        print("  Computing text similarity...")
        self.text_similarity_matrix = cosine_similarity(self.text_embeddings)
        
        print("  Computing image similarity...")
        self.image_similarity_matrix = cosine_similarity(self.image_embeddings)
        
        print("✓ Similarity matrices precomputed")
        
    def get_similar_items_by_text(self, item_id: str, n_similar=20) -> List[Tuple[str, float]]:
        """Get similar items based on text embeddings"""
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        
        if self.text_similarity_matrix is not None:
            similarities = self.text_similarity_matrix[item_idx]
        else:
            item_embedding = self.text_embeddings[item_idx].reshape(1, -1)
            similarities = cosine_similarity(item_embedding, self.text_embeddings)[0]
        
        # Get top similar items (excluding the item itself)
        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
        
        similar_items = [(self.idx_to_item[idx], float(similarities[idx])) 
                        for idx in similar_indices 
                        if similarities[idx] > self.similarity_threshold]
        
        return similar_items
    
    def get_similar_items_by_image(self, item_id: str, n_similar=20) -> List[Tuple[str, float]]:
        """Get similar items based on image embeddings"""
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        
        if self.image_similarity_matrix is not None:
            similarities = self.image_similarity_matrix[item_idx]
        else:
            item_embedding = self.image_embeddings[item_idx].reshape(1, -1)
            similarities = cosine_similarity(item_embedding, self.image_embeddings)[0]
        
        # Get top similar items
        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
        
        similar_items = [(self.idx_to_item[idx], float(similarities[idx])) 
                        for idx in similar_indices 
                        if similarities[idx] > self.similarity_threshold]
        
        return similar_items
    
    def get_similar_items_by_category(self, item_id: str, n_similar=20) -> List[Tuple[str, float]]:
        """Get similar items in the same category"""
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        similarities = self.category_similarity[item_idx]
        
        # Get top similar items
        similar_indices = np.argsort(similarities)[::-1][1:n_similar+1]
        
        similar_items = [(self.idx_to_item[idx], float(similarities[idx])) 
                        for idx in similar_indices 
                        if similarities[idx] > 0]
        
        return similar_items
    
    def get_hybrid_similar_items(self, item_id: str, n_similar=20,
                                 text_weight=0.5, image_weight=0.3, 
                                 category_weight=0.2) -> List[Tuple[str, float]]:
        """
        Get similar items using weighted combination of all features
        
        Args:
            item_id: Item ID
            n_similar: Number of similar items
            text_weight: Weight for text similarity
            image_weight: Weight for image similarity
            category_weight: Weight for category similarity
            
        Returns:
            List of (item_id, score) tuples
        """
        if item_id not in self.item_to_idx:
            return []
        
        item_idx = self.item_to_idx[item_id]
        
        # Get similarities
        if self.text_similarity_matrix is not None:
            text_sim = self.text_similarity_matrix[item_idx]
        else:
            item_text_emb = self.text_embeddings[item_idx].reshape(1, -1)
            text_sim = cosine_similarity(item_text_emb, self.text_embeddings)[0]
        
        if self.image_similarity_matrix is not None:
            image_sim = self.image_similarity_matrix[item_idx]
        else:
            item_image_emb = self.image_embeddings[item_idx].reshape(1, -1)
            image_sim = cosine_similarity(item_image_emb, self.image_embeddings)[0]
        
        category_sim = self.category_similarity[item_idx]
        
        # Combine similarities
        combined_similarity = (text_weight * text_sim + 
                              image_weight * image_sim + 
                              category_weight * category_sim)
        
        # Get top items
        similar_indices = np.argsort(combined_similarity)[::-1][1:n_similar+1]
        
        similar_items = [(self.idx_to_item[idx], float(combined_similarity[idx])) 
                        for idx in similar_indices 
                        if combined_similarity[idx] > self.similarity_threshold]
        
        return similar_items
    
    def get_user_recommendations(self, user_profile_embedding: np.ndarray,
                                user_favorite_categories: List[str] = None,
                                n_recommendations=20) -> List[Tuple[str, float]]:
        """
        Get recommendations for a user based on their profile
        
        Args:
            user_profile_embedding: User's aggregated embedding
            user_favorite_categories: User's favorite categories
            n_recommendations: Number of recommendations
            
        Returns:
            List of (item_id, score) tuples
        """
        # Compute similarity between user profile and all items
        user_emb = user_profile_embedding.reshape(1, -1)
        text_similarities = cosine_similarity(user_emb, self.text_embeddings)[0]
        
        # Boost scores for favorite categories
        if user_favorite_categories:
            category_boost = np.zeros(len(self.products_df))
            for cat in user_favorite_categories:
                cat_mask = self.products_df['category'] == cat
                category_boost[cat_mask] = 0.2  # 20% boost
            
            text_similarities = text_similarities * (1 + category_boost)
        
        # Get top recommendations
        top_indices = np.argsort(text_similarities)[::-1][:n_recommendations]
        
        recommendations = [(self.idx_to_item[idx], float(text_similarities[idx])) 
                          for idx in top_indices 
                          if text_similarities[idx] > self.similarity_threshold]
        
        return recommendations
    
    def get_batch_recommendations(self, user_profiles: Dict,
                                  n_recommendations=20) -> Dict[str, List[Tuple[str, float]]]:
        """
        Get recommendations for multiple users
        
        Args:
            user_profiles: Dictionary of user_id -> profile dict
            n_recommendations: Number of recommendations per user
            
        Returns:
            Dictionary mapping user_id to recommendations
        """
        print(f"Generating content-based recommendations for {len(user_profiles)} users...")
        
        recommendations = {}
        
        for user_id, profile in user_profiles.items():
            user_embedding = profile['embedding']
            favorite_categories = profile.get('favorite_categories', [])
            
            recommendations[user_id] = self.get_user_recommendations(
                user_embedding,
                favorite_categories,
                n_recommendations
            )
        
        print(f"✓ Generated content-based recommendations for {len(recommendations)} users")
        
        return recommendations
    
    def get_cold_start_recommendations(self, item_category: str = None,
                                      price_range: Tuple[float, float] = None,
                                      n_recommendations=20) -> List[Tuple[str, float]]:
        """
        Get recommendations for cold start scenarios
        
        Args:
            item_category: Preferred category
            price_range: (min_price, max_price)
            n_recommendations: Number of recommendations
            
        Returns:
            List of (item_id, score) tuples
        """
        filtered_df = self.products_df.copy()
        
        # Filter by category
        if item_category:
            filtered_df = filtered_df[filtered_df['category'] == item_category]
        
        # Filter by price range
        if price_range:
            min_price, max_price = price_range
            filtered_df = filtered_df[
                (filtered_df['price'] >= min_price) & 
                (filtered_df['price'] <= max_price)
            ]
        
        # Return top items by some criteria (e.g., random or popularity)
        if len(filtered_df) == 0:
            filtered_df = self.products_df
        
        # Sample items
        n_recommendations = min(n_recommendations, len(filtered_df))
        sampled_items = filtered_df.sample(n=n_recommendations)
        
        recommendations = [(row['item_id'], 1.0) for _, row in sampled_items.iterrows()]
        
        return recommendations
    
    def save_model(self, filepath='models/cb_model.pkl'):
        """Save the content-based model"""
        print(f"Saving content-based model to {filepath}...")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'top_k_candidates': self.top_k_candidates,
            'similarity_threshold': self.similarity_threshold,
            'item_to_idx': self.item_to_idx,
            'idx_to_item': self.idx_to_item,
            'text_similarity_matrix': self.text_similarity_matrix,
            'image_similarity_matrix': self.image_similarity_matrix,
            'category_similarity': self.category_similarity
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath='models/cb_model.pkl'):
        """Load a saved content-based model"""
        print(f"Loading content-based model from {filepath}...")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.top_k_candidates = model_data['top_k_candidates']
        self.similarity_threshold = model_data['similarity_threshold']
        self.item_to_idx = model_data['item_to_idx']
        self.idx_to_item = model_data['idx_to_item']
        self.text_similarity_matrix = model_data['text_similarity_matrix']
        self.image_similarity_matrix = model_data['image_similarity_matrix']
        self.category_similarity = model_data['category_similarity']
        
        print(f"✓ Model loaded from {filepath}")


if __name__ == "__main__":
    # Test content-based filtering
    from feature_engineering import FeatureEngineering
    
    # Load data
    fe = FeatureEngineering()
    users_df, products_df, interactions_df, text_embeddings, image_embeddings = fe.load_data()
    
    # Build content-based model
    cb = ContentBasedFiltering(top_k_candidates=200)
    cb.load_item_features(products_df, text_embeddings, image_embeddings)
    cb.precompute_similarity_matrices()
    
    # Test item similarity
    test_item = products_df['item_id'].iloc[0]
    similar_items = cb.get_hybrid_similar_items(test_item, n_similar=10)
    
    print(f"\nTop 10 similar items to {test_item}:")
    test_item_info = products_df[products_df['item_id'] == test_item].iloc[0]
    print(f"Reference: {test_item} ({test_item_info['category']}, ${test_item_info['price']:.2f})")
    print()
    
    for i, (item_id, score) in enumerate(similar_items, 1):
        item_info = products_df[products_df['item_id'] == item_id].iloc[0]
        print(f"{i}. {item_id} ({item_info['category']}, ${item_info['price']:.2f}) - Score: {score:.4f}")
    
    # Save model
    cb.save_model()
    
    print("\n✓ Content-based filtering test completed!")
