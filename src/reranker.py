"""
Re-ranking Module with Diversity Optimization
Implements Maximal Marginal Relevance (MMR) for diverse recommendations
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Dict
import pickle


class DiversityReranker:
    """Re-rank recommendations to improve diversity while maintaining relevance"""
    
    def __init__(self, lambda_diversity=0.3, top_k_final=10):
        """
        Initialize re-ranker
        
        Args:
            lambda_diversity: Trade-off between relevance and diversity (0-1)
                            Higher values favor relevance, lower favor diversity
            top_k_final: Final number of recommendations after re-ranking
        """
        self.lambda_diversity = lambda_diversity
        self.top_k_final = top_k_final
        
        self.item_embeddings = None
        self.item_to_idx = None
        self.products_df = None
        
    def load_item_embeddings(self, item_embeddings: np.ndarray,
                            item_to_idx: Dict,
                            products_df: pd.DataFrame):
        """
        Load item embeddings for similarity computation
        
        Args:
            item_embeddings: Item embedding matrix
            item_to_idx: Item ID to index mapping
            products_df: Products dataframe
        """
        self.item_embeddings = item_embeddings
        self.item_to_idx = item_to_idx
        self.products_df = products_df
        
    def rerank_mmr(self, recommendations: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """
        Re-rank using Maximal Marginal Relevance (MMR)
        
        MMR formula: score = λ * relevance - (1 - λ) * max_similarity_to_selected
        
        Args:
            recommendations: List of (item_id, relevance_score) tuples
            
        Returns:
            Re-ranked list of (item_id, score) tuples
        """
        if len(recommendations) == 0:
            return []
        
        # Extract items and scores
        items = [item_id for item_id, _ in recommendations]
        relevance_scores = {item_id: score for item_id, score in recommendations}
        
        # Initialize
        selected = []
        remaining = items.copy()
        
        # Select first item (highest relevance)
        first_item = remaining[0]
        selected.append(first_item)
        remaining.remove(first_item)
        
        # Iteratively select diverse items
        while len(selected) < min(self.top_k_final, len(items)) and remaining:
            mmr_scores = {}
            
            for item in remaining:
                # Relevance component
                relevance = relevance_scores.get(item, 0.0)
                
                # Diversity component (similarity to already selected items)
                if item in self.item_to_idx:
                    item_idx = self.item_to_idx[item]
                    item_emb = self.item_embeddings[item_idx].reshape(1, -1)
                    
                    max_similarity = 0.0
                    for selected_item in selected:
                        if selected_item in self.item_to_idx:
                            selected_idx = self.item_to_idx[selected_item]
                            selected_emb = self.item_embeddings[selected_idx].reshape(1, -1)
                            similarity = cosine_similarity(item_emb, selected_emb)[0][0]
                            max_similarity = max(max_similarity, similarity)
                else:
                    max_similarity = 0.0
                
                # MMR score
                mmr_score = (self.lambda_diversity * relevance - 
                            (1 - self.lambda_diversity) * max_similarity)
                mmr_scores[item] = mmr_score
            
            # Select item with highest MMR score
            best_item = max(mmr_scores, key=mmr_scores.get)
            selected.append(best_item)
            remaining.remove(best_item)
        
        # Create re-ranked list with original relevance scores
        reranked = [(item_id, relevance_scores[item_id]) for item_id in selected]
        
        return reranked
    
    def rerank_category_diversity(self, recommendations: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """
        Re-rank to ensure category diversity
        
        Args:
            recommendations: List of (item_id, score) tuples
            
        Returns:
            Re-ranked list with diverse categories
        """
        if len(recommendations) == 0 or self.products_df is None:
            return recommendations[:self.top_k_final]
        
        selected = []
        category_counts = {}
        
        # Create item to category mapping
        item_to_category = {}
        for _, row in self.products_df.iterrows():
            item_to_category[row['item_id']] = row['category']
        
        # Select items ensuring category diversity
        for item_id, score in recommendations:
            if len(selected) >= self.top_k_final:
                break
            
            category = item_to_category.get(item_id, 'Unknown')
            
            # Limit items per category (max 40% of recommendations)
            max_per_category = max(1, int(self.top_k_final * 0.4))
            
            if category_counts.get(category, 0) < max_per_category:
                selected.append((item_id, score))
                category_counts[category] = category_counts.get(category, 0) + 1
        
        # Fill remaining slots if needed
        if len(selected) < self.top_k_final:
            for item_id, score in recommendations:
                if item_id not in [s[0] for s in selected]:
                    selected.append((item_id, score))
                    if len(selected) >= self.top_k_final:
                        break
        
        return selected
    
    def rerank_price_diversity(self, recommendations: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """
        Re-rank to ensure price range diversity
        
        Args:
            recommendations: List of (item_id, score) tuples
            
        Returns:
            Re-ranked list with diverse price ranges
        """
        if len(recommendations) == 0 or self.products_df is None:
            return recommendations[:self.top_k_final]
        
        # Create item to price mapping
        item_to_price = {}
        for _, row in self.products_df.iterrows():
            item_to_price[row['item_id']] = row['price']
        
        # Define price buckets
        prices = [item_to_price.get(item_id, 0) for item_id, _ in recommendations]
        if not prices:
            return recommendations[:self.top_k_final]
        
        min_price = min(prices)
        max_price = max(prices)
        price_range = max_price - min_price
        
        if price_range == 0:
            return recommendations[:self.top_k_final]
        
        # Create 3 price buckets: low, medium, high
        def get_price_bucket(price):
            normalized = (price - min_price) / price_range
            if normalized < 0.33:
                return 'low'
            elif normalized < 0.67:
                return 'medium'
            else:
                return 'high'
        
        selected = []
        bucket_counts = {'low': 0, 'medium': 0, 'high': 0}
        
        # Distribute across price buckets
        max_per_bucket = max(1, int(self.top_k_final / 3) + 1)
        
        for item_id, score in recommendations:
            if len(selected) >= self.top_k_final:
                break
            
            price = item_to_price.get(item_id, 0)
            bucket = get_price_bucket(price)
            
            if bucket_counts[bucket] < max_per_bucket:
                selected.append((item_id, score))
                bucket_counts[bucket] += 1
        
        # Fill remaining slots
        if len(selected) < self.top_k_final:
            for item_id, score in recommendations:
                if item_id not in [s[0] for s in selected]:
                    selected.append((item_id, score))
                    if len(selected) >= self.top_k_final:
                        break
        
        return selected
    
    def rerank_hybrid(self, recommendations: List[Tuple[str, float]],
                     use_mmr=True, use_category=True, 
                     use_price=False) -> List[Tuple[str, float]]:
        """
        Apply multiple re-ranking strategies
        
        Args:
            recommendations: List of (item_id, score) tuples
            use_mmr: Apply MMR re-ranking
            use_category: Apply category diversity
            use_price: Apply price diversity
            
        Returns:
            Re-ranked recommendations
        """
        if len(recommendations) == 0:
            return []
        
        result = recommendations
        
        # Apply MMR first (most important for diversity)
        if use_mmr and self.item_embeddings is not None:
            result = self.rerank_mmr(result)
        
        # Then apply category diversity
        if use_category:
            result = self.rerank_category_diversity(result)
        
        # Finally apply price diversity
        if use_price:
            result = self.rerank_price_diversity(result)
        
        return result[:self.top_k_final]
    
    def compute_diversity_score(self, recommendations: List[str]) -> float:
        """
        Compute diversity score for a list of recommendations
        
        Args:
            recommendations: List of item IDs
            
        Returns:
            Average pairwise dissimilarity (0-1, higher is more diverse)
        """
        if len(recommendations) <= 1 or self.item_embeddings is None:
            return 0.0
        
        # Get embeddings for recommended items
        embeddings = []
        for item_id in recommendations:
            if item_id in self.item_to_idx:
                idx = self.item_to_idx[item_id]
                embeddings.append(self.item_embeddings[idx])
        
        if len(embeddings) <= 1:
            return 0.0
        
        embeddings = np.array(embeddings)
        
        # Compute pairwise similarities
        similarities = cosine_similarity(embeddings)
        
        # Get upper triangle (excluding diagonal)
        n = len(similarities)
        upper_triangle = similarities[np.triu_indices(n, k=1)]
        
        # Average dissimilarity
        avg_dissimilarity = 1 - upper_triangle.mean()
        
        return float(avg_dissimilarity)
    
    def compute_category_coverage(self, recommendations: List[str]) -> float:
        """
        Compute category coverage (what fraction of categories are represented)
        
        Args:
            recommendations: List of item IDs
            
        Returns:
            Category coverage ratio (0-1)
        """
        if len(recommendations) == 0 or self.products_df is None:
            return 0.0
        
        # Get total categories
        total_categories = len(self.products_df['category'].unique())
        
        # Get categories in recommendations
        rec_categories = set()
        for item_id in recommendations:
            item_data = self.products_df[self.products_df['item_id'] == item_id]
            if len(item_data) > 0:
                rec_categories.add(item_data.iloc[0]['category'])
        
        coverage = len(rec_categories) / total_categories
        
        return coverage


if __name__ == "__main__":
    # Test re-ranking
    from feature_engineering import FeatureEngineering
    
    # Load data
    fe = FeatureEngineering()
    users_df, products_df, interactions_df, text_embeddings, image_embeddings = fe.load_data()
    
    item_to_idx = {item_id: idx for idx, item_id in enumerate(products_df['item_id'])}
    
    # Initialize re-ranker
    reranker = DiversityReranker(lambda_diversity=0.3, top_k_final=10)
    reranker.load_item_embeddings(text_embeddings, item_to_idx, products_df)
    
    # Create sample recommendations (top 20)
    sample_recommendations = [(products_df['item_id'].iloc[i], np.random.random()) 
                             for i in range(20)]
    sample_recommendations.sort(key=lambda x: x[1], reverse=True)
    
    print("Original recommendations (top 10):")
    for i, (item_id, score) in enumerate(sample_recommendations[:10], 1):
        item_info = products_df[products_df['item_id'] == item_id].iloc[0]
        print(f"{i}. {item_id} ({item_info['category']}) - Score: {score:.4f}")
    
    # Re-rank
    reranked = reranker.rerank_hybrid(sample_recommendations, use_mmr=True, use_category=True)
    
    print("\nRe-ranked recommendations:")
    for i, (item_id, score) in enumerate(reranked, 1):
        item_info = products_df[products_df['item_id'] == item_id].iloc[0]
        print(f"{i}. {item_id} ({item_info['category']}) - Score: {score:.4f}")
    
    # Compute diversity metrics
    original_items = [item_id for item_id, _ in sample_recommendations[:10]]
    reranked_items = [item_id for item_id, _ in reranked]
    
    original_diversity = reranker.compute_diversity_score(original_items)
    reranked_diversity = reranker.compute_diversity_score(reranked_items)
    
    original_coverage = reranker.compute_category_coverage(original_items)
    reranked_coverage = reranker.compute_category_coverage(reranked_items)
    
    print("\n" + "="*60)
    print("DIVERSITY METRICS")
    print("="*60)
    print(f"Original diversity score: {original_diversity:.4f}")
    print(f"Re-ranked diversity score: {reranked_diversity:.4f}")
    print(f"Improvement: {(reranked_diversity - original_diversity) / original_diversity * 100:.1f}%")
    print()
    print(f"Original category coverage: {original_coverage:.4f}")
    print(f"Re-ranked category coverage: {reranked_coverage:.4f}")
    print(f"Improvement: {(reranked_coverage - original_coverage) / original_coverage * 100:.1f}%")
    
    print("\n✓ Re-ranking test completed!")
