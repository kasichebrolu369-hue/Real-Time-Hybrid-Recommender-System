"""
Evaluation Module for Recommender System
Implements Precision, Recall, NDCG, AUC, Coverage, and Diversity metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
from typing import List, Dict, Tuple
import json


class RecommenderEvaluator:
    """Evaluate recommender system performance"""
    
    def __init__(self, k_values=[5, 10, 20]):
        """
        Initialize evaluator
        
        Args:
            k_values: List of k values for metrics@k
        """
        self.k_values = k_values
        self.results = {}
        
    def precision_at_k(self, recommended: List[str], relevant: List[str], k: int) -> float:
        """
        Compute Precision@K
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant (ground truth) item IDs
            k: Cutoff position
            
        Returns:
            Precision@K score
        """
        if k == 0 or len(recommended) == 0:
            return 0.0
        
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        num_relevant = sum(1 for item in recommended_k if item in relevant_set)
        
        return num_relevant / k
    
    def recall_at_k(self, recommended: List[str], relevant: List[str], k: int) -> float:
        """
        Compute Recall@K
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant (ground truth) item IDs
            k: Cutoff position
            
        Returns:
            Recall@K score
        """
        if len(relevant) == 0 or k == 0:
            return 0.0
        
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        num_relevant = sum(1 for item in recommended_k if item in relevant_set)
        
        return num_relevant / len(relevant)
    
    def ndcg_at_k(self, recommended: List[str], relevant: List[str], k: int,
                  relevance_scores: Dict[str, float] = None) -> float:
        """
        Compute Normalized Discounted Cumulative Gain (NDCG@K)
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant (ground truth) item IDs
            k: Cutoff position
            relevance_scores: Optional dict of item_id -> relevance score
            
        Returns:
            NDCG@K score
        """
        if k == 0 or len(recommended) == 0:
            return 0.0
        
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        # Compute DCG
        dcg = 0.0
        for i, item in enumerate(recommended_k, 1):
            if item in relevant_set:
                if relevance_scores and item in relevance_scores:
                    rel = relevance_scores[item]
                else:
                    rel = 1.0
                dcg += rel / np.log2(i + 1)
        
        # Compute IDCG (ideal DCG)
        if relevance_scores:
            ideal_relevances = sorted(
                [relevance_scores.get(item, 0.0) for item in relevant],
                reverse=True
            )[:k]
        else:
            ideal_relevances = [1.0] * min(k, len(relevant))
        
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevances))
        
        if idcg == 0.0:
            return 0.0
        
        return dcg / idcg
    
    def mean_average_precision(self, recommended: List[str], relevant: List[str]) -> float:
        """
        Compute Mean Average Precision (MAP)
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant (ground truth) item IDs
            
        Returns:
            MAP score
        """
        if len(relevant) == 0 or len(recommended) == 0:
            return 0.0
        
        relevant_set = set(relevant)
        score = 0.0
        num_hits = 0.0
        
        for i, item in enumerate(recommended, 1):
            if item in relevant_set:
                num_hits += 1.0
                score += num_hits / i
        
        if num_hits == 0:
            return 0.0
        
        return score / len(relevant)
    
    def hit_rate_at_k(self, recommended: List[str], relevant: List[str], k: int) -> float:
        """
        Compute Hit Rate@K (whether any relevant item is in top K)
        
        Args:
            recommended: List of recommended item IDs
            relevant: List of relevant (ground truth) item IDs
            k: Cutoff position
            
        Returns:
            1.0 if hit, 0.0 otherwise
        """
        if k == 0 or len(recommended) == 0 or len(relevant) == 0:
            return 0.0
        
        recommended_k = set(recommended[:k])
        relevant_set = set(relevant)
        
        return 1.0 if len(recommended_k & relevant_set) > 0 else 0.0
    
    def coverage(self, all_recommendations: List[List[str]], 
                 total_items: int) -> float:
        """
        Compute catalog coverage (what fraction of items are recommended)
        
        Args:
            all_recommendations: List of recommendation lists for all users
            total_items: Total number of items in catalog
            
        Returns:
            Coverage score (0-1)
        """
        if total_items == 0:
            return 0.0
        
        recommended_items = set()
        for recommendations in all_recommendations:
            recommended_items.update(recommendations)
        
        return len(recommended_items) / total_items
    
    def diversity_score(self, all_recommendations: List[List[str]],
                       item_embeddings: np.ndarray,
                       item_to_idx: Dict) -> float:
        """
        Compute average diversity across all user recommendations
        
        Args:
            all_recommendations: List of recommendation lists
            item_embeddings: Item embedding matrix
            item_to_idx: Item ID to index mapping
            
        Returns:
            Average diversity score (0-1)
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        diversity_scores = []
        
        for recommendations in all_recommendations:
            if len(recommendations) <= 1:
                continue
            
            # Get embeddings
            embeddings = []
            for item_id in recommendations:
                if item_id in item_to_idx:
                    idx = item_to_idx[item_id]
                    embeddings.append(item_embeddings[idx])
            
            if len(embeddings) <= 1:
                continue
            
            embeddings = np.array(embeddings)
            
            # Compute pairwise similarities
            similarities = cosine_similarity(embeddings)
            
            # Get upper triangle
            n = len(similarities)
            upper_triangle = similarities[np.triu_indices(n, k=1)]
            
            # Diversity = 1 - average similarity
            diversity = 1 - upper_triangle.mean()
            diversity_scores.append(diversity)
        
        if len(diversity_scores) == 0:
            return 0.0
        
        return np.mean(diversity_scores)
    
    def novelty_score(self, all_recommendations: List[List[str]],
                     item_popularity: Dict[str, int]) -> float:
        """
        Compute average novelty (recommending less popular items)
        
        Args:
            all_recommendations: List of recommendation lists
            item_popularity: Dict of item_id -> popularity count
            
        Returns:
            Average novelty score (higher is better)
        """
        total_popularity = sum(item_popularity.values())
        
        novelty_scores = []
        
        for recommendations in all_recommendations:
            for item_id in recommendations:
                if item_id in item_popularity:
                    popularity = item_popularity[item_id]
                    # Novelty = -log(popularity / total)
                    novelty = -np.log2((popularity + 1) / (total_popularity + 1))
                    novelty_scores.append(novelty)
        
        if len(novelty_scores) == 0:
            return 0.0
        
        return np.mean(novelty_scores)
    
    def evaluate_recommendations(self, 
                                recommendations_dict: Dict[str, List[str]],
                                ground_truth_dict: Dict[str, List[str]],
                                relevance_scores_dict: Dict[str, Dict[str, float]] = None) -> Dict:
        """
        Evaluate recommendations for multiple users
        
        Args:
            recommendations_dict: Dict of user_id -> list of recommended items
            ground_truth_dict: Dict of user_id -> list of relevant items
            relevance_scores_dict: Optional dict of user_id -> dict of item_id -> score
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("Evaluating recommendations...")
        
        results = {}
        
        for k in self.k_values:
            precision_scores = []
            recall_scores = []
            ndcg_scores = []
            hit_rate_scores = []
            
            for user_id in recommendations_dict.keys():
                if user_id not in ground_truth_dict:
                    continue
                
                recommended = recommendations_dict[user_id]
                relevant = ground_truth_dict[user_id]
                
                if len(relevant) == 0:
                    continue
                
                relevance_scores = None
                if relevance_scores_dict and user_id in relevance_scores_dict:
                    relevance_scores = relevance_scores_dict[user_id]
                
                # Compute metrics
                precision_scores.append(
                    self.precision_at_k(recommended, relevant, k)
                )
                recall_scores.append(
                    self.recall_at_k(recommended, relevant, k)
                )
                ndcg_scores.append(
                    self.ndcg_at_k(recommended, relevant, k, relevance_scores)
                )
                hit_rate_scores.append(
                    self.hit_rate_at_k(recommended, relevant, k)
                )
            
            results[f'precision@{k}'] = np.mean(precision_scores) if precision_scores else 0.0
            results[f'recall@{k}'] = np.mean(recall_scores) if recall_scores else 0.0
            results[f'ndcg@{k}'] = np.mean(ndcg_scores) if ndcg_scores else 0.0
            results[f'hit_rate@{k}'] = np.mean(hit_rate_scores) if hit_rate_scores else 0.0
        
        # Compute MAP
        map_scores = []
        for user_id in recommendations_dict.keys():
            if user_id not in ground_truth_dict:
                continue
            
            recommended = recommendations_dict[user_id]
            relevant = ground_truth_dict[user_id]
            
            if len(relevant) > 0:
                map_scores.append(
                    self.mean_average_precision(recommended, relevant)
                )
        
        results['map'] = np.mean(map_scores) if map_scores else 0.0
        
        print("✓ Evaluation completed")
        
        self.results = results
        return results
    
    def evaluate_classifier_predictions(self, y_true: np.ndarray, 
                                       y_pred_proba: np.ndarray) -> Dict:
        """
        Evaluate binary classifier predictions (for ranking model)
        
        Args:
            y_true: True labels
            y_pred_proba: Predicted probabilities
            
        Returns:
            Dictionary with classification metrics
        """
        print("Evaluating classifier predictions...")
        
        results = {}
        
        # AUC
        try:
            results['auc'] = roc_auc_score(y_true, y_pred_proba)
        except:
            results['auc'] = 0.0
        
        # Average Precision
        try:
            results['average_precision'] = average_precision_score(y_true, y_pred_proba)
        except:
            results['average_precision'] = 0.0
        
        # Precision-Recall at threshold 0.5
        y_pred = (y_pred_proba >= 0.5).astype(int)
        
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        results['precision'] = precision
        results['recall'] = recall
        results['f1'] = f1
        results['accuracy'] = np.mean(y_true == y_pred)
        
        print("✓ Classifier evaluation completed")
        
        return results
    
    def print_results(self, results: Dict = None):
        """Print evaluation results in a formatted way"""
        if results is None:
            results = self.results
        
        print("\n" + "="*60)
        print("EVALUATION RESULTS")
        print("="*60)
        
        # Group by metric type
        for k in self.k_values:
            print(f"\nMetrics @ {k}:")
            print(f"  Precision@{k}: {results.get(f'precision@{k}', 0.0):.4f}")
            print(f"  Recall@{k}:    {results.get(f'recall@{k}', 0.0):.4f}")
            print(f"  NDCG@{k}:      {results.get(f'ndcg@{k}', 0.0):.4f}")
            print(f"  Hit Rate@{k}:  {results.get(f'hit_rate@{k}', 0.0):.4f}")
        
        print(f"\nOverall Metrics:")
        print(f"  MAP:           {results.get('map', 0.0):.4f}")
        
        if 'auc' in results:
            print(f"  AUC:           {results.get('auc', 0.0):.4f}")
        
        if 'coverage' in results:
            print(f"  Coverage:      {results.get('coverage', 0.0):.4f}")
        
        if 'diversity' in results:
            print(f"  Diversity:     {results.get('diversity', 0.0):.4f}")
        
        if 'novelty' in results:
            print(f"  Novelty:       {results.get('novelty', 0.0):.4f}")
    
    def save_results(self, filepath='results/evaluation_results.json'):
        """Save evaluation results to JSON file"""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Convert numpy types to Python native types for JSON serialization
        def convert_to_native(obj):
            if isinstance(obj, dict):
                return {key: convert_to_native(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            elif isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        results_native = convert_to_native(self.results)
        
        with open(filepath, 'w') as f:
            json.dump(results_native, f, indent=2)
        
        print(f"✓ Results saved to {filepath}")


if __name__ == "__main__":
    # Test evaluator
    evaluator = RecommenderEvaluator(k_values=[5, 10, 20])
    
    # Create sample data
    recommendations_dict = {
        'U000001': ['P000001', 'P000002', 'P000003', 'P000004', 'P000005'],
        'U000002': ['P000010', 'P000011', 'P000012', 'P000013', 'P000014'],
    }
    
    ground_truth_dict = {
        'U000001': ['P000002', 'P000005', 'P000020'],
        'U000002': ['P000010', 'P000030'],
    }
    
    # Evaluate
    results = evaluator.evaluate_recommendations(
        recommendations_dict, ground_truth_dict
    )
    
    evaluator.print_results()
    
    print("\n✓ Evaluator test completed!")
