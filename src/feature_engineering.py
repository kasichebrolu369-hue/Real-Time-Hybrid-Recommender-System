"""
Feature Engineering Module for Hybrid Recommender System
Handles TF-IDF, embeddings, and user profile generation
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Dict, Tuple
import pickle
import os


class FeatureEngineering:
    """Extract and engineer features for recommendation models"""
    
    def __init__(self, embedding_dim=256):
        self.embedding_dim = embedding_dim
        self.tfidf_vectorizer = None
        self.category_encoder = None
        self.scaler = StandardScaler()
        
    def load_data(self, data_dir='data') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
        """Load all data files"""
        print("Loading data files...")
        
        users_df = pd.read_csv(f'{data_dir}/users.csv')
        products_df = pd.read_csv(f'{data_dir}/products.csv')
        interactions_df = pd.read_csv(f'{data_dir}/interactions.csv')
        
        text_embeddings = np.load(f'{data_dir}/text_embeddings.npy')
        image_embeddings = np.load(f'{data_dir}/image_embeddings.npy')
        
        print(f"✓ Loaded {len(users_df)} users, {len(products_df)} products, {len(interactions_df)} interactions")
        
        return users_df, products_df, interactions_df, text_embeddings, image_embeddings
    
    def build_tfidf_features(self, products_df: pd.DataFrame, max_features=5000):
        """Build TF-IDF features from product descriptions"""
        print(f"Building TF-IDF features (max_features={max_features})...")
        
        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=2
        )
        
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(products_df['description'])
        
        print(f"✓ TF-IDF matrix shape: {tfidf_matrix.shape}")
        return tfidf_matrix
    
    def encode_categories(self, products_df: pd.DataFrame) -> np.ndarray:
        """Encode product categories"""
        print("Encoding categories...")
        
        self.category_encoder = LabelEncoder()
        category_encoded = self.category_encoder.fit_transform(products_df['category'])
        
        print(f"✓ Encoded {len(self.category_encoder.classes_)} categories")
        return category_encoded
    
    def build_user_profiles(self, users_df: pd.DataFrame, interactions_df: pd.DataFrame, 
                           text_embeddings: np.ndarray, products_df: pd.DataFrame) -> Dict:
        """Build user profiles based on interaction history"""
        print("Building user profiles from interaction history...")
        
        # Create item_id to index mapping
        item_to_idx = {item_id: idx for idx, item_id in enumerate(products_df['item_id'])}
        
        user_profiles = {}
        
        # Weight interactions by type
        interaction_weights = {
            'view': 1.0,
            'click': 2.0,
            'add_to_cart': 3.0,
            'purchase': 5.0
        }
        
        for user_id in users_df['user_id'].values:
            user_interactions = interactions_df[interactions_df['user_id'] == user_id]
            
            if len(user_interactions) == 0:
                # Cold start: use zero vector
                user_profiles[user_id] = {
                    'embedding': np.zeros(self.embedding_dim),
                    'avg_price': 0.0,
                    'num_interactions': 0,
                    'favorite_categories': []
                }
                continue
            
            # Compute weighted average of item embeddings
            weighted_embeddings = []
            weights = []
            
            for _, interaction in user_interactions.iterrows():
                item_id = interaction['item_id']
                if item_id in item_to_idx:
                    idx = item_to_idx[item_id]
                    weight = interaction_weights.get(interaction['interaction_type'], 1.0)
                    weighted_embeddings.append(text_embeddings[idx] * weight)
                    weights.append(weight)
            
            if weighted_embeddings:
                user_embedding = np.average(weighted_embeddings, axis=0, weights=weights)
                # Normalize
                user_embedding = user_embedding / (np.linalg.norm(user_embedding) + 1e-8)
            else:
                user_embedding = np.zeros(self.embedding_dim)
            
            # Get user statistics
            user_items = user_interactions['item_id'].values
            user_products = products_df[products_df['item_id'].isin(user_items)]
            
            avg_price = user_products['price'].mean() if len(user_products) > 0 else 0.0
            favorite_categories = user_products['category'].value_counts().head(3).index.tolist() if len(user_products) > 0 else []
            
            user_profiles[user_id] = {
                'embedding': user_embedding,
                'avg_price': avg_price,
                'num_interactions': len(user_interactions),
                'favorite_categories': favorite_categories
            }
        
        print(f"✓ Built profiles for {len(user_profiles)} users")
        return user_profiles
    
    def create_interaction_matrix(self, interactions_df: pd.DataFrame, 
                                  users_df: pd.DataFrame, 
                                  products_df: pd.DataFrame) -> Tuple[np.ndarray, Dict, Dict]:
        """Create user-item interaction matrix for collaborative filtering"""
        print("Creating interaction matrix...")
        
        # Create mappings
        user_to_idx = {user_id: idx for idx, user_id in enumerate(users_df['user_id'])}
        item_to_idx = {item_id: idx for idx, item_id in enumerate(products_df['item_id'])}
        
        # Initialize matrix
        n_users = len(users_df)
        n_items = len(products_df)
        interaction_matrix = np.zeros((n_users, n_items))
        
        # Populate matrix with weighted interactions
        interaction_weights = {
            'view': 1.0,
            'click': 2.0,
            'add_to_cart': 3.0,
            'purchase': 5.0
        }
        
        for _, row in interactions_df.iterrows():
            user_idx = user_to_idx.get(row['user_id'])
            item_idx = item_to_idx.get(row['item_id'])
            
            if user_idx is not None and item_idx is not None:
                weight = interaction_weights.get(row['interaction_type'], 1.0)
                interaction_matrix[user_idx, item_idx] += weight
        
        print(f"✓ Interaction matrix shape: {interaction_matrix.shape}")
        print(f"  Sparsity: {1 - np.count_nonzero(interaction_matrix) / interaction_matrix.size:.4%}")
        
        return interaction_matrix, user_to_idx, item_to_idx
    
    def prepare_deep_learning_features(self, users_df: pd.DataFrame, 
                                       products_df: pd.DataFrame,
                                       interactions_df: pd.DataFrame,
                                       user_profiles: Dict,
                                       text_embeddings: np.ndarray,
                                       image_embeddings: np.ndarray) -> pd.DataFrame:
        """Prepare features for deep learning ranking model"""
        print("Preparing deep learning features...")
        
        # Create item mappings
        item_to_idx = {item_id: idx for idx, item_id in enumerate(products_df['item_id'])}
        
        # Encode categories
        category_encoded = self.encode_categories(products_df)
        item_to_category = {item_id: cat for item_id, cat in zip(products_df['item_id'], category_encoded)}
        
        # Prepare features for each interaction
        features_list = []
        
        for _, interaction in interactions_df.iterrows():
            user_id = interaction['user_id']
            item_id = interaction['item_id']
            
            if user_id not in user_profiles or item_id not in item_to_idx:
                continue
            
            user_profile = user_profiles[user_id]
            item_idx = item_to_idx[item_id]
            
            # User features
            user_age = users_df[users_df['user_id'] == user_id]['age'].values[0]
            user_gender = users_df[users_df['user_id'] == user_id]['gender'].values[0]
            
            # Item features
            item_price = products_df.iloc[item_idx]['price']
            item_category = item_to_category[item_id]
            
            # Interaction features
            timestamp = pd.to_datetime(interaction['timestamp'])
            hour_of_day = timestamp.hour
            day_of_week = timestamp.dayofweek
            
            # Target (implicit feedback)
            target = 1.0 if interaction['interaction_type'] in ['purchase', 'add_to_cart'] else 0.0
            
            feature_dict = {
                'user_id': user_id,
                'item_id': item_id,
                'user_age': user_age,
                'user_gender': 1 if user_gender == 'M' else (2 if user_gender == 'F' else 0),
                'user_num_interactions': user_profile['num_interactions'],
                'user_avg_price': user_profile['avg_price'],
                'item_price': item_price,
                'item_category': item_category,
                'hour_of_day': hour_of_day,
                'day_of_week': day_of_week,
                'rating': interaction['rating'],
                'target': target
            }
            
            features_list.append(feature_dict)
        
        features_df = pd.DataFrame(features_list)
        
        print(f"✓ Prepared {len(features_df)} feature samples")
        print(f"  Positive rate: {features_df['target'].mean():.2%}")
        
        return features_df
    
    def save_features(self, output_dir='data'):
        """Save feature engineering artifacts"""
        print(f"Saving feature engineering artifacts to {output_dir}...")
        
        os.makedirs(output_dir, exist_ok=True)
        
        if self.tfidf_vectorizer:
            with open(f'{output_dir}/tfidf_vectorizer.pkl', 'wb') as f:
                pickle.dump(self.tfidf_vectorizer, f)
        
        if self.category_encoder:
            with open(f'{output_dir}/category_encoder.pkl', 'wb') as f:
                pickle.dump(self.category_encoder, f)
        
        print("✓ Feature engineering artifacts saved")
    
    def load_features(self, input_dir='data'):
        """Load saved feature engineering artifacts"""
        print(f"Loading feature engineering artifacts from {input_dir}...")
        
        with open(f'{input_dir}/tfidf_vectorizer.pkl', 'rb') as f:
            self.tfidf_vectorizer = pickle.load(f)
        
        with open(f'{input_dir}/category_encoder.pkl', 'rb') as f:
            self.category_encoder = pickle.load(f)
        
        print("✓ Feature engineering artifacts loaded")


if __name__ == "__main__":
    # Test feature engineering
    fe = FeatureEngineering(embedding_dim=256)
    
    # Load data
    users_df, products_df, interactions_df, text_embeddings, image_embeddings = fe.load_data()
    
    # Build features
    tfidf_matrix = fe.build_tfidf_features(products_df)
    user_profiles = fe.build_user_profiles(users_df, interactions_df, text_embeddings, products_df)
    interaction_matrix, user_to_idx, item_to_idx = fe.create_interaction_matrix(
        interactions_df, users_df, products_df
    )
    
    # Save
    fe.save_features()
    
    print("\n✓ Feature engineering completed successfully!")
