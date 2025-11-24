"""
Synthetic Data Generator for Hybrid Recommender System
Generates realistic e-commerce data: users, products, and interactions
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
from typing import Tuple
import os


class SyntheticDataGenerator:
    """Generate synthetic e-commerce data for recommender system"""
    
    def __init__(self, num_users=10000, num_products=2000, num_interactions=100000, 
                 embedding_dim=256, seed=42):
        self.num_users = num_users
        self.num_products = num_products
        self.num_interactions = num_interactions
        self.embedding_dim = embedding_dim
        np.random.seed(seed)
        random.seed(seed)
        
    def generate_users(self) -> pd.DataFrame:
        """Generate synthetic users table"""
        print(f"Generating {self.num_users} users...")
        
        cities = ['NYC', 'LA', 'CHI', 'HOU', 'PHX', 'PHI', 'SA', 'SD', 'DAL', 'SJ',
                  'AUS', 'JAX', 'SF', 'COL', 'IND', 'MIA', 'SEA', 'DEN', 'BOS', 'DET']
        
        # Generate signup dates over the last 2 years
        end_date = datetime.now()
        start_date = end_date - timedelta(days=730)
        
        users_data = {
            'user_id': [f'U{i:06d}' for i in range(self.num_users)],
            'age': np.random.randint(18, 66, self.num_users),
            'gender': np.random.choice(['M', 'F', 'Other'], self.num_users, p=[0.48, 0.48, 0.04]),
            'location': np.random.choice(cities, self.num_users),
            'signup_date': [start_date + timedelta(days=random.randint(0, 730)) 
                           for _ in range(self.num_users)]
        }
        
        users_df = pd.DataFrame(users_data)
        print(f"✓ Generated {len(users_df)} users")
        return users_df
    
    def generate_products(self) -> pd.DataFrame:
        """Generate synthetic products table with embeddings"""
        print(f"Generating {self.num_products} products...")
        
        categories = ['Electronics', 'Fashion', 'Sports', 'Books', 'Home', 'Beauty', 
                     'Toys', 'Food', 'Automotive', 'Health']
        
        # Product descriptions templates
        descriptions = [
            "High quality {category} product with premium features",
            "Best selling {category} item for everyday use",
            "Professional grade {category} equipment",
            "Affordable {category} solution for modern lifestyle",
            "Innovative {category} product with advanced technology",
            "Eco-friendly {category} item made with sustainable materials",
            "Luxury {category} product designed for comfort",
            "Popular {category} choice with excellent reviews"
        ]
        
        products_data = {
            'item_id': [f'P{i:06d}' for i in range(self.num_products)],
            'category': np.random.choice(categories, self.num_products),
            'price': np.round(np.random.lognormal(3.5, 1.0, self.num_products), 2).clip(5, 500),
            'description': [random.choice(descriptions).format(category=cat) 
                          for cat in np.random.choice(categories, self.num_products)]
        }
        
        products_df = pd.DataFrame(products_data)
        
        # Generate synthetic embeddings for text and images
        print("Generating text and image embeddings...")
        text_embeddings = np.random.randn(self.num_products, self.embedding_dim).astype(np.float32)
        image_embeddings = np.random.randn(self.num_products, self.embedding_dim).astype(np.float32)
        
        # Normalize embeddings
        text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
        image_embeddings = image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
        
        # Add category-specific patterns to embeddings
        for idx, cat in enumerate(categories):
            cat_mask = products_df['category'] == cat
            if cat_mask.sum() > 0:
                # Add category signal to embeddings
                category_signal = np.random.randn(self.embedding_dim) * 0.3
                text_embeddings[cat_mask] += category_signal
                image_embeddings[cat_mask] += category_signal
        
        # Re-normalize
        text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
        image_embeddings = image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
        
        # Store embeddings as strings for CSV (will be saved separately as numpy arrays)
        products_df['text_embedding'] = [','.join(map(str, emb)) for emb in text_embeddings]
        products_df['image_embedding'] = [','.join(map(str, emb)) for emb in image_embeddings]
        
        print(f"✓ Generated {len(products_df)} products with embeddings")
        return products_df, text_embeddings, image_embeddings
    
    def generate_interactions(self, users_df: pd.DataFrame, 
                             products_df: pd.DataFrame) -> pd.DataFrame:
        """Generate realistic user-product interactions"""
        print(f"Generating {self.num_interactions} interactions...")
        
        interaction_types = ['view', 'click', 'add_to_cart', 'purchase']
        type_weights = [0.60, 0.25, 0.10, 0.05]  # Realistic funnel
        
        # Create user preferences (some users prefer certain categories)
        categories = products_df['category'].unique()
        user_category_prefs = {}
        
        for user_id in users_df['user_id'].values[:1000]:  # Create preferences for subset
            preferred_cats = np.random.choice(categories, size=np.random.randint(1, 4), replace=False)
            user_category_prefs[user_id] = preferred_cats
        
        interactions_list = []
        
        # Generate interactions with realistic patterns
        for _ in range(self.num_interactions):
            user_id = random.choice(users_df['user_id'].values)
            
            # If user has preferences, bias towards those categories
            if user_id in user_category_prefs and random.random() < 0.7:
                preferred_cat = random.choice(user_category_prefs[user_id])
                item_id = random.choice(
                    products_df[products_df['category'] == preferred_cat]['item_id'].values
                )
            else:
                item_id = random.choice(products_df['item_id'].values)
            
            interaction_type = random.choices(interaction_types, weights=type_weights)[0]
            
            # Generate timestamp (last 90 days)
            days_ago = np.random.exponential(15)  # More recent interactions more likely
            days_ago = min(days_ago, 90)
            timestamp = datetime.now() - timedelta(days=days_ago, 
                                                   hours=random.randint(0, 23),
                                                   minutes=random.randint(0, 59))
            
            # Rating based on interaction type
            if interaction_type == 'view':
                rating = random.choices([1, 2, 3], weights=[0.2, 0.5, 0.3])[0]
            elif interaction_type == 'click':
                rating = random.choices([2, 3, 4], weights=[0.2, 0.5, 0.3])[0]
            elif interaction_type == 'add_to_cart':
                rating = random.choices([3, 4, 5], weights=[0.2, 0.5, 0.3])[0]
            else:  # purchase
                rating = random.choices([4, 5], weights=[0.3, 0.7])[0]
            
            interactions_list.append({
                'user_id': user_id,
                'item_id': item_id,
                'interaction_type': interaction_type,
                'timestamp': timestamp,
                'rating': rating
            })
        
        interactions_df = pd.DataFrame(interactions_list)
        interactions_df = interactions_df.sort_values('timestamp').reset_index(drop=True)
        
        print(f"✓ Generated {len(interactions_df)} interactions")
        print(f"  Interaction distribution:")
        print(interactions_df['interaction_type'].value_counts())
        
        return interactions_df
    
    def generate_all(self, output_dir='data') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generate all synthetic data and save to files"""
        print("\n" + "="*60)
        print("SYNTHETIC DATA GENERATION FOR HYBRID RECOMMENDER SYSTEM")
        print("="*60 + "\n")
        
        os.makedirs(output_dir, exist_ok=True)
        
        # Generate data
        users_df = self.generate_users()
        products_df, text_embeddings, image_embeddings = self.generate_products()
        interactions_df = self.generate_interactions(users_df, products_df)
        
        # Save to CSV
        print(f"\nSaving data to {output_dir}...")
        users_df.to_csv(f'{output_dir}/users.csv', index=False)
        
        # Save products without embeddings for CSV readability
        products_light = products_df[['item_id', 'category', 'price', 'description']].copy()
        products_light.to_csv(f'{output_dir}/products.csv', index=False)
        
        interactions_df.to_csv(f'{output_dir}/interactions.csv', index=False)
        
        # Save embeddings separately as numpy arrays
        np.save(f'{output_dir}/text_embeddings.npy', text_embeddings)
        np.save(f'{output_dir}/image_embeddings.npy', image_embeddings)
        
        print("\n✓ All data saved successfully!")
        print(f"  - {output_dir}/users.csv")
        print(f"  - {output_dir}/products.csv")
        print(f"  - {output_dir}/interactions.csv")
        print(f"  - {output_dir}/text_embeddings.npy")
        print(f"  - {output_dir}/image_embeddings.npy")
        
        # Print statistics
        print("\n" + "="*60)
        print("DATA STATISTICS")
        print("="*60)
        print(f"Users: {len(users_df):,}")
        print(f"Products: {len(products_df):,}")
        print(f"Interactions: {len(interactions_df):,}")
        print(f"Sparsity: {1 - len(interactions_df)/(len(users_df)*len(products_df)):.4%}")
        print(f"Avg interactions per user: {len(interactions_df)/len(users_df):.2f}")
        print(f"Avg interactions per item: {len(interactions_df)/len(products_df):.2f}")
        
        return users_df, products_df, interactions_df


if __name__ == "__main__":
    # Generate synthetic data
    generator = SyntheticDataGenerator(
        num_users=10000,
        num_products=2000,
        num_interactions=100000,
        embedding_dim=256,
        seed=42
    )
    
    users, products, interactions = generator.generate_all()
