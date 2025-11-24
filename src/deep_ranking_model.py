"""
Deep Learning Ranking Model
Implements Wide & Deep architecture for CTR prediction and ranking
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from typing import Dict, List, Tuple
import pickle
import os

# TensorFlow is optional - if not available, this module will be skipped
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, models, optimizers
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False
    print("Warning: TensorFlow not installed. Deep ranking model will be skipped.")
    print("Install with: pip install tensorflow")


class DeepRankingModel:
    """Wide & Deep Neural Network for ranking recommendations"""
    
    def __init__(self, embedding_dim=64, hidden_layers=[128, 64, 32], 
                 dropout=0.2, learning_rate=0.001):
        """
        Initialize ranking model
        
        Args:
            embedding_dim: Dimension for categorical embeddings
            hidden_layers: List of hidden layer sizes
            dropout: Dropout rate
            learning_rate: Learning rate
        """
        self.embedding_dim = embedding_dim
        self.hidden_layers = hidden_layers
        self.dropout = dropout
        self.learning_rate = learning_rate
        
        self.model = None
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
        self.n_users = 0
        self.n_items = 0
        self.n_categories = 0
        
    def prepare_data(self, features_df: pd.DataFrame, 
                     test_size=0.2) -> Tuple[Dict, Dict, np.ndarray, np.ndarray]:
        """
        Prepare data for training
        
        Args:
            features_df: DataFrame with features
            test_size: Test set proportion
            
        Returns:
            Train features, test features, train labels, test labels
        """
        print("Preparing data for deep learning model...")
        
        # Encode categorical features
        features_df['user_idx'] = self.user_encoder.fit_transform(features_df['user_id'])
        features_df['item_idx'] = self.item_encoder.fit_transform(features_df['item_id'])
        
        self.n_users = len(self.user_encoder.classes_)
        self.n_items = len(self.item_encoder.classes_)
        self.n_categories = features_df['item_category'].max() + 1
        
        # Separate features
        categorical_features = ['user_idx', 'item_idx', 'item_category', 
                               'user_gender', 'day_of_week', 'hour_of_day']
        
        continuous_features = ['user_age', 'user_num_interactions', 'user_avg_price',
                              'item_price', 'rating']
        
        # Scale continuous features
        features_df[continuous_features] = self.scaler.fit_transform(
            features_df[continuous_features]
        )
        
        # Prepare input dictionaries
        X = {}
        for feat in categorical_features:
            X[feat] = features_df[feat].values
        
        for feat in continuous_features:
            X[feat] = features_df[feat].values
        
        y = features_df['target'].values
        
        # Split data
        indices = np.arange(len(y))
        train_idx, test_idx = train_test_split(indices, test_size=test_size, 
                                                random_state=42, stratify=y)
        
        X_train = {key: val[train_idx] for key, val in X.items()}
        X_test = {key: val[test_idx] for key, val in X.items()}
        y_train = y[train_idx]
        y_test = y[test_idx]
        
        print(f"✓ Prepared data:")
        print(f"  Training samples: {len(y_train):,} (positive: {y_train.mean():.2%})")
        print(f"  Test samples: {len(y_test):,} (positive: {y_test.mean():.2%})")
        print(f"  Users: {self.n_users:,}, Items: {self.n_items:,}, Categories: {self.n_categories}")
        
        return X_train, X_test, y_train, y_test
    
    def build_model(self):
        """Build Wide & Deep architecture"""
        print("\nBuilding Wide & Deep model...")
        
        # Input layers
        user_input = layers.Input(shape=(1,), name='user_idx')
        item_input = layers.Input(shape=(1,), name='item_idx')
        category_input = layers.Input(shape=(1,), name='item_category')
        gender_input = layers.Input(shape=(1,), name='user_gender')
        dow_input = layers.Input(shape=(1,), name='day_of_week')
        hour_input = layers.Input(shape=(1,), name='hour_of_day')
        
        # Continuous features
        age_input = layers.Input(shape=(1,), name='user_age')
        interactions_input = layers.Input(shape=(1,), name='user_num_interactions')
        avg_price_input = layers.Input(shape=(1,), name='user_avg_price')
        price_input = layers.Input(shape=(1,), name='item_price')
        rating_input = layers.Input(shape=(1,), name='rating')
        
        # Embedding layers for categorical features
        user_embedding = layers.Embedding(
            self.n_users, self.embedding_dim, name='user_embedding'
        )(user_input)
        user_embedding = layers.Flatten()(user_embedding)
        
        item_embedding = layers.Embedding(
            self.n_items, self.embedding_dim, name='item_embedding'
        )(item_input)
        item_embedding = layers.Flatten()(item_embedding)
        
        category_embedding = layers.Embedding(
            self.n_categories, 16, name='category_embedding'
        )(category_input)
        category_embedding = layers.Flatten()(category_embedding)
        
        gender_embedding = layers.Embedding(3, 8, name='gender_embedding')(gender_input)
        gender_embedding = layers.Flatten()(gender_embedding)
        
        dow_embedding = layers.Embedding(7, 8, name='dow_embedding')(dow_input)
        dow_embedding = layers.Flatten()(dow_embedding)
        
        hour_embedding = layers.Embedding(24, 8, name='hour_embedding')(hour_input)
        hour_embedding = layers.Flatten()(hour_embedding)
        
        # Wide component (linear model)
        wide_features = layers.Concatenate()([
            age_input, interactions_input, avg_price_input, 
            price_input, rating_input
        ])
        
        # Deep component (neural network)
        deep_features = layers.Concatenate()([
            user_embedding, item_embedding, category_embedding,
            gender_embedding, dow_embedding, hour_embedding,
            age_input, interactions_input, avg_price_input, 
            price_input, rating_input
        ])
        
        # Deep layers
        deep = deep_features
        for units in self.hidden_layers:
            deep = layers.Dense(units, activation='relu')(deep)
            deep = layers.BatchNormalization()(deep)
            deep = layers.Dropout(self.dropout)(deep)
        
        # Combine wide and deep
        combined = layers.Concatenate()([wide_features, deep])
        
        # Output layer
        output = layers.Dense(1, activation='sigmoid', name='output')(combined)
        
        # Build model
        self.model = models.Model(
            inputs=[
                user_input, item_input, category_input, gender_input,
                dow_input, hour_input, age_input, interactions_input,
                avg_price_input, price_input, rating_input
            ],
            outputs=output
        )
        
        # Compile model
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=self.learning_rate),
            loss='binary_crossentropy',
            metrics=[
                'accuracy',
                tf.keras.metrics.AUC(name='auc'),
                tf.keras.metrics.Precision(name='precision'),
                tf.keras.metrics.Recall(name='recall')
            ]
        )
        
        print("✓ Model built successfully")
        print(f"  Total parameters: {self.model.count_params():,}")
        
    def train(self, X_train: Dict, y_train: np.ndarray,
              X_val: Dict = None, y_val: np.ndarray = None,
              batch_size=256, epochs=10, verbose=1):
        """
        Train the model
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            batch_size: Batch size
            epochs: Number of epochs
            verbose: Verbosity level
        """
        print("\nTraining model...")
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=3,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=2,
                min_lr=1e-6
            )
        ]
        
        # Train
        validation_data = (X_val, y_val) if X_val is not None else None
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=validation_data,
            batch_size=batch_size,
            epochs=epochs,
            callbacks=callbacks,
            verbose=verbose
        )
        
        print("✓ Training completed")
        
        return history
    
    def predict(self, X: Dict) -> np.ndarray:
        """
        Predict scores for given features
        
        Args:
            X: Feature dictionary
            
        Returns:
            Predicted scores
        """
        return self.model.predict(X, verbose=0).flatten()
    
    def rank_candidates(self, user_id: str, candidate_items: List[str],
                        user_features: Dict, item_features_df: pd.DataFrame) -> List[Tuple[str, float]]:
        """
        Rank candidate items for a user
        
        Args:
            user_id: User ID
            candidate_items: List of candidate item IDs
            user_features: User feature dictionary
            item_features_df: DataFrame with item features
            
        Returns:
            List of (item_id, score) tuples sorted by score
        """
        if len(candidate_items) == 0:
            return []
        
        # Prepare features for prediction
        n_candidates = len(candidate_items)
        
        # Encode user and items
        try:
            user_idx = self.user_encoder.transform([user_id])[0]
        except:
            user_idx = 0  # Unknown user
        
        item_indices = []
        valid_items = []
        for item_id in candidate_items:
            try:
                item_idx = self.item_encoder.transform([item_id])[0]
                item_indices.append(item_idx)
                valid_items.append(item_id)
            except:
                continue  # Skip unknown items
        
        if len(valid_items) == 0:
            return []
        
        n_candidates = len(valid_items)
        
        # Build feature dictionary
        X = {
            'user_idx': np.array([user_idx] * n_candidates),
            'item_idx': np.array(item_indices),
            'item_category': np.zeros(n_candidates),  # Fill from item_features_df
            'user_gender': np.array([user_features.get('gender', 0)] * n_candidates),
            'day_of_week': np.array([0] * n_candidates),  # Current day
            'hour_of_day': np.array([12] * n_candidates),  # Default hour
            'user_age': np.array([user_features.get('age', 35)] * n_candidates),
            'user_num_interactions': np.array([user_features.get('num_interactions', 0)] * n_candidates),
            'user_avg_price': np.array([user_features.get('avg_price', 0)] * n_candidates),
            'item_price': np.zeros(n_candidates),  # Fill from item_features_df
            'rating': np.array([3.0] * n_candidates)  # Default rating
        }
        
        # Fill item-specific features
        for i, item_id in enumerate(valid_items):
            item_data = item_features_df[item_features_df['item_id'] == item_id]
            if len(item_data) > 0:
                X['item_category'][i] = item_data.iloc[0].get('item_category', 0)
                X['item_price'][i] = item_data.iloc[0].get('item_price', 0)
        
        # Scale continuous features
        continuous_features = ['user_age', 'user_num_interactions', 'user_avg_price',
                              'item_price', 'rating']
        for feat in continuous_features:
            X[feat] = X[feat].reshape(-1, 1)
            X[feat] = self.scaler.transform(X[feat]).flatten()
        
        # Predict scores
        scores = self.predict(X)
        
        # Sort by score
        ranked_items = sorted(zip(valid_items, scores), key=lambda x: x[1], reverse=True)
        
        return ranked_items
    
    def save_model(self, filepath='models/ranking_model'):
        """Save the trained model"""
        print(f"Saving model to {filepath}...")
        
        os.makedirs(filepath, exist_ok=True)
        
        # Save Keras model
        self.model.save(f'{filepath}/model.h5')
        
        # Save encoders and scalers
        model_data = {
            'user_encoder': self.user_encoder,
            'item_encoder': self.item_encoder,
            'scaler': self.scaler,
            'n_users': self.n_users,
            'n_items': self.n_items,
            'n_categories': self.n_categories,
            'embedding_dim': self.embedding_dim,
            'hidden_layers': self.hidden_layers,
            'dropout': self.dropout,
            'learning_rate': self.learning_rate
        }
        
        with open(f'{filepath}/model_data.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath='models/ranking_model'):
        """Load a trained model"""
        print(f"Loading model from {filepath}...")
        
        # Load Keras model
        self.model = keras.models.load_model(f'{filepath}/model.h5')
        
        # Load encoders and scalers
        with open(f'{filepath}/model_data.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        self.user_encoder = model_data['user_encoder']
        self.item_encoder = model_data['item_encoder']
        self.scaler = model_data['scaler']
        self.n_users = model_data['n_users']
        self.n_items = model_data['n_items']
        self.n_categories = model_data['n_categories']
        self.embedding_dim = model_data['embedding_dim']
        self.hidden_layers = model_data['hidden_layers']
        self.dropout = model_data['dropout']
        self.learning_rate = model_data['learning_rate']
        
        print(f"✓ Model loaded from {filepath}")


if __name__ == "__main__":
    # Test deep ranking model
    from feature_engineering import FeatureEngineering
    
    # Load and prepare data
    fe = FeatureEngineering()
    users_df, products_df, interactions_df, text_embeddings, image_embeddings = fe.load_data()
    
    # Build user profiles
    user_profiles = fe.build_user_profiles(users_df, interactions_df, text_embeddings, products_df)
    
    # Prepare features
    features_df = fe.prepare_deep_learning_features(
        users_df, products_df, interactions_df, user_profiles,
        text_embeddings, image_embeddings
    )
    
    # Build and train model
    ranking_model = DeepRankingModel(embedding_dim=64, hidden_layers=[128, 64, 32])
    X_train, X_test, y_train, y_test = ranking_model.prepare_data(features_df)
    
    ranking_model.build_model()
    history = ranking_model.train(X_train, y_train, X_test, y_test, epochs=5)
    
    # Evaluate
    test_loss, test_acc, test_auc, test_precision, test_recall = ranking_model.model.evaluate(
        X_test, y_test, verbose=0
    )
    
    print("\n" + "="*60)
    print("TEST SET PERFORMANCE")
    print("="*60)
    print(f"Loss: {test_loss:.4f}")
    print(f"Accuracy: {test_acc:.4f}")
    print(f"AUC: {test_auc:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall: {test_recall:.4f}")
    
    # Save model
    ranking_model.save_model()
    
    print("\n✓ Deep ranking model test completed!")
