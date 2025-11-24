"""
Visualization script for Hybrid Recommender System results
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)
plt.rcParams['font.size'] = 10

def load_data():
    """Load all necessary data"""
    # Load evaluation results
    with open('results/evaluation_results.json', 'r') as f:
        results = json.load(f)
    
    # Load datasets
    users_df = pd.read_csv('data/users.csv')
    products_df = pd.read_csv('data/products.csv')
    interactions_df = pd.read_csv('data/interactions.csv')
    
    return results, users_df, products_df, interactions_df

def plot_evaluation_metrics(results):
    """Plot evaluation metrics comparison"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Hybrid Recommender System - Evaluation Metrics', fontsize=16, fontweight='bold')
    
    # Extract metrics for different k values
    k_values = [5, 10, 20]
    metrics = ['precision', 'recall', 'ndcg', 'hit_rate']
    metric_names = ['Precision', 'Recall', 'NDCG', 'Hit Rate']
    
    for idx, (metric, metric_name) in enumerate(zip(metrics, metric_names)):
        ax = axes[idx // 2, idx % 2]
        values = [results[f'{metric}@{k}'] for k in k_values]
        
        bars = ax.bar([f'@{k}' for k in k_values], values, 
                     color=['#3498db', '#2ecc71', '#e74c3c'])
        ax.set_title(f'{metric_name} at Different K', fontweight='bold')
        ax.set_ylabel(metric_name)
        ax.set_xlabel('Top-K')
        ax.set_ylim(0, max(values) * 1.2)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/evaluation_metrics.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/evaluation_metrics.png")
    plt.show()

def plot_overall_metrics(results):
    """Plot overall system metrics"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Overall System Performance', fontsize=16, fontweight='bold')
    
    # Coverage and Diversity
    ax1 = axes[0]
    metrics_1 = ['Coverage', 'Diversity', 'MAP']
    values_1 = [results['coverage'], results['diversity'], results['map']]
    colors_1 = ['#9b59b6', '#1abc9c', '#f39c12']
    
    bars1 = ax1.bar(metrics_1, values_1, color=colors_1, alpha=0.8)
    ax1.set_title('System Quality Metrics', fontweight='bold')
    ax1.set_ylabel('Score')
    ax1.set_ylim(0, 1)
    
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}',
               ha='center', va='bottom', fontweight='bold')
    
    # Novelty (separate scale)
    ax2 = axes[1]
    novelty = results['novelty']
    bars2 = ax2.bar(['Novelty'], [novelty], color='#e67e22', alpha=0.8)
    ax2.set_title('Recommendation Novelty', fontweight='bold')
    ax2.set_ylabel('Novelty Score')
    
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
               f'{height:.4f}',
               ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/overall_metrics.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/overall_metrics.png")
    plt.show()

def plot_data_statistics(users_df, products_df, interactions_df):
    """Plot data distribution statistics"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    fig.suptitle('Data Distribution Analysis', fontsize=16, fontweight='bold')
    
    # 1. User Age Distribution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.hist(users_df['age'], bins=30, color='#3498db', alpha=0.7, edgecolor='black')
    ax1.set_title('User Age Distribution', fontweight='bold')
    ax1.set_xlabel('Age')
    ax1.set_ylabel('Count')
    
    # 2. User Gender Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    gender_counts = users_df['gender'].value_counts()
    ax2.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
           colors=['#3498db', '#e74c3c'], startangle=90)
    ax2.set_title('Gender Distribution', fontweight='bold')
    
    # 3. User Location Distribution (Top 10)
    ax3 = fig.add_subplot(gs[0, 2])
    location_counts = users_df['location'].value_counts().head(10)
    ax3.barh(location_counts.index, location_counts.values, color='#2ecc71')
    ax3.set_title('Top 10 User Locations', fontweight='bold')
    ax3.set_xlabel('Count')
    
    # 4. Product Price Distribution
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(products_df['price'], bins=50, color='#9b59b6', alpha=0.7, edgecolor='black')
    ax4.set_title('Product Price Distribution', fontweight='bold')
    ax4.set_xlabel('Price ($)')
    ax4.set_ylabel('Count')
    
    # 5. Product Category Distribution
    ax5 = fig.add_subplot(gs[1, 1])
    category_counts = products_df['category'].value_counts()
    ax5.bar(category_counts.index, category_counts.values, color='#f39c12')
    ax5.set_title('Product Category Distribution', fontweight='bold')
    ax5.set_xlabel('Category')
    ax5.set_ylabel('Count')
    ax5.tick_params(axis='x', rotation=45)
    
    # 6. Interaction Type Distribution
    ax6 = fig.add_subplot(gs[1, 2])
    interaction_counts = interactions_df['interaction_type'].value_counts()
    colors = ['#1abc9c', '#3498db', '#f39c12', '#e74c3c']
    ax6.pie(interaction_counts.values, labels=interaction_counts.index, autopct='%1.1f%%',
           colors=colors, startangle=90)
    ax6.set_title('Interaction Type Distribution', fontweight='bold')
    
    # 7. Interactions per User
    ax7 = fig.add_subplot(gs[2, 0])
    user_interactions = interactions_df.groupby('user_id').size()
    ax7.hist(user_interactions, bins=50, color='#e67e22', alpha=0.7, edgecolor='black')
    ax7.set_title('Interactions per User', fontweight='bold')
    ax7.set_xlabel('Number of Interactions')
    ax7.set_ylabel('Number of Users')
    
    # 8. Interactions per Product
    ax8 = fig.add_subplot(gs[2, 1])
    product_interactions = interactions_df.groupby('item_id').size()
    ax8.hist(product_interactions, bins=50, color='#16a085', alpha=0.7, edgecolor='black')
    ax8.set_title('Interactions per Product', fontweight='bold')
    ax8.set_xlabel('Number of Interactions')
    ax8.set_ylabel('Number of Products')
    
    # 9. Interaction Timeline
    ax9 = fig.add_subplot(gs[2, 2])
    interactions_df['timestamp'] = pd.to_datetime(interactions_df['timestamp'])
    interactions_by_date = interactions_df.groupby(interactions_df['timestamp'].dt.date).size()
    ax9.plot(interactions_by_date.index, interactions_by_date.values, 
            color='#c0392b', linewidth=2)
    ax9.set_title('Interactions Over Time', fontweight='bold')
    ax9.set_xlabel('Date')
    ax9.set_ylabel('Number of Interactions')
    ax9.tick_params(axis='x', rotation=45)
    
    plt.savefig('results/data_distribution.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/data_distribution.png")
    plt.show()

def plot_performance_heatmap(results):
    """Create a heatmap of metrics across different K values"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    k_values = [5, 10, 20]
    metrics = ['precision', 'recall', 'ndcg', 'hit_rate']
    metric_names = ['Precision', 'Recall', 'NDCG', 'Hit Rate']
    
    # Create matrix
    data = []
    for metric in metrics:
        row = [results[f'{metric}@{k}'] for k in k_values]
        data.append(row)
    
    # Plot heatmap
    sns.heatmap(data, annot=True, fmt='.4f', cmap='YlGnBu', 
               xticklabels=[f'@{k}' for k in k_values],
               yticklabels=metric_names,
               cbar_kws={'label': 'Score'},
               linewidths=2, linecolor='white',
               ax=ax)
    
    ax.set_title('Performance Metrics Heatmap', fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Top-K Recommendations', fontweight='bold')
    ax.set_ylabel('Metric', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/performance_heatmap.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/performance_heatmap.png")
    plt.show()

def plot_category_popularity(products_df, interactions_df):
    """Analyze and plot category popularity"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Product Category Analysis', fontsize=16, fontweight='bold')
    
    # Merge to get category info
    category_interactions = interactions_df.merge(
        products_df[['item_id', 'category']], 
        on='item_id'
    )
    
    # 1. Interactions by Category
    ax1 = axes[0]
    category_counts = category_interactions['category'].value_counts()
    colors = plt.cm.Set3(range(len(category_counts)))
    bars = ax1.bar(category_counts.index, category_counts.values, color=colors)
    ax1.set_title('Total Interactions by Category', fontweight='bold')
    ax1.set_xlabel('Category')
    ax1.set_ylabel('Number of Interactions')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
               f'{int(height)}',
               ha='center', va='bottom', fontsize=9)
    
    # 2. Average Price by Category
    ax2 = axes[1]
    category_prices = products_df.groupby('category')['price'].mean().sort_values(ascending=False)
    bars2 = ax2.barh(category_prices.index, category_prices.values, 
                    color=plt.cm.Spectral(np.linspace(0, 1, len(category_prices))))
    ax2.set_title('Average Price by Category', fontweight='bold')
    ax2.set_xlabel('Average Price ($)')
    
    # Add value labels
    for bar in bars2:
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2.,
               f'${width:.2f}',
               ha='left', va='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('results/category_analysis.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/category_analysis.png")
    plt.show()

def create_summary_dashboard(results):
    """Create a comprehensive summary dashboard"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)
    fig.suptitle('Hybrid Recommender System - Performance Dashboard', 
                fontsize=18, fontweight='bold')
    
    # Define colors
    color_primary = '#3498db'
    color_success = '#2ecc71'
    color_warning = '#f39c12'
    color_danger = '#e74c3c'
    
    # 1. Key Metrics Cards (Top Row)
    metrics_data = [
        ('Precision@10', results['precision@10'], color_primary),
        ('Recall@10', results['recall@10'], color_success),
        ('NDCG@10', results['ndcg@10'], color_warning)
    ]
    
    for idx, (name, value, color) in enumerate(metrics_data):
        ax = fig.add_subplot(gs[0, idx])
        ax.text(0.5, 0.6, f'{value:.4f}', 
               ha='center', va='center', fontsize=40, fontweight='bold', color=color)
        ax.text(0.5, 0.2, name, 
               ha='center', va='center', fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        ax.add_patch(plt.Rectangle((0.05, 0.05), 0.9, 0.9, 
                                   fill=False, edgecolor=color, linewidth=3))
    
    # 2. Metrics Comparison (Middle Left)
    ax4 = fig.add_subplot(gs[1, :2])
    k_values = [5, 10, 20]
    metrics = ['precision', 'recall', 'ndcg']
    metric_names = ['Precision', 'Recall', 'NDCG']
    
    x = np.arange(len(k_values))
    width = 0.25
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        values = [results[f'{metric}@{k}'] for k in k_values]
        ax4.bar(x + idx*width, values, width, label=name, alpha=0.8)
    
    ax4.set_xlabel('Top-K', fontweight='bold')
    ax4.set_ylabel('Score', fontweight='bold')
    ax4.set_title('Metrics Comparison Across K Values', fontweight='bold')
    ax4.set_xticks(x + width)
    ax4.set_xticklabels([f'@{k}' for k in k_values])
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)
    
    # 3. System Quality (Middle Right)
    ax5 = fig.add_subplot(gs[1, 2])
    quality_metrics = ['Coverage', 'Diversity', 'MAP']
    quality_values = [results['coverage'], results['diversity'], results['map']]
    colors_quality = ['#9b59b6', '#1abc9c', '#f39c12']
    
    wedges, texts, autotexts = ax5.pie(quality_values, labels=quality_metrics, 
                                        autopct='%1.2f%%', colors=colors_quality,
                                        startangle=90)
    ax5.set_title('System Quality Distribution', fontweight='bold')
    
    # 4. Performance Trend (Bottom Left)
    ax6 = fig.add_subplot(gs[2, :2])
    metrics_for_trend = ['precision@5', 'precision@10', 'precision@20',
                        'recall@5', 'recall@10', 'recall@20']
    values_trend = [results[m] for m in metrics_for_trend]
    
    ax6.plot(['P@5', 'P@10', 'P@20', 'R@5', 'R@10', 'R@20'], 
            values_trend, marker='o', linewidth=2, markersize=8, color=color_primary)
    ax6.set_title('Performance Trend', fontweight='bold')
    ax6.set_ylabel('Score', fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.set_ylim(0, max(values_trend) * 1.2)
    
    # 5. Hit Rate Progress (Bottom Right)
    ax7 = fig.add_subplot(gs[2, 2])
    hit_rates = [results['hit_rate@5'], results['hit_rate@10'], results['hit_rate@20']]
    bars = ax7.barh(['@5', '@10', '@20'], hit_rates, 
                   color=[color_success, color_primary, color_danger])
    ax7.set_title('Hit Rate Progress', fontweight='bold')
    ax7.set_xlabel('Hit Rate', fontweight='bold')
    
    for bar in bars:
        width = bar.get_width()
        ax7.text(width, bar.get_y() + bar.get_height()/2.,
               f'{width:.4f}',
               ha='left', va='center', fontweight='bold')
    
    plt.savefig('results/performance_dashboard.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: results/performance_dashboard.png")
    plt.show()

def main():
    """Main function to generate all visualizations"""
    print("\n" + "="*80)
    print(" HYBRID RECOMMENDER SYSTEM - VISUALIZATION")
    print("="*80 + "\n")
    
    # Load data
    print("Loading data...")
    results, users_df, products_df, interactions_df = load_data()
    print("✓ Data loaded successfully\n")
    
    # Create visualizations
    print("Generating visualizations...\n")
    
    print("1. Creating evaluation metrics plot...")
    plot_evaluation_metrics(results)
    
    print("\n2. Creating overall metrics plot...")
    plot_overall_metrics(results)
    
    print("\n3. Creating data distribution analysis...")
    plot_data_statistics(users_df, products_df, interactions_df)
    
    print("\n4. Creating performance heatmap...")
    plot_performance_heatmap(results)
    
    print("\n5. Creating category analysis...")
    plot_category_popularity(products_df, interactions_df)
    
    print("\n6. Creating performance dashboard...")
    create_summary_dashboard(results)
    
    print("\n" + "="*80)
    print(" ALL VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("="*80)
    print("\nVisualization files saved in 'results/' directory:")
    print("  - evaluation_metrics.png")
    print("  - overall_metrics.png")
    print("  - data_distribution.png")
    print("  - performance_heatmap.png")
    print("  - category_analysis.png")
    print("  - performance_dashboard.png")
    print("\n")

if __name__ == "__main__":
    main()
