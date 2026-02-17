import pandas as pd
import numpy as np
import pickle
import json
import os
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, confusion_matrix, 
                            roc_curve, classification_report)

# Set style for better graphs
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 11

# Create directories
os.makedirs('models', exist_ok=True)
os.makedirs('static/images', exist_ok=True)

print("=" * 80)
print("SPAMBOT DETECTION - REALISTIC MODEL TRAINING")
print("=" * 80)

# Load dataset
print("\n[1/6] Loading dataset...")
try:
    df = pd.read_csv('datasets/spambot_dataset.csv')
    print(f"✓ Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")
except FileNotFoundError:
    print("✗ ERROR: Dataset not found!")
    print("  Please run: python generate_realistic_hard_dataset.py")
    exit(1)

print(f"  Genuine users: {len(df[df['is_bot'] == 0])} ({len(df[df['is_bot'] == 0])/len(df)*100:.1f}%)")
print(f"  Spambots: {len(df[df['is_bot'] == 1])} ({len(df[df['is_bot'] == 1])/len(df)*100:.1f}%)")

# Prepare features
X = df.drop('is_bot', axis=1)
y = df['is_bot']
feature_names = X.columns.tolist()

# Split data
print("\n[2/6] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"✓ Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(df)*100:.0f}%)")
print(f"✓ Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(df)*100:.0f}%)")

# Scale features
print("\n[3/6] Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Features normalized using StandardScaler")

# Define models
print("\n[4/6] Training models...")
print("-" * 80)

models = {
    'Random Forest': RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=7,
        min_samples_split=10,
        min_samples_leaf=4,
        subsample=0.8,
        random_state=42
    ),
    'Decision Tree': DecisionTreeClassifier(
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=4,
        random_state=42
    ),
    'Logistic Regression': LogisticRegression(
        max_iter=2000,
        C=0.5,
        random_state=42,
        n_jobs=-1
    )
}

results = {}
best_model = None
best_f1 = 0
best_model_name = ""

for i, (name, model) in enumerate(models.items(), 1):
    print(f"\n[{i}/4] {name}")
    print("  Training...", end=" ")
    
    # Train
    model.fit(X_train_scaled, y_train)
    print("Done")
    
    # Predict
    print("  Predicting...", end=" ")
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    print("Done")
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    cm = confusion_matrix(y_test, y_pred)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='f1')
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'cv_scores': cv_scores,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std(),
        'confusion_matrix': cm,
        'y_pred_proba': y_pred_proba,
        'y_pred': y_pred
    }
    
    # Print results
    print(f"  Results:")
    print(f"    Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"    Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"    Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"    F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"    ROC-AUC:   {roc_auc:.4f} ({roc_auc*100:.2f}%)")
    print(f"    CV F1:     {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    
    # Track best
    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name

print("\n" + "=" * 80)
print(f"BEST MODEL: {best_model_name} (F1-Score: {best_f1:.4f})")
print("=" * 80)

# Save models
print("\n[5/6] Saving models...")
with open('models/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("✓ Best model saved: models/best_model.pkl")

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved: models/scaler.pkl")

# Save metadata
metadata = {
    'best_model_name': best_model_name,
    'feature_names': feature_names,
    'metrics': {
        'accuracy': results[best_model_name]['accuracy'],
        'precision': results[best_model_name]['precision'],
        'recall': results[best_model_name]['recall'],
        'f1_score': results[best_model_name]['f1_score'],
        'roc_auc': results[best_model_name]['roc_auc']
    },
    'all_models': {
        name: {
            'accuracy': res['accuracy'],
            'precision': res['precision'],
            'recall': res['recall'],
            'f1_score': res['f1_score'],
            'roc_auc': res['roc_auc']
        } for name, res in results.items()
    }
}

with open('models/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=4)
print("✓ Metadata saved: models/model_metadata.json")

# Generate improved visualizations
print("\n[6/6] Generating visualizations...")

# Set color palette
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

# 1. ROC Curves with IMPROVED DESIGN
print("  Creating ROC curves...", end=" ")
fig, ax = plt.subplots(figsize=(12, 9))

for (name, res), color in zip(results.items(), colors):
    fpr, tpr, _ = roc_curve(y_test, res['y_pred_proba'])
    auc = res['roc_auc']
    ax.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})', 
            linewidth=3, color=color, alpha=0.8)

# Random baseline
ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier (AUC = 0.500)', 
        linewidth=2, alpha=0.6)

ax.set_xlabel('False Positive Rate', fontsize=14, fontweight='bold')
ax.set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
ax.set_title('ROC Curves - Spambot Detection Models', fontsize=16, fontweight='bold', pad=20)
ax.legend(loc='lower right', fontsize=12, framealpha=0.95)
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])

plt.tight_layout()
plt.savefig('static/images/roc_curves.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("Done")

# 2. Model Comparison Bar Chart - IMPROVED
print("  Creating model comparison...", end=" ")
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Metrics comparison
metrics_data = {
    'Accuracy': [res['accuracy'] for res in results.values()],
    'Precision': [res['precision'] for res in results.values()],
    'Recall': [res['recall'] for res in results.values()],
    'F1-Score': [res['f1_score'] for res in results.values()],
    'ROC-AUC': [res['roc_auc'] for res in results.values()]
}

x = np.arange(len(results))
width = 0.15

for i, (metric, values) in enumerate(metrics_data.items()):
    offset = (i - 2) * width
    axes[0].bar(x + offset, values, width, label=metric, alpha=0.8)

axes[0].set_xlabel('Model', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Score', fontsize=12, fontweight='bold')
axes[0].set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
axes[0].set_xticks(x)
axes[0].set_xticklabels(results.keys(), rotation=15, ha='right')
axes[0].legend(fontsize=10, loc='lower right')
axes[0].set_ylim([0, 1.1])
axes[0].grid(axis='y', alpha=0.3)

# F1-Score focused comparison
f1_scores = [res['f1_score'] for res in results.values()]
bars = axes[1].barh(list(results.keys()), f1_scores, color=colors, alpha=0.8)
axes[1].set_xlabel('F1-Score', fontsize=12, fontweight='bold')
axes[1].set_title('F1-Score Comparison (Primary Metric)', fontsize=14, fontweight='bold')
axes[1].set_xlim([0, 1])
axes[1].grid(axis='x', alpha=0.3)

# Add value labels
for i, (bar, score) in enumerate(zip(bars, f1_scores)):
    axes[1].text(score + 0.02, i, f'{score:.4f}', va='center', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('static/images/model_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("Done")

# 3. Confusion Matrix for Best Model - IMPROVED
print("  Creating confusion matrix...", end=" ")
fig, ax = plt.subplots(figsize=(10, 8))

cm = results[best_model_name]['confusion_matrix']
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Genuine User', 'Spambot'],
            yticklabels=['Genuine User', 'Spambot'],
            ax=ax, annot_kws={'size': 16, 'weight': 'bold'})

ax.set_xlabel('Predicted Label', fontsize=14, fontweight='bold')
ax.set_ylabel('True Label', fontsize=14, fontweight='bold')
ax.set_title(f'Confusion Matrix - {best_model_name}', fontsize=16, fontweight='bold', pad=20)

# Add accuracy text
total = cm.sum()
accuracy = (cm[0,0] + cm[1,1]) / total
ax.text(0.5, -0.15, f'Overall Accuracy: {accuracy:.2%}', 
        ha='center', transform=ax.transAxes, fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('static/images/confusion_matrix.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("Done")

# 4. Feature Importance - IMPROVED
if best_model_name in ['Random Forest', 'Gradient Boosting', 'Decision Tree']:
    print("  Creating feature importance...", end=" ")
    fig, ax = plt.subplots(figsize=(12, 10))
    
    importances = best_model.feature_importances_
    indices = np.argsort(importances)[::-1][:20]  # Top 20
    
    # Create color gradient
    colors_gradient = plt.cm.viridis(np.linspace(0.3, 0.9, len(indices)))
    
    ax.barh(range(len(indices)), importances[indices], color=colors_gradient, alpha=0.8)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices], fontsize=11)
    ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
    ax.set_title(f'Top 20 Most Important Features - {best_model_name}', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('static/images/feature_importance.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print("Done")

# 5. Cross-Validation Scores - NEW
print("  Creating CV scores visualization...", end=" ")
fig, ax = plt.subplots(figsize=(12, 6))

cv_means = [res['cv_mean'] for res in results.values()]
cv_stds = [res['cv_std'] for res in results.values()]

x_pos = np.arange(len(results))
bars = ax.bar(x_pos, cv_means, yerr=cv_stds, capsize=10, 
              color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

ax.set_xlabel('Model', fontsize=12, fontweight='bold')
ax.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
ax.set_title('5-Fold Cross-Validation Results (with std deviation)', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_xticks(x_pos)
ax.set_xticklabels(results.keys(), rotation=15, ha='right')
ax.set_ylim([0, 1.1])
ax.grid(axis='y', alpha=0.3)

# Add value labels
for i, (mean, std) in enumerate(zip(cv_means, cv_stds)):
    ax.text(i, mean + std + 0.02, f'{mean:.3f}±{std:.3f}', 
            ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('static/images/cv_scores.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("Done")

# Print detailed classification report
print("\n" + "=" * 80)
print(f"DETAILED CLASSIFICATION REPORT - {best_model_name}")
print("=" * 80)
print(classification_report(y_test, results[best_model_name]['y_pred'], 
                          target_names=['Genuine User', 'Spambot']))

# Final summary
print("\n" + "=" * 80)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 80)
print(f"\nBest Model: {best_model_name}")
print(f"  Accuracy:  {results[best_model_name]['accuracy']*100:.2f}%")
print(f"  Precision: {results[best_model_name]['precision']*100:.2f}%")
print(f"  Recall:    {results[best_model_name]['recall']*100:.2f}%")
print(f"  F1-Score:  {results[best_model_name]['f1_score']*100:.2f}%")
print(f"  ROC-AUC:   {results[best_model_name]['roc_auc']*100:.2f}%")

print("\nFiles Created:")
print("  ✓ models/best_model.pkl")
print("  ✓ models/scaler.pkl")
print("  ✓ models/model_metadata.json")
print("  ✓ static/images/roc_curves.png")
print("  ✓ static/images/model_comparison.png")
print("  ✓ static/images/confusion_matrix.png")
print("  ✓ static/images/cv_scores.png")
if best_model_name in ['Random Forest', 'Gradient Boosting', 'Decision Tree']:
    print("  ✓ static/images/feature_importance.png")

print("\n" + "=" * 80)
print("Next: Restart Flask app to load the new model")
print("  Ctrl+C, then: python app.py")
print("=" * 80)