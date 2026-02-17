"""
Interpretable AI Model Training Script
Trains multiple ML models with SHAP-based interpretability
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc, roc_auc_score)
import shap
import warnings
warnings.filterwarnings('ignore')

class SpambotDetectionModel:
    def __init__(self, dataset_path):
        self.dataset_path = dataset_path
        self.models = {}
        self.scaler = None
        self.feature_names = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.best_model = None
        self.best_model_name = None
        
    def load_and_prepare_data(self):
        """Load dataset and prepare features"""
        print("\n[1/6] Loading dataset...")
        df = pd.read_csv(self.dataset_path)
        print(f"✓ Loaded {len(df)} records with {len(df.columns)} columns")
        
        # Separate features and target
        X = df.drop('label', axis=1)
        y = df['label']
        self.feature_names = X.columns.tolist()
        
        # Split data
        print("\n[2/6] Splitting data (80% train, 20% test)...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"✓ Training set: {len(self.X_train)} samples")
        print(f"✓ Testing set: {len(self.X_test)} samples")
        
        # Scale features
        print("\n[3/6] Scaling features...")
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)
        print("✓ Features scaled using StandardScaler")
        
    def train_models(self):
        """Train multiple interpretable models"""
        print("\n[4/6] Training multiple ML models...")
        
        # Define models
        model_configs = {
            'Random Forest': RandomForestClassifier(
                n_estimators=100, 
                max_depth=15, 
                random_state=42,
                n_jobs=-1
            ),
            'Decision Tree': DecisionTreeClassifier(
                max_depth=10, 
                random_state=42
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'Logistic Regression': LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        }
        
        results = []
        
        for name, model in model_configs.items():
            print(f"\n  Training {name}...")
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_pred_proba)
            
            # Cross-validation
            cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5)
            
            self.models[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'roc_auc': roc_auc,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'predictions_proba': y_pred_proba
            }
            
            print(f"    Accuracy: {accuracy*100:.2f}%")
            print(f"    Precision: {precision*100:.2f}%")
            print(f"    Recall: {recall*100:.2f}%")
            print(f"    F1-Score: {f1*100:.2f}%")
            print(f"    ROC-AUC: {roc_auc*100:.2f}%")
            
            results.append({
                'Model': name,
                'Accuracy': f"{accuracy*100:.2f}%",
                'Precision': f"{precision*100:.2f}%",
                'Recall': f"{recall*100:.2f}%",
                'F1-Score': f"{f1*100:.2f}%",
                'ROC-AUC': f"{roc_auc*100:.2f}%"
            })
        
        # Select best model based on F1-score
        best_model_name = max(self.models.items(), key=lambda x: x[1]['f1'])[0]
        self.best_model_name = best_model_name
        self.best_model = self.models[best_model_name]['model']
        
        print(f"\n✓ Best model: {best_model_name}")
        print(f"  F1-Score: {self.models[best_model_name]['f1']*100:.2f}%")
        
        return results
    
    def generate_shap_explanations(self):
        """Generate SHAP values for model interpretability"""
        print("\n[5/6] Generating SHAP explanations...")
        
        try:
            # Use TreeExplainer for tree-based models
            if 'Random Forest' in self.best_model_name or 'Decision Tree' in self.best_model_name or 'Gradient Boosting' in self.best_model_name:
                explainer = shap.TreeExplainer(self.best_model)
            else:
                # Use KernelExplainer for other models
                explainer = shap.KernelExplainer(
                    self.best_model.predict_proba, 
                    shap.sample(self.X_train, 100)
                )
            
            # Calculate SHAP values for test set (sample for efficiency)
            sample_size = min(500, len(self.X_test))
            X_test_sample = self.X_test[:sample_size]
            shap_values = explainer.shap_values(X_test_sample)
            
            # For binary classification, get values for positive class
            if isinstance(shap_values, list):
                shap_values = shap_values[1]
            
            # Calculate feature importance
            feature_importance = np.abs(shap_values).mean(axis=0)
            feature_importance_dict = dict(zip(self.feature_names, feature_importance))
            feature_importance_sorted = sorted(
                feature_importance_dict.items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            print("✓ SHAP explanations generated")
            print("\nTop 10 Most Important Features:")
            for i, (feature, importance) in enumerate(feature_importance_sorted[:10], 1):
                print(f"  {i}. {feature}: {importance:.4f}")
            
            # Save SHAP values
            shap_data = {
                'values': shap_values.tolist(),
                'base_value': float(explainer.expected_value[1] if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value),
                'feature_names': self.feature_names,
                'feature_importance': feature_importance_sorted
            }
            
            with open('models/shap_values.json', 'w') as f:
                json.dump(shap_data, f)
            
            return shap_values, explainer
            
        except Exception as e:
            print(f"⚠ Warning: Could not generate SHAP explanations: {str(e)}")
            return None, None
    
    def save_visualizations(self):
        """Generate and save visualization plots"""
        print("\n[6/6] Generating visualizations...")
        
        # Create figure directory
        import os
        os.makedirs('static/images', exist_ok=True)
        
        # 1. Confusion Matrix
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(self.y_test, self.models[self.best_model_name]['predictions'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Genuine', 'Spambot'],
                   yticklabels=['Genuine', 'Spambot'])
        plt.title(f'Confusion Matrix - {self.best_model_name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig('static/images/confusion_matrix.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # 2. ROC Curves
        plt.figure(figsize=(10, 6))
        for name, model_data in self.models.items():
            fpr, tpr, _ = roc_curve(self.y_test, model_data['predictions_proba'])
            plt.plot(fpr, tpr, label=f"{name} (AUC = {model_data['roc_auc']:.3f})")
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves - All Models')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig('static/images/roc_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        # 3. Feature Importance (for tree-based models)
        if hasattr(self.best_model, 'feature_importances_'):
            plt.figure(figsize=(10, 8))
            importances = self.best_model.feature_importances_
            indices = np.argsort(importances)[::-1][:15]
            
            plt.barh(range(len(indices)), importances[indices])
            plt.yticks(range(len(indices)), [self.feature_names[i] for i in indices])
            plt.xlabel('Feature Importance')
            plt.title(f'Top 15 Feature Importances - {self.best_model_name}')
            plt.tight_layout()
            plt.savefig('static/images/feature_importance.png', dpi=150, bbox_inches='tight')
            plt.close()
        
        # 4. Model Comparison
        plt.figure(figsize=(12, 6))
        models_list = list(self.models.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        x = np.arange(len(models_list))
        width = 0.15
        
        for i, metric in enumerate(metrics):
            values = [self.models[model][metric] for model in models_list]
            plt.bar(x + i*width, values, width, label=metric.upper())
        
        plt.xlabel('Models')
        plt.ylabel('Score')
        plt.title('Model Performance Comparison')
        plt.xticks(x + width*2, models_list, rotation=15, ha='right')
        plt.legend()
        plt.ylim(0, 1.1)
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        plt.savefig('static/images/model_comparison.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        print("✓ Visualizations saved to static/images/")
    
    def save_model(self):
        """Save trained model and scaler"""
        print("\nSaving model artifacts...")
        
        # Save best model
        with open('models/best_model.pkl', 'wb') as f:
            pickle.dump(self.best_model, f)
        
        # Save scaler
        with open('models/scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Save model metadata
        metadata = {
            'best_model_name': self.best_model_name,
            'feature_names': self.feature_names,
            'metrics': {
                'accuracy': float(self.models[self.best_model_name]['accuracy']),
                'precision': float(self.models[self.best_model_name]['precision']),
                'recall': float(self.models[self.best_model_name]['recall']),
                'f1_score': float(self.models[self.best_model_name]['f1']),
                'roc_auc': float(self.models[self.best_model_name]['roc_auc'])
            },
            'all_models_performance': {
                name: {
                    'accuracy': float(data['accuracy']),
                    'precision': float(data['precision']),
                    'recall': float(data['recall']),
                    'f1_score': float(data['f1']),
                    'roc_auc': float(data['roc_auc'])
                }
                for name, data in self.models.items()
            }
        }
        
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=4)
        
        print("✓ Model saved to models/best_model.pkl")
        print("✓ Scaler saved to models/scaler.pkl")
        print("✓ Metadata saved to models/model_metadata.json")

def main():
    print("=" * 70)
    print("INTERPRETABLE AI MODEL TRAINING FOR SPAMBOT DETECTION")
    print("=" * 70)
    
    # Initialize model trainer
    trainer = SpambotDetectionModel('datasets/spambot_dataset.csv')
    
    # Load and prepare data
    trainer.load_and_prepare_data()
    
    # Train models
    results = trainer.train_models()
    
    # Generate SHAP explanations
    trainer.generate_shap_explanations()
    
    # Save visualizations
    trainer.save_visualizations()
    
    # Save model
    trainer.save_model()
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nModel artifacts saved:")
    print("  • models/best_model.pkl")
    print("  • models/scaler.pkl")
    print("  • models/model_metadata.json")
    print("  • models/shap_values.json")
    print("\nVisualizations saved:")
    print("  • static/images/confusion_matrix.png")
    print("  • static/images/roc_curves.png")
    print("  • static/images/feature_importance.png")
    print("  • static/images/model_comparison.png")
    print("=" * 70)

if __name__ == "__main__":
    main()