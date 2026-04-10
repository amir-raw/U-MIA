"""
U-MIA: Unlearning-induced Membership Inference Attack for LLMs

This module implements membership inference attacks that exploit
the federated unlearning process to infer if a text sample was
in the unlearned client's training data.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_recall_curve
from scipy.stats import spearmanr
from tqdm import tqdm
import pickle


class LLM_UMIA:
    """
    Unlearning-induced Membership Inference Attack for Large Language Models
    
    Uses multiple feature types:
    - Loss-based features (token-level loss changes)
    - Probability-based features (prediction confidence shifts)
    - Embedding-based features (representation space movement)
    - Attention-based features (attention pattern changes)
    - Contextual features (generation quality degradation)
    """
    
    def __init__(self, model_before, model_after, tokenizer, device='cuda'):
        """
        Args:
            model_before: LLM before unlearning
            model_after: LLM after unlearning
            tokenizer: Tokenizer for the models
            device: Device to run on
        """
        self.model_before = model_before.eval()
        self.model_after = model_after.eval()
        self.tokenizer = tokenizer
        self.device = device
        
        # Move models to device
        self.model_before.to(device)
        self.model_after.to(device)
        
        # MIA classifier (to be trained)
        self.mia_classifier = None
        self.feature_names = []
        
    def extract_features(self, text, return_dict=False):
        """
        Extract comprehensive features for membership inference
        
        Args:
            text: Input text (string or list of strings)
            return_dict: If True, return dict with feature names
            
        Returns:
            Feature vector or dict
        """
        # Handle single text or batch
        if isinstance(text, str):
            texts = [text]
            single_text = True
        else:
            texts = text
            single_text = False
        
        features_list = []
        
        for text in texts:
            # Tokenize
            inputs = self.tokenizer(
                text,
                return_tensors='pt',
                truncation=True,
                max_length=512,
                padding=True
            ).to(self.device)
            
            with torch.no_grad():
                # Get outputs from both models
                outputs_before = self.model_before(**inputs, output_hidden_states=True, output_attentions=True)
                outputs_after = self.model_after(**inputs, output_hidden_states=True, output_attentions=True)
                
                # Extract features
                features = {}
                
                # ===== Loss-based Features =====
                if hasattr(outputs_before, 'loss') and outputs_before.loss is not None:
                    loss_before = outputs_before.loss.item()
                    loss_after = outputs_after.loss.item()
                else:
                    # Compute loss manually if not available
                    loss_before = self._compute_loss(outputs_before.logits, inputs['input_ids'])
                    loss_after = self._compute_loss(outputs_after.logits, inputs['input_ids'])
                
                features['mean_loss_delta'] = loss_after - loss_before
                features['loss_ratio'] = loss_after / (loss_before + 1e-8)
                
                # Token-level loss variance
                token_losses_before = self._compute_token_losses(outputs_before.logits, inputs['input_ids'])
                token_losses_after = self._compute_token_losses(outputs_after.logits, inputs['input_ids'])
                
                features['max_loss_delta'] = (token_losses_after - token_losses_before).max().item()
                features['loss_variance_delta'] = (token_losses_after.var() - token_losses_before.var()).item()
                
                # ===== Perplexity-based Features =====
                features['perplexity_ratio'] = torch.exp(torch.tensor(loss_after)) / torch.exp(torch.tensor(loss_before))
                features['perplexity_ratio'] = features['perplexity_ratio'].item()
                
                # ===== Probability-based Features =====
                probs_before = torch.softmax(outputs_before.logits, dim=-1)
                probs_after = torch.softmax(outputs_after.logits, dim=-1)
                
                # Top-1 accuracy drop
                top1_before = probs_before.argmax(dim=-1)
                top1_after = probs_after.argmax(dim=-1)
                features['top1_accuracy_drop'] = (top1_before != top1_after).float().mean().item()
                
                # Rank correlation
                features['rank_correlation'] = self._compute_rank_correlation(probs_before, probs_after)
                
                # Probability distribution shift (KL divergence)
                features['kl_divergence'] = self._compute_kl_divergence(probs_before, probs_after)
                
                # ===== Embedding-based Features =====
                # Get last hidden states
                hidden_before = outputs_before.hidden_states[-1]  # [batch, seq_len, hidden_size]
                hidden_after = outputs_after.hidden_states[-1]
                
                # Mean embedding distance
                features['embedding_distance'] = torch.norm(hidden_after - hidden_before, dim=-1).mean().item()
                
                # Cosine similarity of embeddings
                features['embedding_cosine'] = torch.nn.functional.cosine_similarity(
                    hidden_before.flatten(0, 1),
                    hidden_after.flatten(0, 1),
                    dim=-1
                ).mean().item()
                
                # Embedding direction alignment (how much did direction change?)
                features['embedding_direction_shift'] = 1 - features['embedding_cosine']
                
                # ===== Attention-based Features =====
                if outputs_before.attentions is not None and outputs_after.attentions is not None:
                    # Average attention across all heads and layers
                    attn_before = torch.stack(outputs_before.attentions).mean(dim=(0, 2))  # [batch, seq, seq]
                    attn_after = torch.stack(outputs_after.attentions).mean(dim=(0, 2))
                    
                    # Attention pattern change (Frobenius norm)
                    features['attention_divergence'] = torch.norm(attn_after - attn_before, p='fro').item()
                    
                    # Attention entropy change
                    entropy_before = self._compute_attention_entropy(attn_before)
                    entropy_after = self._compute_attention_entropy(attn_after)
                    features['attention_entropy_change'] = entropy_after - entropy_before
                else:
                    features['attention_divergence'] = 0.0
                    features['attention_entropy_change'] = 0.0
                
                # ===== Contextual Features =====
                # How much did the model's confidence in its predictions change?
                confidence_before = probs_before.max(dim=-1).values.mean().item()
                confidence_after = probs_after.max(dim=-1).values.mean().item()
                features['confidence_drop'] = confidence_before - confidence_after
                
                # Context sensitivity: how much does adding context change the output?
                features['context_sensitivity'] = self._compute_context_sensitivity(text)
                
            features_list.append(features)
        
        if single_text:
            features = features_list[0]
            if return_dict:
                return features
            else:
                return np.array([features[k] for k in sorted(features.keys())])
        else:
            if return_dict:
                return features_list
            else:
                # Convert list of dicts to array
                feature_names = sorted(features_list[0].keys())
                self.feature_names = feature_names
                return np.array([[f[k] for k in feature_names] for f in features_list])
    
    def _compute_loss(self, logits, labels):
        """Compute cross-entropy loss"""
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return loss.item()
    
    def _compute_token_losses(self, logits, labels):
        """Compute per-token losses"""
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss(reduction='none')
        losses = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        return losses
    
    def _compute_rank_correlation(self, probs_before, probs_after):
        """Compute Spearman rank correlation between probability distributions"""
        # Flatten and convert to numpy
        p_before = probs_before.cpu().numpy().flatten()
        p_after = probs_after.cpu().numpy().flatten()
        
        # Compute correlation
        if len(p_before) > 1:
            corr, _ = spearmanr(p_before, p_after)
            return corr if not np.isnan(corr) else 0.0
        else:
            return 0.0
    
    def _compute_kl_divergence(self, probs_before, probs_after):
        """Compute KL divergence between probability distributions"""
        kl = torch.nn.functional.kl_div(
            probs_after.log(),
            probs_before,
            reduction='batchmean'
        )
        return kl.item()
    
    def _compute_attention_entropy(self, attention):
        """Compute entropy of attention distribution"""
        # Avoid log(0) by adding small epsilon
        entropy = -(attention * torch.log(attention + 1e-10)).sum(dim=-1).mean()
        return entropy.item()
    
    def _compute_context_sensitivity(self, text):
        """
        Measure how much the model's behavior changes with context
        Simplified version: measure variance in predictions
        """
        # This is a placeholder - in full implementation, would generate
        # variations of the text and measure prediction variance
        return 0.0  # TODO: Implement full context sensitivity
    
    def train_mia_classifier(self, member_texts, non_member_texts):
        """
        Train the MIA classifier on shadow data
        
        Args:
            member_texts: List of texts that were in training data
            non_member_texts: List of texts that were NOT in training data
        """
        print("Training MIA classifier...")
        
        # Extract features for member and non-member samples
        print("  Extracting features for member samples...")
        member_features = []
        for text in tqdm(member_texts, desc="Member samples"):
            features = self.extract_features(text)
            member_features.append(features)
        member_features = np.array(member_features)
        
        print("  Extracting features for non-member samples...")
        non_member_features = []
        for text in tqdm(non_member_texts, desc="Non-member samples"):
            features = self.extract_features(text)
            non_member_features.append(features)
        non_member_features = np.array(non_member_features)
        
        # Create labels
        X = np.vstack([member_features, non_member_features])
        y = np.hstack([np.ones(len(member_features)), np.zeros(len(non_member_features))])
        
        # Train Random Forest classifier
        print("  Training Random Forest classifier...")
        self.mia_classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        self.mia_classifier.fit(X, y)
        
        # Evaluate on training data
        train_pred = self.mia_classifier.predict(X)
        train_acc = accuracy_score(y, train_pred)
        train_auc = roc_auc_score(y, self.mia_classifier.predict_proba(X)[:, 1])
        
        print(f"  Training Accuracy: {train_acc:.4f}")
        print(f"  Training AUC: {train_auc:.4f}")
        
        # Feature importance
        if hasattr(self.mia_classifier, 'feature_importances_'):
            importances = self.mia_classifier.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            print("\n  Top 5 most important features:")
            for i in range(min(5, len(indices))):
                idx = indices[i]
                if self.feature_names:
                    print(f"    {i+1}. {self.feature_names[idx]}: {importances[idx]:.4f}")
        
        return train_acc, train_auc
    
    def predict_membership(self, text):
        """
        Predict if text was a member of the unlearned client's data
        
        Args:
            text: Input text (string or list of strings)
            
        Returns:
            Membership probability (or array of probabilities)
        """
        if self.mia_classifier is None:
            raise ValueError("MIA classifier not trained! Call train_mia_classifier first.")
        
        # Extract features
        features = self.extract_features(text)
        
        if len(features.shape) == 1:
            features = features.reshape(1, -1)
        
        # Predict
        proba = self.mia_classifier.predict_proba(features)[:, 1]
        
        return proba[0] if len(proba) == 1 else proba
    
    def evaluate(self, member_texts, non_member_texts):
        """
        Evaluate MIA classifier
        
        Returns:
            Dictionary with evaluation metrics
        """
        if self.mia_classifier is None:
            raise ValueError("MIA classifier not trained!")
        
        print("Evaluating MIA classifier...")
        
        # Extract features
        print("  Extracting features...")
        member_features = []
        for text in tqdm(member_texts, desc="Member samples"):
            features = self.extract_features(text)
            member_features.append(features)
        member_features = np.array(member_features)
        
        non_member_features = []
        for text in tqdm(non_member_texts, desc="Non-member samples"):
            features = self.extract_features(text)
            non_member_features.append(features)
        non_member_features = np.array(non_member_features)
        
        # Create labels
        X = np.vstack([member_features, non_member_features])
        y = np.hstack([np.ones(len(member_features)), np.zeros(len(non_member_features))])
        
        # Predictions
        y_pred = self.mia_classifier.predict(X)
        y_proba = self.mia_classifier.predict_proba(X)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y, y_pred)
        auc = roc_auc_score(y, y_proba)
        
        # Precision-Recall curve
        precision, recall, thresholds = precision_recall_curve(y, y_proba)
        
        # TPR at low FPR
        fpr_thresholds = [0.01, 0.05, 0.10]
        tpr_at_fpr = {}
        
        for fpr_threshold in fpr_thresholds:
            # Find threshold that gives desired FPR
            sorted_indices = np.argsort(y_proba)[::-1]
            n_negative = (y == 0).sum()
            n_false_positives = int(fpr_threshold * n_negative)
            
            # Count how many positives we get with this FPR
            threshold_idx = n_false_positives
            if threshold_idx < len(sorted_indices):
                n_true_positives = (y[sorted_indices[:threshold_idx]] == 1).sum()
                tpr = n_true_positives / (y == 1).sum()
                tpr_at_fpr[f'TPR@FPR={fpr_threshold}'] = tpr
        
        results = {
            'accuracy': accuracy,
            'auc': auc,
            'precision': precision,
            'recall': recall,
            **tpr_at_fpr
        }
        
        print(f"\n  Accuracy: {accuracy:.4f}")
        print(f"  AUC: {auc:.4f}")
        for key, value in tpr_at_fpr.items():
            print(f"  {key}: {value:.4f}")
        
        return results
    
    def save(self, path):
        """Save the MIA classifier"""
        with open(path, 'wb') as f:
            pickle.dump({
                'classifier': self.mia_classifier,
                'feature_names': self.feature_names
            }, f)
        print(f"MIA classifier saved to {path}")
    
    def load(self, path):
        """Load the MIA classifier"""
        with open(path, 'rb') as f:
            data = pickle.load(f)
            self.mia_classifier = data['classifier']
            self.feature_names = data['feature_names']
        print(f"MIA classifier loaded from {path}")
