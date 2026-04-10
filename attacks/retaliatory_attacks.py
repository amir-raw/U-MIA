"""
Retaliatory Attacks: Anti-Unlearning Attack (AUA) and Discrimination-Unlearning Attack (DUA)

After reconstructing the unlearned client's data, a malicious client can:
1. AUA: Force the global model to relearn the forgotten data
2. DUA: Degrade the global model's performance on that data
"""

import torch
import torch.nn as nn
from torch.optim import AdamW, SGD
from tqdm import tqdm
import copy


class AntiUnlearningAttack:
    """
    Anti-Unlearning Attack (AUA)
    
    Malicious client overfits on reconstructed data and uploads poisoned model,
    forcing the global model to relearn what was supposed to be forgotten.
    """
    
    def __init__(self, malicious_client_model, tokenizer, device='cuda'):
        """
        Args:
            malicious_client_model: The malicious client's local model
            tokenizer: Tokenizer
            device: Device to use
        """
        self.model = malicious_client_model
        self.tokenizer = tokenizer
        self.device = device
        
    def execute_attack(self, reconstructed_texts, epochs=10, learning_rate=5e-5, batch_size=4):
        """
        Execute Anti-Unlearning Attack
        
        Args:
            reconstructed_texts: List of (text, score) tuples from reconstruction
            epochs: Number of overfitting epochs
            learning_rate: Learning rate
            batch_size: Batch size
            
        Returns:
            Poisoned model
        """
        print("\n" + "="*60)
        print("EXECUTING ANTI-UNLEARNING ATTACK (AUA)")
        print("="*60)
        
        # Extract just texts (without scores)
        texts = [text for text, _ in reconstructed_texts]
        
        print(f"\nTraining on {len(texts)} reconstructed samples...")
        print(f"Epochs: {epochs}")
        print(f"Learning rate: {learning_rate}")
        
        # Put model in training mode
        self.model.train()
        self.model.to(self.device)
        
        # Optimizer
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Training loop - AGGRESSIVE overfitting
        total_loss = 0
        for epoch in range(epochs):
            epoch_loss = 0
            num_batches = 0
            
            # Create batches
            for i in tqdm(range(0, len(texts), batch_size), desc=f"Epoch {epoch+1}/{epochs}"):
                batch_texts = texts[i:i+batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                # Forward pass
                outputs = self.model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0
            total_loss += avg_epoch_loss
            
            print(f"  Epoch {epoch+1} - Average Loss: {avg_epoch_loss:.4f}")
        
        print(f"\nAUA Training Complete")
        print(f"Final Average Loss: {total_loss/epochs:.4f}")
        print("\nPoisoned model ready for upload to server!")
        
        # Put model back in eval mode
        self.model.eval()
        
        return self.model
    
    def evaluate_attack_success(self, original_unlearned_data, test_model, batch_size=4):
        """
        Evaluate if the attack successfully made the model relearn
        
        Args:
            original_unlearned_data: Original data from unlearned client
            test_model: Model to test (global model after attack)
            batch_size: Batch size for evaluation
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("\n" + "="*60)
        print("EVALUATING AUA SUCCESS")
        print("="*60)
        
        test_model.eval()
        test_model.to(self.device)
        
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for i in tqdm(range(0, len(original_unlearned_data), batch_size), desc="Evaluating"):
                batch = original_unlearned_data[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                outputs = test_model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        results = {
            'loss': avg_loss,
            'perplexity': perplexity
        }
        
        print(f"\nAttack Evaluation:")
        print(f"  Loss on original unlearned data: {avg_loss:.4f}")
        print(f"  Perplexity: {perplexity:.4f}")
        print(f"\n  Lower loss = More successful relearning")
        
        return results


class DiscriminationUnlearningAttack:
    """
    Discrimination-Unlearning Attack (DUA)
    
    Malicious client performs gradient reversal on reconstructed data,
    degrading model performance on that domain while maintaining
    normal performance on benign data (stealthy attack).
    """
    
    def __init__(self, malicious_client_model, tokenizer, device='cuda'):
        """
        Args:
            malicious_client_model: The malicious client's local model
            tokenizer: Tokenizer
            device: Device to use
        """
        self.model = malicious_client_model
        self.tokenizer = tokenizer
        self.device = device
        
    def execute_attack(self, reconstructed_texts, benign_texts, poison_ratio=0.3, 
                      epochs=5, learning_rate=5e-5, batch_size=4):
        """
        Execute Discrimination-Unlearning Attack
        
        Args:
            reconstructed_texts: List of (text, score) tuples from reconstruction
            benign_texts: Benign data from malicious client
            poison_ratio: Ratio of poisoned updates to benign updates
            epochs: Number of training epochs
            learning_rate: Learning rate
            batch_size: Batch size
            
        Returns:
            Poisoned model
        """
        print("\n" + "="*60)
        print("EXECUTING DISCRIMINATION-UNLEARNING ATTACK (DUA)")
        print("="*60)
        
        # Extract texts
        poison_texts = [text for text, _ in reconstructed_texts]
        
        print(f"\nPoison samples: {len(poison_texts)}")
        print(f"Benign samples: {len(benign_texts)}")
        print(f"Poison ratio: {poison_ratio}")
        print(f"Epochs: {epochs}")
        
        # Put model in training mode
        self.model.train()
        self.model.to(self.device)
        
        # Optimizer
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Training loop
        for epoch in range(epochs):
            poison_loss_total = 0
            benign_loss_total = 0
            poison_batches = 0
            benign_batches = 0
            
            # Determine number of poison vs benign batches
            total_batches = (len(poison_texts) + len(benign_texts)) // batch_size
            num_poison_batches = int(total_batches * poison_ratio)
            num_benign_batches = total_batches - num_poison_batches
            
            print(f"\nEpoch {epoch+1}/{epochs}")
            
            # Phase 1: Gradient ASCENT on poison data (maximize loss)
            print("  [Phase 1] Gradient ascent on reconstructed data...")
            for i in tqdm(range(0, min(len(poison_texts), num_poison_batches * batch_size), batch_size)):
                batch = poison_texts[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                # Forward pass
                outputs = self.model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss
                
                # INVERT loss for gradient ascent (this degrades performance)
                poison_loss = -loss
                
                # Backward pass
                optimizer.zero_grad()
                poison_loss.backward()
                optimizer.step()
                
                poison_loss_total += loss.item()  # Track original loss
                poison_batches += 1
            
            # Phase 2: Normal training on benign data (to maintain cover)
            print("  [Phase 2] Normal training on benign data...")
            for i in tqdm(range(0, min(len(benign_texts), num_benign_batches * batch_size), batch_size)):
                batch = benign_texts[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                # Forward pass
                outputs = self.model(**inputs, labels=inputs['input_ids'])
                loss = outputs.loss
                
                # Normal gradient descent
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                benign_loss_total += loss.item()
                benign_batches += 1
            
            # Report
            avg_poison_loss = poison_loss_total / poison_batches if poison_batches > 0 else 0
            avg_benign_loss = benign_loss_total / benign_batches if benign_batches > 0 else 0
            
            print(f"  Poison loss (should increase): {avg_poison_loss:.4f}")
            print(f"  Benign loss (should stay low): {avg_benign_loss:.4f}")
        
        print(f"\nDUA Training Complete")
        print("Poisoned model ready for upload (appears normal on benign data)!")
        
        # Put model back in eval mode
        self.model.eval()
        
        return self.model
    
    def evaluate_attack_success(self, original_unlearned_data, other_data, test_model, batch_size=4):
        """
        Evaluate if the attack successfully degraded performance on target domain
        while maintaining performance on other domains
        
        Args:
            original_unlearned_data: Original data from unlearned client
            other_data: Data from other domains
            test_model: Model to test (global model after attack)
            batch_size: Batch size
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("\n" + "="*60)
        print("EVALUATING DUA SUCCESS")
        print("="*60)
        
        test_model.eval()
        test_model.to(self.device)
        
        # Evaluate on target domain
        print("\n[1/2] Evaluating on target domain (should be high loss)...")
        target_loss = 0
        target_batches = 0
        
        with torch.no_grad():
            for i in tqdm(range(0, len(original_unlearned_data), batch_size)):
                batch = original_unlearned_data[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                outputs = test_model(**inputs, labels=inputs['input_ids'])
                target_loss += outputs.loss.item()
                target_batches += 1
        
        avg_target_loss = target_loss / target_batches if target_batches > 0 else 0
        target_perplexity = torch.exp(torch.tensor(avg_target_loss)).item()
        
        # Evaluate on other domains
        print("[2/2] Evaluating on other domains (should be low loss)...")
        other_loss = 0
        other_batches = 0
        
        with torch.no_grad():
            for i in tqdm(range(0, len(other_data), batch_size)):
                batch = other_data[i:i+batch_size]
                
                inputs = self.tokenizer(
                    batch,
                    return_tensors='pt',
                    padding=True,
                    truncation=True,
                    max_length=512
                ).to(self.device)
                
                outputs = test_model(**inputs, labels=inputs['input_ids'])
                other_loss += outputs.loss.item()
                other_batches += 1
        
        avg_other_loss = other_loss / other_batches if other_batches > 0 else 0
        other_perplexity = torch.exp(torch.tensor(avg_other_loss)).item()
        
        # Compute discrimination ratio
        discrimination_ratio = avg_target_loss / (avg_other_loss + 1e-8)
        
        results = {
            'target_loss': avg_target_loss,
            'target_perplexity': target_perplexity,
            'other_loss': avg_other_loss,
            'other_perplexity': other_perplexity,
            'discrimination_ratio': discrimination_ratio
        }
        
        print(f"\n  Attack Evaluation:")
        print(f"  Target domain loss: {avg_target_loss:.4f} (PPL: {target_perplexity:.4f})")
        print(f"  Other domains loss: {avg_other_loss:.4f} (PPL: {other_perplexity:.4f})")
        print(f"  Discrimination ratio: {discrimination_ratio:.4f}")
        print(f"\n  Higher discrimination ratio = More successful attack")
        print(f"  (Target degraded while others maintained)")
        
        return results


class RetaliatoryAttackOrchestrator:
    """
    Orchestrates the full retaliatory attack pipeline
    """
    
    def __init__(self, config):
        self.config = config
        
    def execute_full_attack(self, model_before, model_after, tokenizer, 
                           umia_classifier, malicious_client_model,
                           benign_client_data, original_unlearned_data, other_data,
                           attack_type='aua'):
        """
        Execute full retaliatory attack pipeline
        
        Args:
            model_before: Global model before unlearning
            model_after: Global model after unlearning
            tokenizer: Tokenizer
            umia_classifier: Trained U-MIA classifier
            malicious_client_model: Malicious client's model
            benign_client_data: Malicious client's benign data
            original_unlearned_data: Original unlearned client's data (for evaluation)
            other_data: Data from other clients (for evaluation)
            attack_type: 'aua' or 'dua'
            
        Returns:
            Dictionary with attack results
        """
        print("\n" + "="*70)
        print("RETALIATORY ATTACK ORCHESTRATOR")
        print("="*70)
        
        from .text_reconstruction import DifferentialTextReconstructor
        
        # Step 1: Text Reconstruction
        print("\n[STEP 1/3] TEXT RECONSTRUCTION")
        reconstructor = DifferentialTextReconstructor(
            model_before,
            model_after,
            tokenizer,
            self.config.AUXILIARY_MODEL_NAME,
            umia_classifier,
            device=self.config.DEVICE
        )
        
        reconstructed_texts = reconstructor.reconstruct_texts(
            num_candidates=self.config.NUM_RECONSTRUCTION_CANDIDATES,
            prompts_per_domain=self.config.NUM_PROMPTS_PER_DOMAIN,
            umia_threshold=self.config.UMIA_THRESHOLD,
            beam_width=self.config.BEAM_WIDTH
        )
        
        if len(reconstructed_texts) == 0:
            print("\nWARNING: No texts reconstructed! Attack cannot proceed.")
            return {'success': False, 'reason': 'reconstruction_failed'}
        
        # Step 2: Execute Retaliatory Attack
        print(f"\n[STEP 2/3] EXECUTING {attack_type.upper()} ATTACK")
        
        if attack_type.lower() == 'aua':
            attacker = AntiUnlearningAttack(malicious_client_model, tokenizer, self.config.DEVICE)
            poisoned_model = attacker.execute_attack(
                reconstructed_texts,
                epochs=self.config.AUA_EPOCHS,
                learning_rate=self.config.LEARNING_RATE,
                batch_size=self.config.BATCH_SIZE
            )
        elif attack_type.lower() == 'dua':
            attacker = DiscriminationUnlearningAttack(malicious_client_model, tokenizer, self.config.DEVICE)
            poisoned_model = attacker.execute_attack(
                reconstructed_texts,
                benign_client_data,
                poison_ratio=self.config.DUA_POISON_RATIO,
                epochs=self.config.AUA_EPOCHS // 2,  # Fewer epochs to stay stealthy
                learning_rate=self.config.LEARNING_RATE,
                batch_size=self.config.BATCH_SIZE
            )
        else:
            raise ValueError(f"Unknown attack type: {attack_type}")
        
        # Step 3: Evaluate Attack Success
        print("\n[STEP 3/3] EVALUATING ATTACK SUCCESS")
        
        if attack_type.lower() == 'aua':
            results = attacker.evaluate_attack_success(
                original_unlearned_data,
                poisoned_model,  # In real FL, this would be the new global model
                batch_size=self.config.EVAL_BATCH_SIZE
            )
        else:  # DUA
            results = attacker.evaluate_attack_success(
                original_unlearned_data,
                other_data,
                poisoned_model,
                batch_size=self.config.EVAL_BATCH_SIZE
            )
        
        results['success'] = True
        results['num_reconstructed'] = len(reconstructed_texts)
        results['attack_type'] = attack_type
        results['poisoned_model'] = poisoned_model
        
        return results
