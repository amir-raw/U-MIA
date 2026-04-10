"""
Defense Mechanisms Against Retaliatory Attacks

1. Differential Privacy During Unlearning (DP-Unlearning)
2. Embedding Space Obfuscation
3. Randomized Unlearning Trajectories
"""

import torch
import torch.nn as nn
import numpy as np
from opacus import PrivacyEngine
from opacus.utils.batch_memory_manager import BatchMemoryManager
import copy


class DPUnlearner:
    """
    Differentially Private Unlearning
    
    Adds calibrated noise during unlearning to prevent information leakage
    while maintaining unlearning effectiveness.
    """
    
    def __init__(self, model, epsilon=5.0, delta=1e-5, clip_norm=1.0, device='cuda'):
        """
        Args:
            model: Model to unlearn from
            epsilon: Privacy budget
            delta: Privacy parameter
            clip_norm: Gradient clipping norm
            device: Device to use
        """
        self.model = model
        self.epsilon = epsilon
        self.delta = delta
        self.clip_norm = clip_norm
        self.device = device
        
        # Privacy accounting
        self.privacy_spent = {'epsilon': 0.0, 'delta': 0.0}
        
    def dp_unlearn(self, forget_data, retain_data, tokenizer, alpha=800.0, 
                   num_steps=100, learning_rate=5e-5, batch_size=4):
        """
        Perform differentially private unlearning
        
        Args:
            forget_data: Data to unlearn (batched)
            retain_data: Data to retain (batched)
            tokenizer: Tokenizer
            alpha: Retain weight
            num_steps: Number of unlearning steps
            learning_rate: Learning rate
            batch_size: Batch size
            
        Returns:
            Unlearned model with DP guarantees
        """
        print("\n" + "="*60)
        print("DIFFERENTIALLY PRIVATE UNLEARNING")
        print("="*60)
        print(f"\nPrivacy budget: ε={self.epsilon}, δ={self.delta}")
        print(f"Gradient clipping norm: {self.clip_norm}")
        
        # Clone model
        dp_model = copy.deepcopy(self.model)
        dp_model.train()
        dp_model.to(self.device)
        
        # Frozen model for retain loss
        frozen_model = copy.deepcopy(self.model)
        frozen_model.eval()
        frozen_model.to(self.device)
        
        # Create optimizer
        optimizer = torch.optim.AdamW(dp_model.parameters(), lr=learning_rate)
        
        # Attach privacy engine
        privacy_engine = PrivacyEngine()
        
        # Make model private (this wraps it with DP-SGD)
        dp_model, optimizer, _ = privacy_engine.make_private(
            module=dp_model,
            optimizer=optimizer,
            noise_multiplier=self._compute_noise_multiplier(),
            max_grad_norm=self.clip_norm,
        )
        
        print(f"Privacy engine attached (noise multiplier: {self._compute_noise_multiplier():.4f})")
        
        # Unlearning loop
        print(f"\nRunning {num_steps} DP unlearning steps...")
        
        for step in range(num_steps):
            # Get batches
            forget_batch_idx = step % len(forget_data)
            retain_batch_idx = step % len(retain_data)
            
            forget_batch = forget_data[forget_batch_idx]
            retain_batch = retain_data[retain_batch_idx]
            
            # Tokenize forget batch
            forget_inputs = tokenizer(
                forget_batch,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # Forget loss
            forget_outputs = dp_model(**forget_inputs, labels=forget_inputs['input_ids'])
            forget_loss = forget_outputs.loss
            
            # Tokenize retain batch
            retain_inputs = tokenizer(
                retain_batch,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            # Retain loss (compare to frozen model)
            with torch.no_grad():
                frozen_outputs = frozen_model(**retain_inputs)
                frozen_hidden = frozen_outputs.hidden_states[-1] if hasattr(frozen_outputs, 'hidden_states') else None
            
            retain_outputs = dp_model(**retain_inputs, output_hidden_states=True)
            updated_hidden = retain_outputs.hidden_states[-1]
            
            if frozen_hidden is not None:
                retain_loss = nn.functional.mse_loss(updated_hidden, frozen_hidden)
            else:
                # Fallback to output loss
                retain_loss = retain_outputs.loss if hasattr(retain_outputs, 'loss') else 0.0
            
            # Total loss
            total_loss = forget_loss + alpha * retain_loss
            
            # Backward pass (DP-SGD adds noise automatically)
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            if (step + 1) % 10 == 0:
                # Get current privacy spent
                eps_spent = privacy_engine.get_epsilon(self.delta)
                print(f"Step {step+1}/{num_steps} - Loss: {total_loss.item():.4f} - Privacy: ε={eps_spent:.4f}")
        
        # Final privacy accounting
        final_epsilon = privacy_engine.get_epsilon(self.delta)
        self.privacy_spent = {'epsilon': final_epsilon, 'delta': self.delta}
        
        print(f"\nDP-Unlearning Complete!")
        print(f"Total privacy spent: ε={final_epsilon:.4f}, δ={self.delta}")
        
        # Unwrap the private model
        dp_model = dp_model._module if hasattr(dp_model, '_module') else dp_model
        dp_model.eval()
        
        return dp_model
    
    def _compute_noise_multiplier(self):
        """
        Compute noise multiplier for Gaussian mechanism
        Based on privacy budget and sensitivity
        """
        # Using strong composition (conservative)
        # sigma = sensitivity * sqrt(2 * ln(1.25 / delta)) / epsilon
        sensitivity = 2 * self.clip_norm  # L2 sensitivity
        sigma = sensitivity * np.sqrt(2 * np.log(1.25 / self.delta)) / self.epsilon
        
        # Noise multiplier = sigma / clip_norm (for DP-SGD)
        noise_multiplier = sigma / self.clip_norm
        
        return noise_multiplier
    
    def get_privacy_spent(self):
        """Get current privacy expenditure"""
        return self.privacy_spent


class EmbeddingObfuscator:
    """
    Embedding Space Obfuscation
    
    Adds controlled noise to embeddings after unlearning to hide
    unlearning traces while preserving model functionality.
    """
    
    def __init__(self, obfuscation_strength=0.1, top_k_preserve=10):
        """
        Args:
            obfuscation_strength: Strength of obfuscation noise
            top_k_preserve: Number of top principal directions to preserve
        """
        self.strength = obfuscation_strength
        self.top_k = top_k_preserve
        
    def obfuscate(self, model_before, model_after):
        """
        Obfuscate embedding changes to hide unlearning
        
        Args:
            model_before: Model before unlearning
            model_after: Model after unlearning
            
        Returns:
            Obfuscated model
        """
        print("\n" + "="*60)
        print("EMBEDDING SPACE OBFUSCATION")
        print("="*60)
        print(f"\nObfuscation strength: {self.strength}")
        print(f"Preserving top {self.top_k} principal directions")
        
        # Clone model
        obfuscated_model = copy.deepcopy(model_after)
        
        # Get embedding layers
        if hasattr(model_before, 'transformer'):
            emb_before = model_before.transformer.wte.weight.data
            emb_after = model_after.transformer.wte.weight.data
            emb_layer = obfuscated_model.transformer.wte
        elif hasattr(model_before, 'model'):
            emb_before = model_before.model.embed_tokens.weight.data
            emb_after = model_after.model.embed_tokens.weight.data
            emb_layer = obfuscated_model.model.embed_tokens
        else:
            print("Warning: Could not access embeddings, skipping obfuscation")
            return obfuscated_model
        
        # Compute embedding change
        delta_emb = emb_after - emb_before
        
        print(f"\nEmbedding change statistics:")
        print(f"  Mean norm: {torch.norm(delta_emb, dim=1).mean().item():.6f}")
        print(f"  Max norm: {torch.norm(delta_emb, dim=1).max().item():.6f}")
        
        # SVD to find principal unlearning directions
        U, S, V = torch.svd(delta_emb)
        
        print(f"\nSingular values (top 10):")
        for i in range(min(10, len(S))):
            print(f"  {i+1}. {S[i].item():.6f}")
        
        # Keep top-k directions (important for unlearning)
        # Add noise in remaining subspace (less important directions)
        principal_subspace = V[:, :self.top_k]
        null_subspace = V[:, self.top_k:]
        
        # Generate noise in null subspace
        noise_coeffs = torch.randn(delta_emb.shape[0], null_subspace.shape[1], device=delta_emb.device)
        noise = noise_coeffs @ null_subspace.T
        
        # Scale noise
        noise_magnitude = torch.norm(delta_emb, dim=1).mean() * self.strength
        noise = noise * noise_magnitude / (torch.norm(noise, dim=1).mean() + 1e-8)
        
        # Add obfuscation noise
        obfuscated_emb = emb_after + noise
        
        # Update model
        with torch.no_grad():
            emb_layer.weight.copy_(obfuscated_emb)
        
        print(f"\nObfuscation applied!")
        print(f"Added noise magnitude: {torch.norm(noise, dim=1).mean().item():.6f}")
        
        return obfuscated_model


class RandomizedUnlearner:
    """
    Randomized Unlearning Trajectories
    
    Runs multiple unlearning processes with different random seeds
    and averages the results to hide the specific unlearning path.
    """
    
    def __init__(self, num_trajectories=5):
        """
        Args:
            num_trajectories: Number of random trajectories to average
        """
        self.num_trajectories = num_trajectories
        
    def randomized_unlearn(self, model, forget_data, retain_data, tokenizer, 
                          unlearn_fn, alpha=800.0, device='cuda'):
        """
        Perform randomized unlearning
        
        Args:
            model: Model to unlearn from
            forget_data: Forget data
            retain_data: Retain data
            tokenizer: Tokenizer
            unlearn_fn: Unlearning function to use
            alpha: Retain weight
            device: Device
            
        Returns:
            Averaged unlearned model
        """
        print("\n" + "="*60)
        print("RANDOMIZED UNLEARNING TRAJECTORIES")
        print("="*60)
        print(f"\nNumber of trajectories: {self.num_trajectories}")
        
        unlearned_models = []
        
        for seed in range(self.num_trajectories):
            print(f"\n[Trajectory {seed+1}/{self.num_trajectories}]")
            
            # Set random seed
            torch.manual_seed(seed)
            np.random.seed(seed)
            
            # Clone model
            model_copy = copy.deepcopy(model)
            
            # Shuffle data
            forget_data_shuffled = forget_data.copy()
            retain_data_shuffled = retain_data.copy()
            np.random.shuffle(forget_data_shuffled)
            np.random.shuffle(retain_data_shuffled)
            
            # Run unlearning with randomization
            unlearned = unlearn_fn(
                model_copy,
                forget_data_shuffled,
                retain_data_shuffled,
                tokenizer,
                alpha=alpha,
                device=device
            )
            
            unlearned_models.append(unlearned)
        
        # Average all models
        print(f"\nAveraging {len(unlearned_models)} unlearned models...")
        final_model = self._average_models(unlearned_models)
        
        print("Randomized unlearning complete!")
        
        return final_model
    
    def _average_models(self, models):
        """Average parameters of multiple models"""
        # Clone first model
        avg_model = copy.deepcopy(models[0])
        
        # Get state dicts
        avg_state_dict = avg_model.state_dict()
        
        # Initialize with zeros
        for key in avg_state_dict.keys():
            avg_state_dict[key] = torch.zeros_like(avg_state_dict[key])
        
        # Sum all models
        for model in models:
            model_state = model.state_dict()
            for key in avg_state_dict.keys():
                avg_state_dict[key] += model_state[key]
        
        # Average
        for key in avg_state_dict.keys():
            avg_state_dict[key] /= len(models)
        
        # Load averaged weights
        avg_model.load_state_dict(avg_state_dict)
        
        return avg_model


class DefenseOrchestrator:
    """
    Orchestrates multiple defense mechanisms
    """
    
    def __init__(self, config):
        self.config = config
        
    def apply_defenses(self, model, forget_data, retain_data, tokenizer, 
                      defenses=['dp', 'obfuscation'], model_before=None):
        """
        Apply multiple defense mechanisms
        
        Args:
            model: Model to defend
            forget_data: Forget data
            retain_data: Retain data
            tokenizer: Tokenizer
            defenses: List of defenses to apply ['dp', 'obfuscation', 'randomized']
            model_before: Model before unlearning (needed for obfuscation)
            
        Returns:
            Defended model
        """
        print("\n" + "="*70)
        print("DEFENSE ORCHESTRATOR")
        print("="*70)
        print(f"\nActive defenses: {', '.join(defenses)}")
        
        defended_model = model
        
        # DP-Unlearning
        if 'dp' in defenses:
            dp_unlearner = DPUnlearner(
                defended_model,
                epsilon=self.config.DP_EPSILON,
                delta=self.config.DP_DELTA,
                clip_norm=self.config.DP_CLIP_NORM,
                device=self.config.DEVICE
            )
            
            defended_model = dp_unlearner.dp_unlearn(
                forget_data,
                retain_data,
                tokenizer,
                alpha=self.config.ALPHA,
                num_steps=self.config.MAX_UNLEARN_BATCHES,
                learning_rate=self.config.UNLEARN_LR,
                batch_size=self.config.BATCH_SIZE
            )
            
            print(f"\nDP-Unlearning privacy: ε={dp_unlearner.get_privacy_spent()['epsilon']:.4f}")
        
        # Embedding Obfuscation
        if 'obfuscation' in defenses:
            if model_before is None:
                print("\nWarning: model_before needed for obfuscation, skipping")
            else:
                obfuscator = EmbeddingObfuscator(
                    obfuscation_strength=self.config.EMBEDDING_OBFUSCATION_STRENGTH,
                    top_k_preserve=self.config.OBFUSCATION_TOP_K
                )
                
                defended_model = obfuscator.obfuscate(model_before, defended_model)
        
        # Randomized Unlearning
        if 'randomized' in defenses:
            randomizer = RandomizedUnlearner(
                num_trajectories=self.config.NUM_RANDOM_TRAJECTORIES
            )
            
            # Define simple unlearning function
            def simple_unlearn(model, forget, retain, tok, alpha, device):
                # Placeholder - in full implementation, call actual unlearning
                return model
            
            defended_model = randomizer.randomized_unlearn(
                defended_model,
                forget_data,
                retain_data,
                tokenizer,
                simple_unlearn,
                alpha=self.config.ALPHA,
                device=self.config.DEVICE
            )
        
        print("\n" + "="*70)
        print("DEFENSE APPLICATION COMPLETE")
        print("="*70)
        
        return defended_model
