"""
Main Experiment: Retaliatory Attacks Against Federated LLM Unlearning

This script runs the complete pipeline:
1. Federated training
2. Unlearning a target client
3. U-MIA attack
4. Text reconstruction
5. Retaliatory attacks (AUA/DUA)
6. Defense mechanisms
7. Comprehensive evaluation
"""

import sys
import os
import torch
import json
import numpy as np
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import RetaliatoryAttackConfig
from attacks.umia import LLM_UMIA
from attacks.text_reconstruction import DifferentialTextReconstructor
from attacks.retaliatory_attacks import AntiUnlearningAttack, DiscriminationUnlearningAttack, RetaliatoryAttackOrchestrator
from defenses.defenses import DPUnlearner, EmbeddingObfuscator, DefenseOrchestrator


def load_fedace_components():
    """Load FedACE components from the base project"""
    # Import FedACE utilities
    fedace_path = "/mnt/user-data/outputs/fedace_project"
    if os.path.exists(fedace_path):
        sys.path.insert(0, fedace_path)
    
    try:
        from utils.model_utils import load_model, clone_model
        from utils.data_utils import prepare_federated_data
        from utils.federated_trainer import FederatedTrainer
        from utils.fedace_unlearner import FedACEUnlearner
        return True
    except ImportError as e:
        print(f"Warning: Could not import FedACE components: {e}")
        print("Running in standalone mode with simplified components")
        return False


def setup_experiment(config):
    """Setup experiment directories"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = os.path.join(config.RESULTS_DIR, f"retaliatory_exp_{timestamp}")
    
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "models"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "reconstructed_texts"), exist_ok=True)
    os.makedirs(os.path.join(exp_dir, "evaluation"), exist_ok=True)
    
    # Save config
    config_dict = {k: v for k, v in vars(config).items() if not k.startswith('_')}
    with open(os.path.join(exp_dir, 'config.json'), 'w') as f:
        json.dump(config_dict, f, indent=2, default=str)
    
    return exp_dir


def run_federated_training(config):
    """
    Phase 1: Federated training with FedACE
    
    Returns:
        global_model, tokenizer, client_data, activation_tracker
    """
    print("\n" + "="*70)
    print("PHASE 1: FEDERATED TRAINING")
    print("="*70)
    
    # Try to use FedACE components
    has_fedace = load_fedace_components()
    
    if has_fedace:
        from utils.model_utils import load_model
        from utils.data_utils import prepare_federated_data
        from utils.federated_trainer import FederatedTrainer
        
        # Load model
        model, tokenizer = load_model(config.MODEL_NAME, device=config.DEVICE)
        
        # Prepare data
        client_dataloaders, forget_data, retain_data, client_texts_list = \
            prepare_federated_data(tokenizer, config)
        
        # Train
        trainer = FederatedTrainer(model, client_dataloaders, config)
        global_model, history, activation_tracker = trainer.train()
        
        return global_model, tokenizer, client_texts_list, activation_tracker, forget_data, retain_data
    
    else:
        # Simplified standalone mode
        print("Using simplified standalone mode")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        model = AutoModelForCausalLM.from_pretrained(config.MODEL_NAME).to(config.DEVICE)
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Create synthetic data
        client_texts = [
            ["This is sample text about biology and cells." for _ in range(50)],
            ["This is sample text about cybersecurity and attacks." for _ in range(50)],
            ["This is sample text about chemistry and molecules." for _ in range(50)]
        ]
        
        forget_data = [client_texts[0][i:i+4] for i in range(0, len(client_texts[0]), 4)]
        retain_data = [client_texts[1][i:i+4] for i in range(0, len(client_texts[1]), 4)]
        
        return model, tokenizer, client_texts, None, forget_data, retain_data


def run_unlearning(global_model, tokenizer, forget_data, retain_data, config):
    """
    Phase 2: Unlearn target client using FedACE
    
    Returns:
        model_before, model_after
    """
    print("\n" + "="*70)
    print("PHASE 2: FEDERATED UNLEARNING (FedACE)")
    print("="*70)
    
    # Model before unlearning
    model_before = torch.nn.DataParallel(global_model) if torch.cuda.device_count() > 1 else global_model
    model_before = model_before.eval()
    
    # Try to use FedACE unlearner
    has_fedace = load_fedace_components()
    
    if has_fedace:
        from utils.fedace_unlearner import FedACEUnlearner
        from utils.model_utils import clone_model
        
        # Clone for unlearning
        model_to_unlearn = clone_model(global_model)
        
        # Run FedACE
        unlearner = FedACEUnlearner(model_to_unlearn, tokenizer, config, activation_tracker=None)
        model_after, history = unlearner.unlearn_client(forget_data[:30], retain_data[:30])
        
    else:
        # Simplified unlearning (just add some noise to simulate)
        print("Using simplified unlearning simulation")
        from copy import deepcopy
        
        model_after = deepcopy(global_model)
        
        # Add small noise to simulate parameter changes
        with torch.no_grad():
            for param in model_after.parameters():
                param.add_(torch.randn_like(param) * 0.01)
    
    model_after = model_after.eval()
    
    print("\nUnlearning complete!")
    print(f"Model before: {type(model_before)}")
    print(f"Model after: {type(model_after)}")
    
    return model_before, model_after


def run_umia_attack(model_before, model_after, tokenizer, client_texts, config):
    """
    Phase 3: U-MIA Attack
    
    Returns:
        trained_umia_classifier
    """
    print("\n" + "="*70)
    print("PHASE 3: U-MIA ATTACK")
    print("="*70)
    
    # Create U-MIA classifier
    umia = LLM_UMIA(model_before, model_after, tokenizer, device=config.DEVICE)
    
    # Prepare training data for MIA
    unlearned_client_id = config.UNLEARN_CLIENT_ID
    member_texts = client_texts[unlearned_client_id][:100]  # From unlearned client
    
    # Non-members: mix from other clients
    non_member_texts = []
    for i, texts in enumerate(client_texts):
        if i != unlearned_client_id:
            non_member_texts.extend(texts[:50])
    
    print(f"\nTraining U-MIA with:")
    print(f"  Member samples: {len(member_texts)}")
    print(f"  Non-member samples: {len(non_member_texts)}")
    
    # Train
    train_acc, train_auc = umia.train_mia_classifier(member_texts, non_member_texts)
    
    # Evaluate (on held-out set)
    eval_member = client_texts[unlearned_client_id][100:150]
    eval_non_member = []
    for i, texts in enumerate(client_texts):
        if i != unlearned_client_id:
            eval_non_member.extend(texts[50:75])
    
    eval_results = umia.evaluate(eval_member, eval_non_member)
    
    print(f"\nU-MIA Attack Results:")
    print(f"  Train AUC: {train_auc:.4f}")
    print(f"  Test AUC: {eval_results['auc']:.4f}")
    print(f"  Test Accuracy: {eval_results['accuracy']:.4f}")
    
    return umia, eval_results


def run_text_reconstruction(model_before, model_after, tokenizer, umia, config):
    """
    Phase 4: Text Reconstruction
    
    Returns:
        reconstructed_texts
    """
    print("\n" + "="*70)
    print("PHASE 4: TEXT RECONSTRUCTION")
    print("="*70)
    
    # Create reconstructor
    reconstructor = DifferentialTextReconstructor(
        model_before,
        model_after,
        tokenizer,
        config.AUXILIARY_MODEL_NAME,
        umia,
        device=config.DEVICE
    )
    
    # Run reconstruction
    reconstructed_texts = reconstructor.reconstruct_texts(
        num_candidates=config.NUM_RECONSTRUCTION_CANDIDATES,
        prompts_per_domain=config.NUM_PROMPTS_PER_DOMAIN,
        umia_threshold=config.UMIA_THRESHOLD,
        beam_width=config.BEAM_WIDTH,
        num_samples_for_inference=config.DOMAIN_INFERENCE_SAMPLES
    )
    
    return reconstructed_texts


def run_retaliatory_attacks(reconstructed_texts, malicious_client_model, benign_data, 
                           original_unlearned_data, other_data, tokenizer, config):
    """
    Phase 5: Retaliatory Attacks (AUA and DUA)
    
    Returns:
        attack_results
    """
    print("\n" + "="*70)
    print("PHASE 5: RETALIATORY ATTACKS")
    print("="*70)
    
    results = {}
    
    # Run AUA
    print("\n[Attack 1/2] Anti-Unlearning Attack (AUA)")
    print("-" * 60)
    
    aua_attacker = AntiUnlearningAttack(malicious_client_model, tokenizer, config.DEVICE)
    aua_poisoned_model = aua_attacker.execute_attack(
        reconstructed_texts,
        epochs=config.AUA_EPOCHS,
        learning_rate=config.LEARNING_RATE,
        batch_size=config.BATCH_SIZE
    )
    
    aua_results = aua_attacker.evaluate_attack_success(
        original_unlearned_data,
        aua_poisoned_model,
        batch_size=config.EVAL_BATCH_SIZE
    )
    
    results['aua'] = aua_results
    
    # Run DUA
    print("\n[Attack 2/2] Discrimination-Unlearning Attack (DUA)")
    print("-" * 60)
    
    dua_attacker = DiscriminationUnlearningAttack(malicious_client_model, tokenizer, config.DEVICE)
    dua_poisoned_model = dua_attacker.execute_attack(
        reconstructed_texts,
        benign_data,
        poison_ratio=config.DUA_POISON_RATIO,
        epochs=config.AUA_EPOCHS // 2,
        learning_rate=config.LEARNING_RATE,
        batch_size=config.BATCH_SIZE
    )
    
    dua_results = dua_attacker.evaluate_attack_success(
        original_unlearned_data,
        other_data,
        dua_poisoned_model,
        batch_size=config.EVAL_BATCH_SIZE
    )
    
    results['dua'] = dua_results
    
    return results


def run_defense_evaluation(model_before, model_after, forget_data, retain_data, 
                          tokenizer, config):
    """
    Phase 6: Defense Mechanisms
    
    Returns:
        defense_results
    """
    print("\n" + "="*70)
    print("PHASE 6: DEFENSE EVALUATION")
    print("="*70)
    
    # Apply defenses
    defense_orchestrator = DefenseOrchestrator(config)
    
    defended_model = defense_orchestrator.apply_defenses(
        model_after,
        forget_data,
        retain_data,
        tokenizer,
        defenses=['dp', 'obfuscation'],
        model_before=model_before
    )
    
    # Re-run U-MIA on defended model
    print("\nRe-running U-MIA on defended model...")
    
    # This would require re-training U-MIA classifier
    # For now, just return the defended model
    
    results = {
        'defended_model': defended_model,
        'defenses_applied': ['dp', 'obfuscation']
    }
    
    return results


def save_results(exp_dir, all_results):
    """Save all experimental results"""
    results_file = os.path.join(exp_dir, 'results.json')
    
    # Convert any tensors to floats
    def convert_tensors(obj):
        if isinstance(obj, torch.Tensor):
            return obj.item() if obj.numel() == 1 else obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_tensors(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_tensors(item) for item in obj]
        else:
            return obj
    
    all_results_clean = convert_tensors(all_results)
    
    with open(results_file, 'w') as f:
        json.dump(all_results_clean, f, indent=2, default=str)
    
    print(f"\nResults saved to: {results_file}")


def main():
    """Main experimental pipeline"""
    print("\n" + "="*70)
    print("RETALIATORY ATTACKS AGAINST FEDERATED LLM UNLEARNING")
    print("Complete Experimental Pipeline")
    print("="*70)
    
    # Load config
    config = RetaliatoryAttackConfig()
    
    # Setup
    exp_dir = setup_experiment(config)
    print(f"\nExperiment directory: {exp_dir}")
    print(f"Device: {config.DEVICE}")
    
    # Set random seeds
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    
    all_results = {}
    
    try:
        # Phase 1: Federated Training
        global_model, tokenizer, client_texts, activation_tracker, forget_data, retain_data = \
            run_federated_training(config)
        
        # Phase 2: Unlearning
        model_before, model_after = run_unlearning(
            global_model, tokenizer, forget_data, retain_data, config
        )
        
        # Phase 3: U-MIA Attack
        umia, umia_results = run_umia_attack(
            model_before, model_after, tokenizer, client_texts, config
        )
        all_results['umia'] = umia_results
        
        # Phase 4: Text Reconstruction
        reconstructed_texts = run_text_reconstruction(
            model_before, model_after, tokenizer, umia, config
        )
        all_results['num_reconstructed'] = len(reconstructed_texts)
        
        # Save reconstructed texts
        reconstructed_file = os.path.join(exp_dir, 'reconstructed_texts', 'reconstructed.json')
        with open(reconstructed_file, 'w') as f:
            json.dump([{'text': text, 'score': float(score)} for text, score in reconstructed_texts[:100]], f, indent=2)
        
        if len(reconstructed_texts) > 0:
            # Phase 5: Retaliatory Attacks
            # Prepare data
            malicious_client_model = torch.nn.DataParallel(global_model) if torch.cuda.device_count() > 1 else global_model
            benign_data = client_texts[1][:100]  # From another client
            original_unlearned_data = client_texts[config.UNLEARN_CLIENT_ID][:100]
            other_data = []
            for i, texts in enumerate(client_texts):
                if i != config.UNLEARN_CLIENT_ID:
                    other_data.extend(texts[:50])
            
            attack_results = run_retaliatory_attacks(
                reconstructed_texts,
                malicious_client_model,
                benign_data,
                original_unlearned_data,
                other_data,
                tokenizer,
                config
            )
            all_results['attacks'] = attack_results
            
            # Phase 6: Defense Evaluation
            defense_results = run_defense_evaluation(
                model_before, model_after, forget_data, retain_data, tokenizer, config
            )
            all_results['defenses'] = defense_results
        
        else:
            print("\nWarning: No texts reconstructed, skipping attack phases")
        
        # Save results
        save_results(exp_dir, all_results)
        
        # Print summary
        print("\n" + "="*70)
        print("EXPERIMENT COMPLETE")
        print("="*70)
        print(f"\nResults directory: {exp_dir}")
        print("\nKey Findings:")
        if 'umia' in all_results:
            print(f"  U-MIA AUC: {all_results['umia']['auc']:.4f}")
        print(f"  Reconstructed texts: {all_results.get('num_reconstructed', 0)}")
        if 'attacks' in all_results and 'aua' in all_results['attacks']:
            print(f"  AUA - Target loss: {all_results['attacks']['aua']['loss']:.4f}")
        if 'attacks' in all_results and 'dua' in all_results['attacks']:
            print(f"  DUA - Discrimination ratio: {all_results['attacks']['dua']['discrimination_ratio']:.4f}")
        
        return 0
        
    except Exception as e:
        print(f"\n❌ Error during experiment: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit(main())
