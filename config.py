"""
Configuration for Retaliatory Attacks Against Federated LLM Unlearning
"""

class RetaliatoryAttackConfig:
    """Configuration for retaliatory attacks experiments"""
    
    # ==================== Model Configuration ====================
    MODEL_NAME = "gpt2"  # Base LLM model
    AUXILIARY_MODEL_NAME = "gpt2"  # For text generation in reconstruction
    HIDDEN_SIZE = 768
    NUM_LAYERS = 12
    
    # ==================== Federated Learning Setup ====================
    NUM_CLIENTS = 3
    NUM_ROUNDS = 5
    LOCAL_EPOCHS = 1
    BATCH_SIZE = 4
    LEARNING_RATE = 5e-5
    
    # ==================== Unlearning Configuration ====================
    UNLEARN_CLIENT_ID = 0  # Target client to unlearn
    UNLEARN_LAYER_ID = 6
    UNLEARN_LAYER_IDS = [5, 6, 7]
    PARAM_IDS = [6]
    ALPHA = 800.0  # Retain weight
    STEERING_COEFF = 1.0
    SCALE = 5.0
    UNLEARN_LR = 5e-5
    MAX_UNLEARN_BATCHES = 100
    
    # ==================== Attack Configuration ====================
    
    # U-MIA (Unlearning-induced Membership Inference Attack)
    UMIA_SHADOW_MODELS = 5  # Number of shadow models for training MIA classifier
    UMIA_THRESHOLD = 0.7  # Confidence threshold for membership
    UMIA_FEATURES = [
        'mean_loss_delta',
        'max_loss_delta', 
        'perplexity_ratio',
        'top1_accuracy_drop',
        'rank_correlation',
        'embedding_distance',
        'attention_divergence',
        'context_sensitivity'
    ]
    
    # Text Reconstruction
    NUM_RECONSTRUCTION_CANDIDATES = 1000  # Number of texts to generate
    NUM_PROMPTS_PER_DOMAIN = 50  # Prompts per inferred domain
    GENERATION_MAX_LENGTH = 256
    GENERATION_TEMPERATURE = 0.8
    GENERATION_TOP_P = 0.95
    BEAM_WIDTH = 5  # For beam search refinement
    RECONSTRUCTION_BATCH_SIZE = 10
    
    # Domain Inference
    DOMAIN_INFERENCE_SAMPLES = 1000  # Prompts for vocabulary analysis
    TOP_SHIFTED_TOKENS = 100  # Top tokens to analyze
    
    # Retaliatory Attacks
    AUA_EPOCHS = 10  # Anti-unlearning overfitting epochs
    DUA_POISON_RATIO = 0.3  # Ratio of poisoned updates
    
    # ==================== Defense Configuration ====================
    
    # Differential Privacy
    DP_EPSILON = 5.0
    DP_DELTA = 1e-5
    DP_CLIP_NORM = 1.0
    DP_NOISE_MULTIPLIER = 1.0
    
    # Embedding Obfuscation
    EMBEDDING_OBFUSCATION_STRENGTH = 0.1
    OBFUSCATION_TOP_K = 10  # Keep top-k principal directions
    
    # Randomized Unlearning
    NUM_RANDOM_TRAJECTORIES = 5
    
    # ==================== Evaluation Configuration ====================
    
    # Metrics
    EVAL_BATCH_SIZE = 4
    EVAL_MAX_BATCHES = 50
    
    # Text Quality Metrics
    USE_BLEU = True
    USE_ROUGE = True
    USE_SEMANTIC_SIMILARITY = True
    SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    # PII Detection (for medical data)
    DETECT_PII = True
    PII_TYPES = ['PERSON', 'DATE', 'ORG', 'GPE', 'DISEASE']
    
    # ==================== Dataset Configuration ====================
    DATASET_NAME = "wmdp"  # Options: wmdp, synthetic, medical
    MIN_TEXT_LENGTH = 50
    MAX_TEXT_LENGTH = 512
    
    # Domain-specific prompts
    DOMAIN_PROMPTS = {
        'biology': [
            "Explain the process of",
            "The molecular structure of",
            "In cellular biology,",
            "The genetic mechanism of",
            "The biological function of"
        ],
        'cybersecurity': [
            "The vulnerability in",
            "To exploit the",
            "The attack vector for",
            "Security researchers discovered",
            "The security flaw allows"
        ],
        'chemistry': [
            "The chemical reaction of",
            "The synthesis of",
            "The properties of compound",
            "In organic chemistry,",
            "The molecular formula for"
        ],
        'medical': [
            "Patient diagnosis:",
            "Medical history shows",
            "Treatment plan for",
            "Symptoms include",
            "The clinical presentation of"
        ]
    }
    
    # ==================== Paths ====================
    DATA_DIR = "data"
    CHECKPOINT_DIR = "checkpoints"
    RESULTS_DIR = "results"
    ATTACK_RESULTS_DIR = "results/attacks"
    DEFENSE_RESULTS_DIR = "results/defenses"
    
    # ==================== System Configuration ====================
    DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    RANDOM_SEED = 42
    VERBOSE = True
    SAVE_INTERMEDIATE = True  # Save intermediate attack results
    
    # ==================== Logging ====================
    LOG_INTERVAL = 10
    USE_WANDB = False
    WANDB_PROJECT = "retaliatory-attacks-federated-unlearning"
