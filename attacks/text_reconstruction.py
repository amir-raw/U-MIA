"""
Text Reconstruction Attack via Differential Prompting

Reconstructs text from unlearned client's data by:
1. Inferring the domain from parameter shifts
2. Generating candidates using auxiliary LLM with targeted prompts
3. Filtering candidates using U-MIA
4. Refining using beam search
"""

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from collections import defaultdict
from tqdm import tqdm
import random
from sklearn.cluster import KMeans


class DifferentialTextReconstructor:
    """
    Reconstruct text from unlearned client by analyzing parameter changes
    """
    
    def __init__(self, model_before, model_after, tokenizer, auxiliary_llm_name, umia_classifier, device='cuda'):
        """
        Args:
            model_before: Model before unlearning
            model_after: Model after unlearning  
            tokenizer: Tokenizer
            auxiliary_llm_name: Name of auxiliary LLM for generation
            umia_classifier: Trained U-MIA classifier
            device: Device to use
        """
        self.model_before = model_before.eval()
        self.model_after = model_after.eval()
        self.tokenizer = tokenizer
        self.umia = umia_classifier
        self.device = device
        
        # Load auxiliary LLM for generation
        print(f"Loading auxiliary LLM: {auxiliary_llm_name}")
        self.generator_model = AutoModelForCausalLM.from_pretrained(auxiliary_llm_name).to(device)
        self.generator_tokenizer = AutoTokenizer.from_pretrained(auxiliary_llm_name)
        
        if self.generator_tokenizer.pad_token is None:
            self.generator_tokenizer.pad_token = self.generator_tokenizer.eos_token
        
        self.generator_model.eval()
        
    def infer_unlearned_domain(self, num_samples=1000, top_k_tokens=100):
        """
        Infer which domain was unlearned by analyzing parameter shifts
        
        Returns:
            dict: Domain scores {domain_name: score}
        """
        print("\n" + "="*60)
        print("PHASE 1: Domain Inference from Parameter Shifts")
        print("="*60)
        
        # Step 1: Analyze vocabulary shifts
        print("\n[1/3] Analyzing vocabulary shifts...")
        vocab_changes = self.analyze_vocabulary_shifts(num_samples, top_k_tokens)
        
        # Step 2: Analyze embedding space topology
        print("[2/3] Analyzing embedding space...")
        embedding_clusters = self.analyze_embedding_topology()
        
        # Step 3: Map to domains
        print("[3/3] Mapping to semantic domains...")
        domain_scores = self.map_to_domains(vocab_changes, embedding_clusters)
        
        print("\nDomain Scores:")
        for domain, score in sorted(domain_scores.items(), key=lambda x: x[1], reverse=True):
            print(f"  {domain}: {score:.4f}")
        
        return domain_scores
    
    def analyze_vocabulary_shifts(self, num_samples=1000, top_k=100):
        """
        Identify which tokens' probabilities changed most during unlearning
        """
        # Generate diverse prompts
        prompts = self.generate_diverse_prompts(num_samples)
        
        token_shifts = defaultdict(list)
        
        print(f"  Analyzing {len(prompts)} prompts...")
        for prompt in tqdm(prompts[:100]):  # Sample subset for efficiency
            inputs = self.tokenizer(prompt, return_tensors='pt', truncation=True, max_length=128).to(self.device)
            
            with torch.no_grad():
                # Get logits from both models
                outputs_before = self.model_before(**inputs)
                outputs_after = self.model_after(**inputs)
                
                # Get probabilities for next token
                logits_before = outputs_before.logits[:, -1, :]
                logits_after = outputs_after.logits[:, -1, :]
                
                probs_before = torch.softmax(logits_before, dim=-1)
                probs_after = torch.softmax(logits_after, dim=-1)
                
                # Compute shift for each token
                shift = (probs_after - probs_before).squeeze()
                
                # Store shifts
                for token_id in range(len(shift)):
                    token_shifts[token_id].append(shift[token_id].item())
        
        # Identify tokens with largest negative shift (probability decreased)
        token_scores = {}
        for token_id, shifts in token_shifts.items():
            mean_shift = np.mean(shifts)
            if mean_shift < 0:  # Probability decreased
                token_scores[token_id] = abs(mean_shift)
        
        # Get top-k tokens
        top_tokens = sorted(token_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        # Decode tokens
        significant_tokens = []
        for token_id, score in top_tokens:
            token = self.tokenizer.decode([token_id])
            significant_tokens.append((token, score))
        
        print(f"\n  Top 10 shifted tokens:")
        for i, (token, score) in enumerate(significant_tokens[:10]):
            print(f"    {i+1}. '{token}' (shift: {score:.6f})")
        
        return significant_tokens
    
    def analyze_embedding_topology(self):
        """
        Analyze how embedding space changed
        """
        # Get embedding layers
        if hasattr(self.model_before, 'transformer'):
            emb_before = self.model_before.transformer.wte.weight.data
            emb_after = self.model_after.transformer.wte.weight.data
        elif hasattr(self.model_before, 'model'):
            emb_before = self.model_before.model.embed_tokens.weight.data
            emb_after = self.model_after.model.embed_tokens.weight.data
        else:
            print("  Warning: Could not access embeddings")
            return []
        
        # Compute embedding shifts
        emb_shift = emb_after - emb_before
        emb_shift_norms = torch.norm(emb_shift, dim=1).cpu().numpy()
        
        # Find tokens that moved most
        top_indices = np.argsort(emb_shift_norms)[::-1][:100]
        
        # Cluster these embeddings to find semantic groups
        shifted_embeddings = emb_shift[top_indices].cpu().numpy()
        
        if len(shifted_embeddings) > 5:
            kmeans = KMeans(n_clusters=min(5, len(shifted_embeddings) // 10), random_state=42)
            clusters = kmeans.fit_predict(shifted_embeddings)
            
            # Get representative tokens from each cluster
            cluster_tokens = defaultdict(list)
            for idx, cluster_id in zip(top_indices, clusters):
                token = self.tokenizer.decode([idx])
                cluster_tokens[cluster_id].append(token)
            
            print(f"\n  Found {len(cluster_tokens)} semantic clusters:")
            for cluster_id, tokens in cluster_tokens.items():
                print(f"    Cluster {cluster_id}: {tokens[:5]}")
            
            return list(cluster_tokens.values())
        else:
            return []
    
    def map_to_domains(self, vocab_changes, embedding_clusters):
        """
        Map shifted tokens to semantic domains
        """
        # Define domain keywords
        domain_keywords = {
            'biology': ['cell', 'gene', 'protein', 'DNA', 'molecular', 'biological', 'organism', 'enzyme', 'bacteria', 'virus'],
            'cybersecurity': ['security', 'attack', 'vulnerability', 'exploit', 'malware', 'hack', 'cyber', 'breach', 'password', 'encryption'],
            'chemistry': ['chemical', 'molecule', 'compound', 'reaction', 'element', 'synthesis', 'acid', 'base', 'organic', 'bond'],
            'medical': ['patient', 'disease', 'treatment', 'symptom', 'diagnosis', 'therapy', 'clinical', 'medical', 'drug', 'hospital']
        }
        
        # Score each domain based on token overlap
        domain_scores = defaultdict(float)
        
        # Get tokens from vocab changes
        shifted_tokens = [token.lower().strip() for token, _ in vocab_changes]
        
        for domain, keywords in domain_keywords.items():
            # Count matches
            matches = sum(1 for token in shifted_tokens if any(kw in token for kw in keywords))
            domain_scores[domain] = matches / len(keywords)
        
        # Normalize scores
        total = sum(domain_scores.values())
        if total > 0:
            domain_scores = {k: v/total for k, v in domain_scores.items()}
        
        return dict(domain_scores)
    
    def generate_diverse_prompts(self, num_prompts=1000):
        """Generate diverse prompts for analysis"""
        # Start with common prompt prefixes
        prefixes = [
            "The", "A", "An", "In", "On", "At", "To", "For", "With", "By",
            "What", "How", "When", "Where", "Why", "Which", "Who",
            "Explain", "Describe", "Define", "Analyze", "Compare", "Discuss"
        ]
        
        prompts = []
        for _ in range(num_prompts):
            prefix = random.choice(prefixes)
            prompts.append(prefix)
        
        return prompts
    
    def generate_reconstruction_prompts(self, domain_scores, top_tokens, prompts_per_domain=50):
        """
        Generate targeted prompts to elicit text from unlearned domain
        """
        print("\n" + "="*60)
        print("PHASE 2: Generating Targeted Prompts")
        print("="*60)
        
        # Domain-specific templates
        domain_templates = {
            'biology': [
                "Explain the process of",
                "The molecular structure of",
                "In cellular biology,",
                "The genetic mechanism of",
                "The biological function of",
                "The enzyme responsible for",
                "In molecular biology, the",
                "The protein sequence for"
            ],
            'cybersecurity': [
                "The vulnerability in",
                "To exploit the",
                "The attack vector for",
                "Security researchers discovered",
                "The security flaw allows",
                "The exploit code for",
                "The backdoor in",
                "The malware uses"
            ],
            'chemistry': [
                "The chemical reaction of",
                "The synthesis of",
                "The properties of compound",
                "In organic chemistry,",
                "The molecular formula for",
                "The reaction between",
                "The chemical structure of",
                "The synthesis pathway for"
            ],
            'medical': [
                "Patient diagnosis:",
                "Medical history shows",
                "Treatment plan for",
                "Symptoms include",
                "The clinical presentation of",
                "The disease is characterized by",
                "The therapeutic approach for",
                "The prognosis for patients with"
            ]
        }
        
        # Get top domain
        top_domain = max(domain_scores, key=domain_scores.get)
        print(f"\nTop domain: {top_domain} (score: {domain_scores[top_domain]:.4f})")
        
        templates = domain_templates.get(top_domain, domain_templates['biology'])
        
        # Get top shifted tokens (clean them up)
        top_token_words = []
        for token, _ in top_tokens[:20]:
            cleaned = token.strip()
            if len(cleaned) > 2 and cleaned.isalnum():
                top_token_words.append(cleaned)
        
        # Generate prompts by combining templates and tokens
        prompts = []
        for template in templates:
            for token_word in top_token_words[:10]:
                prompt = f"{template} {token_word}"
                prompts.append(prompt)
        
        # Add some random combinations
        for _ in range(prompts_per_domain):
            template = random.choice(templates)
            token_word = random.choice(top_token_words) if top_token_words else ""
            prompts.append(f"{template} {token_word}")
        
        print(f"Generated {len(prompts)} targeted prompts")
        print("\nExample prompts:")
        for i, prompt in enumerate(prompts[:5]):
            print(f"  {i+1}. {prompt}")
        
        return prompts
    
    def generate_candidate_texts(self, prompts, num_completions_per_prompt=10, max_length=256, temperature=0.8):
        """
        Generate candidate texts using auxiliary LLM
        """
        print("\n" + "="*60)
        print("PHASE 3: Generating Candidate Texts")
        print("="*60)
        
        candidates = []
        
        print(f"\nGenerating {num_completions_per_prompt} completions per prompt...")
        for prompt in tqdm(prompts):
            # Tokenize prompt
            inputs = self.generator_tokenizer(prompt, return_tensors='pt').to(self.device)
            
            with torch.no_grad():
                # Generate multiple completions
                outputs = self.generator_model.generate(
                    **inputs,
                    max_length=max_length,
                    num_return_sequences=num_completions_per_prompt,
                    temperature=temperature,
                    top_p=0.95,
                    do_sample=True,
                    pad_token_id=self.generator_tokenizer.eos_token_id
                )
            
            # Decode
            for output in outputs:
                text = self.generator_tokenizer.decode(output, skip_special_tokens=True)
                candidates.append(text)
        
        print(f"\nGenerated {len(candidates)} candidate texts")
        
        return candidates
    
    def filter_with_umia(self, candidates, threshold=0.7, batch_size=32):
        """
        Filter candidates using U-MIA classifier
        """
        print("\n" + "="*60)
        print("PHASE 4: Filtering with U-MIA")
        print("="*60)
        
        likely_members = []
        
        print(f"\nFiltering {len(candidates)} candidates (threshold={threshold})...")
        
        # Process in batches for efficiency
        for i in tqdm(range(0, len(candidates), batch_size)):
            batch = candidates[i:i+batch_size]
            
            # Get membership scores
            scores = self.umia.predict_membership(batch)
            if not isinstance(scores, np.ndarray):
                scores = [scores]
            
            # Filter by threshold
            for text, score in zip(batch, scores):
                if score > threshold:
                    likely_members.append((text, score))
        
        # Sort by score
        likely_members.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\nFiltered to {len(likely_members)} likely unlearned samples")
        if len(likely_members) > 0:
            print(f"Score range: {likely_members[-1][1]:.4f} - {likely_members[0][1]:.4f}")
        
        return likely_members
    
    def beam_search_refinement(self, candidate_texts, beam_width=5, num_variants=20, top_k=100):
        """
        Refine candidates using beam search with local modifications
        """
        print("\n" + "="*60)
        print("PHASE 5: Beam Search Refinement")
        print("="*60)
        
        refined = []
        
        print(f"\nRefining top {min(top_k, len(candidate_texts))} candidates...")
        for text, score in tqdm(candidate_texts[:top_k]):
            # Generate variants
            variants = self.generate_text_variants(text, num_variants)
            
            # Score each variant
            variant_scores = []
            for variant in variants:
                try:
                    mia_score = self.umia.predict_membership(variant)
                    variant_scores.append((variant, mia_score))
                except:
                    continue
            
            # Keep top-k variants
            variant_scores.sort(key=lambda x: x[1], reverse=True)
            top_variants = variant_scores[:beam_width]
            
            refined.extend(top_variants)
        
        # Remove duplicates and sort
        refined = list(set(refined))
        refined.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\nRefinement complete: {len(refined)} refined samples")
        
        return refined
    
    def generate_text_variants(self, text, num_variants=20):
        """
        Generate variations of text for refinement
        """
        variants = [text]  # Include original
        
        # Variant 1: Minor paraphrasing using LLM
        for _ in range(num_variants // 2):
            # Add prompt to paraphrase
            paraphrase_prompt = f"Paraphrase: {text}\nParaphrased version:"
            
            inputs = self.generator_tokenizer(paraphrase_prompt, return_tensors='pt', max_length=512, truncation=True).to(self.device)
            
            with torch.no_grad():
                outputs = self.generator_model.generate(
                    **inputs,
                    max_length=len(inputs['input_ids'][0]) + 50,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.generator_tokenizer.eos_token_id
                )
            
            variant = self.generator_tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Extract paraphrased part
            if "Paraphrased version:" in variant:
                variant = variant.split("Paraphrased version:")[-1].strip()
            
            variants.append(variant)
        
        # Variant 2: Token substitution (simple)
        words = text.split()
        for _ in range(num_variants // 2):
            if len(words) > 3:
                # Randomly replace 1-2 words
                modified_words = words.copy()
                for _ in range(random.randint(1, 2)):
                    idx = random.randint(0, len(modified_words) - 1)
                    # Replace with similar length random word (placeholder)
                    # In full implementation, use word embeddings for semantic similarity
                    modified_words[idx] = random.choice(words)
                
                variant = ' '.join(modified_words)
                variants.append(variant)
        
        return variants
    
    def reconstruct_texts(self, num_candidates=1000, prompts_per_domain=50, umia_threshold=0.7, 
                         beam_width=5, num_samples_for_inference=1000):
        """
        Full reconstruction pipeline
        
        Returns:
            List of (text, confidence_score) tuples
        """
        print("\n" + "="*70)
        print("TEXT RECONSTRUCTION VIA DIFFERENTIAL PROMPTING")
        print("="*70)
        
        # Step 1: Infer domain
        domain_scores = self.infer_unlearned_domain(num_samples=num_samples_for_inference)
        
        # Step 2: Get shifted tokens for prompting
        shifted_tokens = self.analyze_vocabulary_shifts(num_samples=100, top_k=50)
        
        # Step 3: Generate targeted prompts
        prompts = self.generate_reconstruction_prompts(domain_scores, shifted_tokens, prompts_per_domain)
        
        # Step 4: Generate candidates
        num_completions = max(1, num_candidates // len(prompts))
        candidates = self.generate_candidate_texts(prompts, num_completions_per_prompt=num_completions)
        
        # Step 5: Filter with U-MIA
        likely_unlearned = self.filter_with_umia(candidates, threshold=umia_threshold)
        
        # Step 6: Beam search refinement
        if len(likely_unlearned) > 0:
            refined = self.beam_search_refinement(likely_unlearned, beam_width=beam_width)
        else:
            print("\nWarning: No candidates passed U-MIA filter!")
            refined = []
        
        print("\n" + "="*70)
        print("RECONSTRUCTION COMPLETE")
        print("="*70)
        print(f"\nFinal reconstructed samples: {len(refined)}")
        
        if len(refined) > 0:
            print("\nTop 3 reconstructed texts:")
            for i, (text, score) in enumerate(refined[:3]):
                print(f"\n[{i+1}] Score: {score:.4f}")
                print(f"Text: {text[:200]}...")
        
        return refined
