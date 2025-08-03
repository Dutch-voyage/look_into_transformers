import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List, Dict, Tuple
import pickle
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttentionVisualizer:
    def __init__(self, model_name: str, model_path: str, save_dir: str = "attention_matrices"):
        self.model_name = model_name
        self.model_path = model_path
        self.save_dir = save_dir
        self.attention_matrices = []
        self.attention_hooks = []
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Load model and tokenizer
        self.model = AutoModelForCausalLM.from_pretrained(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Get layer names for attention layers
        self.attention_layer_names = []
        self._find_attention_layers()
        
    def _find_attention_layers(self):
        """Find all attention layers in the model"""
        for name, module in self.model.named_modules():
            if any(keyword in name.lower() for keyword in ['attention', 'attn', 'selfattn', 'self_attn']):
                if hasattr(module, 'forward') and 'attention' in str(type(module)).lower():
                    self.attention_layer_names.append(name)
                    logger.info(f"Found attention layer: {name}")
    
    def _attention_hook_fn(self, layer_name: str):
        """Create hook function to capture attention weights"""
        def hook_fn(module, input, output):
            # For different model architectures, we need to handle different attention formats
            if isinstance(output, tuple):
                # Some models return (output, attention_weights)
                if len(output) > 1 and output[1] is not None:
                    attention_weights = output[1]
                else:
                    # Try to get attention from module attributes
                    attention_weights = getattr(module, 'attention_weights', None)
                    if attention_weights is None:
                        attention_weights = getattr(module, 'attn_weights', None)
            else:
                # For models where attention is an attribute of the module
                attention_weights = getattr(module, 'attention_weights', None)
                if attention_weights is None:
                    attention_weights = getattr(module, 'attn_weights', None)
            
            if attention_weights is not None:
                # Handle different attention weight formats
                if isinstance(attention_weights, torch.Tensor):
                    # Shape: [batch_size, num_heads, seq_len, seq_len]
                    if len(attention_weights.shape) == 4:
                        batch_size, num_heads, seq_len, _ = attention_weights.shape
                        for head_idx in range(num_heads):
                            attention_matrix = attention_weights[0, head_idx].detach().cpu().numpy()
                            self.attention_matrices.append({
                                'layer_name': layer_name,
                                'head_idx': head_idx,
                                'attention_matrix': attention_matrix,
                                'seq_len': seq_len,
                                'timestamp': datetime.now().isoformat()
                            })
                elif isinstance(attention_weights, (list, tuple)):
                    # Handle case where attention is returned as list of tensors
                    for head_idx, attn_tensor in enumerate(attention_weights):
                        if torch.is_tensor(attn_tensor) and len(attn_tensor.shape) >= 2:
                            attention_matrix = attn_tensor[0].detach().cpu().numpy()
                            self.attention_matrices.append({
                                'layer_name': layer_name,
                                'head_idx': head_idx,
                                'attention_matrix': attention_matrix,
                                'seq_len': attention_matrix.shape[0],
                                'timestamp': datetime.now().isoformat()
                            })
        
        return hook_fn
    
    def register_attention_hooks(self):
        """Register hooks for all attention layers"""
        for name, module in self.model.named_modules():
            if name in self.attention_layer_names:
                hook = module.register_forward_hook(self._attention_hook_fn(name))
                self.attention_hooks.append(hook)
                logger.info(f"Registered attention hook for: {name}")
    
    def remove_attention_hooks(self):
        """Remove all attention hooks"""
        for hook in self.attention_hooks:
            hook.remove()
        self.attention_hooks.clear()
        logger.info("All attention hooks removed")
    
    def save_attention_matrices(self, input_text: str, filename_prefix: str = None):
        """Generate attention matrices for input text and save to files"""
        if not filename_prefix:
            filename_prefix = f"{self.model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        # Tokenize input
        inputs = self.tokenizer(input_text, return_tensors="pt", add_special_tokens=True)
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        # Clear previous attention matrices
        self.attention_matrices.clear()
        
        # Register hooks
        self.register_attention_hooks()
        
        try:
            with torch.no_grad():
                # Forward pass to generate attention matrices
                outputs = self.model(**inputs, output_attentions=True)
                
                # Extract attention from outputs if available
                if hasattr(outputs, 'attentions') and outputs.attentions:
                    for layer_idx, attention_layer in enumerate(outputs.attentions):
                        batch_size, num_heads, seq_len, _ = attention_layer.shape
                        for head_idx in range(num_heads):
                            attention_matrix = attention_layer[0, head_idx].cpu().numpy()
                            self.attention_matrices.append({
                                'layer_name': f'layer_{layer_idx}',
                                'head_idx': head_idx,
                                'attention_matrix': attention_matrix,
                                'seq_len': seq_len,
                                'tokens': tokens,
                                'input_text': input_text,
                                'timestamp': datetime.now().isoformat()
                            })
                
                # Also save any attention matrices captured by hooks
                self._save_attention_matrices_to_files(tokens, filename_prefix)
                
        finally:
            # Always remove hooks
            self.remove_attention_hooks()
        
        logger.info(f"Saved {len(self.attention_matrices)} attention matrices to {self.save_dir}")
        return self.attention_matrices
    
    def _save_attention_matrices_to_files(self, tokens: List[str], filename_prefix: str):
        """Save attention matrices to local files"""
        # Save as numpy arrays
        npy_dir = os.path.join(self.save_dir, filename_prefix, "npy")
        os.makedirs(npy_dir, exist_ok=True)
        
        # Save as images
        img_dir = os.path.join(self.save_dir, filename_prefix, "images")
        os.makedirs(img_dir, exist_ok=True)
        
        # Save metadata
        metadata = {
            'model_name': self.model_name,
            'input_text': self.attention_matrices[0]['input_text'] if self.attention_matrices else "",
            'tokens': tokens,
            'num_layers': len(set([m['layer_name'] for m in self.attention_matrices])),
            'num_heads': len(set([m['head_idx'] for m in self.attention_matrices]))
        }
        
        with open(os.path.join(self.save_dir, filename_prefix, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)
        
        # Process each attention matrix
        for idx, matrix_data in enumerate(self.attention_matrices):
            layer_name = matrix_data['layer_name']
            head_idx = matrix_data['head_idx']
            attention_matrix = matrix_data['attention_matrix']
            
            # Save as .npy file
            npy_filename = f"{layer_name}_head_{head_idx}.npy"
            npy_path = os.path.join(npy_dir, npy_filename)
            np.save(npy_path, attention_matrix)
            
            # Save as heatmap image
            img_filename = f"{layer_name}_head_{head_idx}.png"
            img_path = os.path.join(img_dir, img_filename)
            self._save_attention_heatmap(attention_matrix, tokens, img_path, 
                                       title=f"Attention: {layer_name}, Head {head_idx}")
        
        # Create combined visualization
        self._create_combined_visualization(tokens, filename_prefix)
    
    def _save_attention_heatmap(self, attention_matrix: np.ndarray, tokens: List[str], 
                               filepath: str, title: str = "Attention Matrix"):
        """Save attention matrix as a heatmap image"""
        plt.figure(figsize=(12, 10))
        
        # Create heatmap
        sns.heatmap(
            attention_matrix,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='Blues',
            cbar=True,
            square=True,
            fmt='.2f',
            cbar_kws={'shrink': 0.8}
        )
        
        plt.title(title, fontsize=14, pad=20)
        plt.xlabel('Key Tokens', fontsize=12)
        plt.ylabel('Query Tokens', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _create_combined_visualization(self, tokens: List[str], filename_prefix: str):
        """Create a combined visualization of all attention heads in a layer"""
        if not self.attention_matrices:
            return
        
        # Group by layer
        layer_groups = {}
        for matrix_data in self.attention_matrices:
            layer_name = matrix_data['layer_name']
            if layer_name not in layer_groups:
                layer_groups[layer_name] = []
            layer_groups[layer_name].append(matrix_data)
        
        # Create combined visualizations for each layer
        for layer_name, matrices in layer_groups.items():
            num_heads = len(matrices)
            if num_heads == 0:
                continue
                
            # Calculate grid size
            cols = min(8, num_heads)
            rows = (num_heads + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 4*rows))
            if rows == 1 and cols == 1:
                axes = [[axes]]
            elif rows == 1:
                axes = [axes]
            elif cols == 1:
                axes = [[ax] for ax in axes]
            
            for idx, matrix_data in enumerate(matrices):
                row = idx // cols
                col = idx % cols
                
                if row < rows and col < cols:
                    attention_matrix = matrix_data['attention_matrix']
                    head_idx = matrix_data['head_idx']
                    
                    sns.heatmap(
                        attention_matrix,
                        xticklabels=tokens if len(tokens) <= 10 else [],
                        yticklabels=tokens if len(tokens) <= 10 else [],
                        cmap='Blues',
                        cbar=True,
                        square=True,
                        ax=axes[row][col]
                    )
                    axes[row][col].set_title(f'Head {head_idx}')
                    axes[row][col].tick_params(axis='x', rotation=45)
            
            # Hide empty subplots
            for idx in range(num_heads, rows * cols):
                row = idx // cols
                col = idx % cols
                if row < rows and col < cols:
                    axes[row][col].set_visible(False)
            
            plt.suptitle(f'All Attention Heads: {layer_name}', fontsize=16)
            plt.tight_layout()
            
            combined_path = os.path.join(
                self.save_dir, filename_prefix, "images", 
                f"{layer_name}_all_heads.png"
            )
            plt.savefig(combined_path, dpi=300, bbox_inches='tight')
            plt.close()

# Usage example
if __name__ == "__main__":
    model_name = "Qwen2.5-0.5B"
    model_path = "/home/yyx/RL/models/Qwen2.5-0.5B"
    
    # Create visualizer
    visualizer = AttentionVisualizer(model_name, model_path)
    
    # Test with input text
    test_text = "The cat sat on the mat."
    attention_matrices = visualizer.save_attention_matrices(test_text)
    
    print(f"Generated {len(attention_matrices)} attention matrices")
    print(f"Files saved to: {visualizer.save_dir}")