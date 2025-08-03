import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM
import json

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AttentionMatrixExtractor:
    def __init__(self, model_name: str, model_path: str, save_dir: str = "attention_matrices"):
        self.model_name = model_name
        self.model_path = model_path
        self.save_dir = save_dir
        
        # Create save directory with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = os.path.join(save_dir, f"{model_name}_{timestamp}")
        os.makedirs(self.session_dir, exist_ok=True)
        
        # Load model and tokenizer
        logger.info(f"Loading model: {model_name}")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            output_attentions=True,  # Explicitly request attention outputs
            return_dict=True
        ).to("cuda:1")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
    def extract_and_save_attention_matrices(self, input_text: str, filename_prefix: str = None):
        """Extract attention matrices for all layers and save to local files"""
        if not filename_prefix:
            filename_prefix = "attention"
            
        # Tokenize input
        inputs = self.tokenizer(input_text, return_tensors="pt", add_special_tokens=True).to("cuda:1")
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0], skip_special_tokens=True)
        
        logger.info(f"Processing input: '{input_text}'")
        logger.info(f"Tokens: {tokens}")
        logger.info(f"Sequence length: {len(tokens)}")
        
        # Forward pass to get attention matrices
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # Extract attention matrices
        attention_matrices = []
        if hasattr(outputs, 'attentions') and outputs.attentions:
            for layer_idx, attention_tensor in enumerate(outputs.attentions):
                # attention_tensor shape: [batch_size, num_heads, seq_len, seq_len]
                batch_size, num_heads, seq_len, _ = attention_tensor.shape
                
                # Extract each head's attention matrix
                for head_idx in range(num_heads):
                    attention_matrix = attention_tensor[0, head_idx].cpu().numpy()
                    
                    matrix_data = {
                        'layer_index': layer_idx,
                        'head_index': head_idx,
                        'attention_matrix': attention_matrix,
                        'tokens': tokens,
                        'input_text': input_text,
                        'sequence_length': seq_len
                    }
                    attention_matrices.append(matrix_data)
                    
                    # Save individual matrix files
                    self._save_individual_matrix(matrix_data, filename_prefix)
        
        # Save summary information
        self._save_summary(attention_matrices, tokens, input_text, filename_prefix)
        
        # Create visualizations
        self._create_visualizations(attention_matrices, tokens, filename_prefix)
        
        logger.info(f"Total attention matrices extracted: {len(attention_matrices)}")
        logger.info(f"All files saved to: {self.session_dir}")
        
        return attention_matrices
    
    def _save_individual_matrix(self, matrix_data: dict, filename_prefix: str):
        """Save individual attention matrix files"""
        layer_idx = matrix_data['layer_index']
        head_idx = matrix_data['head_index']
        attention_matrix = matrix_data['attention_matrix']
        
        # Create subdirectories
        npy_dir = os.path.join(self.session_dir, "npy_files")
        img_dir = os.path.join(self.session_dir, "images")
        os.makedirs(npy_dir, exist_ok=True)
        os.makedirs(img_dir, exist_ok=True)
        
        # Save as .npy file
        npy_filename = f"{filename_prefix}_layer{layer_idx}_head{head_idx}.npy"
        npy_path = os.path.join(npy_dir, npy_filename)
        np.save(npy_path, attention_matrix)
        
        # Save as text file for easy inspection
        txt_filename = f"{filename_prefix}_layer{layer_idx}_head{head_idx}.txt"
        txt_path = os.path.join(npy_dir, txt_filename)
        np.savetxt(txt_path, attention_matrix, fmt='%.6f')
        
        # Save as image
        img_filename = f"{filename_prefix}_layer{layer_idx}_head{head_idx}.png"
        img_path = os.path.join(img_dir, img_filename)
        self._create_attention_heatmap(matrix_data, img_path)
    
    def _create_attention_heatmap(self, matrix_data: dict, filepath: str):
        """Create and save attention heatmap"""
        attention_matrix = matrix_data['attention_matrix']
        tokens = matrix_data['tokens']
        layer_idx = matrix_data['layer_index']
        head_idx = matrix_data['head_index']
        
        plt.figure(figsize=(max(8, len(tokens)*0.8), max(6, len(tokens)*0.8)))
        
        # Create heatmap
        ax = sns.heatmap(
            attention_matrix,
            xticklabels=tokens,
            yticklabels=tokens,
            cmap='Blues',
            cbar=True,
            square=True,
            fmt='.2f',
            linewidths=0.5,
            cbar_kws={'shrink': 0.8, 'label': 'Attention Weight'}
        )
        
        plt.title(f'Attention Matrix - Layer {layer_idx}, Head {head_idx}', fontsize=14, pad=20)
        plt.xlabel('Key Tokens', fontsize=12)
        plt.ylabel('Query Tokens', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
    
    def _save_summary(self, attention_matrices: list, tokens: list, input_text: str, filename_prefix: str):
        """Save summary information about the attention matrices"""
        summary = {
            'model_name': self.model_name,
            'input_text': input_text,
            'tokens': tokens,
            'num_tokens': len(tokens),
            'total_matrices': len(attention_matrices),
            'num_layers': len(set([m['layer_index'] for m in attention_matrices])),
            'num_heads_per_layer': len([m for m in attention_matrices if m['layer_index'] == 0]),
            'matrix_shape': attention_matrices[0]['attention_matrix'].shape if attention_matrices else None,
            'extraction_timestamp': datetime.now().isoformat()
        }
        
        summary_path = os.path.join(self.session_dir, f"{filename_prefix}_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        # Also save as readable text
        txt_summary_path = os.path.join(self.session_dir, f"{filename_prefix}_summary.txt")
        with open(txt_summary_path, 'w') as f:
            f.write(f"Attention Matrices Summary\n")
            f.write(f"=========================\n\n")
            f.write(f"Model: {summary['model_name']}\n")
            f.write(f"Input: '{summary['input_text']}'\n")
            f.write(f"Tokens: {' '.join(summary['tokens'])}\n")
            f.write(f"Number of tokens: {summary['num_tokens']}\n")
            f.write(f"Total matrices: {summary['total_matrices']}\n")
            f.write(f"Layers: {summary['num_layers']}\n")
            f.write(f"Heads per layer: {summary['num_heads_per_layer']}\n")
            f.write(f"Matrix shape: {summary['matrix_shape']}\n")
            f.write(f"Saved at: {summary['extraction_timestamp']}\n")
    
    def _create_visualizations(self, attention_matrices: list, tokens: list, filename_prefix: str):
        """Create additional visualizations"""
        img_dir = os.path.join(self.session_dir, "images")
        
        # Group matrices by layer
        layer_matrices = {}
        for matrix_data in attention_matrices:
            layer_idx = matrix_data['layer_index']
            if layer_idx not in layer_matrices:
                layer_matrices[layer_idx] = []
            layer_matrices[layer_idx].append(matrix_data)
        
        # Create layer-wise combined visualizations
        for layer_idx, matrices in layer_matrices.items():
            num_heads = len(matrices)
            if num_heads == 0:
                continue
            
            # Calculate grid layout
            cols = min(8, num_heads)
            rows = (num_heads + cols - 1) // cols
            
            fig, axes = plt.subplots(rows, cols, figsize=(3*cols, 3*rows))
            if rows == 1 and cols == 1:
                axes = [[axes]]
            elif rows == 1:
                axes = [axes]
            elif cols == 1:
                axes = [[ax] for ax in axes]
            
            for head_idx, matrix_data in enumerate(matrices):
                row = head_idx // cols
                col = head_idx % cols
                
                if row < rows and col < cols:
                    attention_matrix = matrix_data['attention_matrix']
                    
                    sns.heatmap(
                        attention_matrix,
                        xticklabels=tokens if len(tokens) <= 8 else [],
                        yticklabels=tokens if len(tokens) <= 8 else [],
                        cmap='Blues',
                        cbar=True,
                        square=True,
                        ax=axes[row][col],
                        vmin=0,
                        vmax=1
                    )
                    axes[row][col].set_title(f'Head {head_idx}', fontsize=10)
                    axes[row][col].tick_params(axis='x', rotation=45)
            
            # Hide empty subplots
            for idx in range(num_heads, rows * cols):
                row = idx // cols
                col = idx % cols
                if row < rows and col < cols:
                    axes[row][col].set_visible(False)
            
            plt.suptitle(f'Layer {layer_idx} - All Attention Heads', fontsize=16)
            plt.tight_layout()
            
            combined_path = os.path.join(img_dir, f"{filename_prefix}_layer{layer_idx}_all_heads.png")
            plt.savefig(combined_path, dpi=300, bbox_inches='tight')
            plt.close()
        
        # Create average attention across heads for each layer
        for layer_idx, matrices in layer_matrices.items():
            if not matrices:
                continue
            
            # Calculate average attention
            all_heads = [m['attention_matrix'] for m in matrices]
            avg_attention = np.mean(all_heads, axis=0)
            
            plt.figure(figsize=(max(8, len(tokens)*0.8), max(6, len(tokens)*0.8)))
            sns.heatmap(
                avg_attention,
                xticklabels=tokens,
                yticklabels=tokens,
                cmap='Blues',
                cbar=True,
                square=True,
                fmt='.2f'
            )
            plt.title(f'Average Attention - Layer {layer_idx}', fontsize=14, pad=20)
            plt.xlabel('Key Tokens', fontsize=12)
            plt.ylabel('Query Tokens', fontsize=12)
            plt.xticks(rotation=45, ha='right')
            plt.yticks(rotation=0)
            plt.tight_layout()
            
            avg_path = os.path.join(img_dir, f"{filename_prefix}_layer{layer_idx}_average.png")
            plt.savefig(avg_path, dpi=300, bbox_inches='tight')
            plt.close()

# Usage example
if __name__ == "__main__":
    model_name = "Qwen2.5-0.5B"
    model_path = "/home/yyx/RL/models/Qwen2.5-0.5B"
    
    # Create extractor
    extractor = AttentionMatrixExtractor(model_name, model_path)
    
    # Test with different inputs
    test_inputs = [
        # "Hello world",
        "The cat sat on the mat",
        "Artificial intelligence will rule the world"
    ]
    
    for i, test_text in enumerate(test_inputs):
        logger.info(f"Processing test {i+1}: '{test_text}'")
        matrices = extractor.extract_and_save_attention_matrices(
            test_text, 
            filename_prefix=f"test_{i+1}"
        )
        print(f"Test {i+1}: Generated {len(matrices)} attention matrices")

    print("\nAll attention matrices saved successfully!")
    print(f"Check the directory: {extractor.session_dir}")