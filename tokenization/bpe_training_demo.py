"""
BPE (Byte Pair Encoding) Training from Scratch Demo

This script demonstrates how BPE tokenization is trained from scratch,
showing the iterative process of finding and merging the most frequent
character pairs to build a vocabulary.
"""

import re
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Set
import json

class BPETrainer:
    """
    A simple BPE trainer implementation that demonstrates the core algorithm
    """
    
    def __init__(self, vocab_size: int = 1000):
        self.vocab_size = vocab_size
        self.word_freqs = {}
        self.vocab = set()
        self.merges = []
        self.bpe_codes = {}
        
    def pre_tokenize(self, text: str) -> List[str]:
        """
        Basic pre-tokenization: split on whitespace and punctuation
        """
        # Simple tokenization pattern
        pattern = r'\w+|[^\w\s]'
        return re.findall(pattern, text.lower())
    
    def get_word_frequencies(self, texts: List[str]) -> Dict[str, int]:
        """
        Count word frequencies in the corpus
        """
        word_freqs = Counter()
        
        for text in texts:
            words = self.pre_tokenize(text)
            for word in words:
                word_freqs[word] += 1
                
        return dict(word_freqs)
    
    def get_character_level_vocab(self, word_freqs: Dict[str, int]) -> Set[str]:
        """
        Initialize vocabulary with all characters present in the corpus
        """
        vocab = set()
        for word in word_freqs:
            for char in word:
                vocab.add(char)
        
        # Add special end-of-word token
        vocab.add('</w>')
        return vocab
    
    def get_pairs(self, word_freqs: Dict[str, int]) -> Dict[Tuple[str, str], int]:
        """
        Count all adjacent character pairs in the corpus
        """
        pairs = defaultdict(int)
        
        for word, freq in word_freqs.items():
            # Convert word to list of characters - word already has end-of-word marker
            symbols = list(word)
            
            # Count adjacent pairs
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pairs[pair] += freq
                
        return dict(pairs)
    
    def merge_vocab(self, pair: Tuple[str, str], word_freqs: Dict[str, int]) -> Dict[str, int]:
        """
        Merge the most frequent pair in the vocabulary
        """
        new_word_freqs = {}
        
        for word, freq in word_freqs.items():
            # Split word into individual characters for processing
            chars = list(word)
            new_chars = []
            
            i = 0
            while i < len(chars):
                # Check if we have a valid pair to merge
                if (i < len(chars) - 1 and 
                    chars[i] == pair[0] and 
                    chars[i + 1] == pair[1]):
                    # Merge the pair
                    new_chars.append(pair[0] + pair[1])
                    i += 2
                else:
                    # Keep the character as-is
                    new_chars.append(chars[i])
                    i += 1
            
            # Join the new characters back into a word
            new_word = ''.join(new_chars)
            new_word_freqs[new_word] = freq
            
        return new_word_freqs
    
    def train(self, texts: List[str]) -> None:
        """
        Train BPE on the given corpus
        """
        print("=" * 60)
        print("BPE Training from Scratch")
        print("=" * 60)
        
        # Step 1: Get word frequencies
        print("\nStep 1: Pre-tokenization and word frequency counting")
        self.word_freqs = self.get_word_frequencies(texts)
        print(f"Found {len(self.word_freqs)} unique words")
        print("Sample words and frequencies:")
        for _, (word, freq) in enumerate(sorted(self.word_freqs.items(), key=lambda x: x[1], reverse=True)[:10]):
            print(f"  '{word}': {freq}")
        
        # Step 2: Initialize vocabulary with characters
        print(f"\nStep 2: Initialize character-level vocabulary")
        self.vocab = self.get_character_level_vocab(self.word_freqs)
        print(f"Initial vocabulary size: {len(self.vocab)}")
        print(f"Characters: {sorted(self.vocab)}")
        
        # Initialize word representations
        word_representations = {}
        for word, freq in self.word_freqs.items():
            # Convert each word to list of characters + end-of-word marker
            word_representations[word] = [c for c in word] + ['</w>']
        
        print(f"\nStep 3: Iterative pair merging (target vocab size: {self.vocab_size})")
        
        iteration = 0
        while len(self.vocab) < self.vocab_size:
            iteration += 1
            
            # Build frequency dictionary from current word representations
            pairs = defaultdict(int)
            for word, representation in word_representations.items():
                freq = self.word_freqs[word]
                for i in range(len(representation) - 1):
                    pair = (representation[i], representation[i + 1])
                    pairs[pair] += freq
            
            if not pairs:
                print("No more pairs to merge!")
                break
                
            # Find most frequent pair
            best_pair = max(pairs, key=pairs.get)
            best_freq = pairs[best_pair]
            
            # Skip if this pair involves the end-of-word marker inappropriately
            if best_pair[0] == '<' and best_pair[1] == '/':
                print(f"\nIteration {iteration}: Skipping problematic pair {best_pair}")
                # Remove this pair from consideration
                pairs.pop(best_pair, None)
                if not pairs:
                    break
                best_pair = max(pairs, key=pairs.get)
                best_freq = pairs[best_pair]
            
            print(f"\nIteration {iteration}:")
            print(f"  Most frequent pair: {best_pair} (frequency: {best_freq})")
            
            # Apply the merge to all word representations
            new_representations = {}
            for word, representation in word_representations.items():
                new_representation = []
                i = 0
                while i < len(representation):
                    if (i < len(representation) - 1 and 
                        representation[i] == best_pair[0] and 
                        representation[i + 1] == best_pair[1]):
                        # Merge this pair
                        new_representation.append(best_pair[0] + best_pair[1])
                        i += 2
                    else:
                        new_representation.append(representation[i])
                        i += 1
                new_representations[word] = new_representation
            
            word_representations = new_representations
            
            # Add merged token to vocabulary
            merged_token = ''.join(best_pair)
            self.vocab.add(merged_token)
            self.merges.append(best_pair)
            self.bpe_codes[best_pair] = len(self.merges) - 1
            
            print(f"  Created new token: '{merged_token}'")
            print(f"  Current vocabulary size: {len(self.vocab)}")
            
            # Show some examples of how words changed
            if iteration <= 5 or iteration % 50 == 0:
                print("  Sample word representations:")
                sample_words = list(word_representations.keys())[:5]
                for word in sample_words:
                    print(f"    '{word}' -> {word_representations[word]}")
                    
            # Stop if we've reached the target vocabulary size
            if len(self.vocab) >= self.vocab_size:
                break
        
        print(f"\nTraining completed!")
        print(f"Final vocabulary size: {len(self.vocab)}")
        print(f"Number of merge operations: {len(self.merges)}")
        
        # Store the final word representations for encoding
        self.word_representations = word_representations
    
    def apply_bpe(self, word: str) -> List[str]:
        """
        Apply learned BPE encoding to a word
        """
        if not word:
            return []
            
        # Start with character-level representation
        word_tokens = list(word) + ['</w>']
        
        if len(word_tokens) == 1:
            return word_tokens
        
        # Apply merges in order
        for pair in self.merges:
            if len(word_tokens) == 1:
                break
                
            new_word = []
            i = 0
            while i < len(word_tokens):
                if i < len(word_tokens) - 1 and (word_tokens[i], word_tokens[i + 1]) == pair:
                    # Merge this pair
                    new_word.append(word_tokens[i] + word_tokens[i + 1])
                    i += 2
                else:
                    new_word.append(word_tokens[i])
                    i += 1
            word_tokens = new_word
            
        return word_tokens
    
    def encode(self, text: str) -> List[str]:
        """
        Encode text using trained BPE
        """
        words = self.pre_tokenize(text)
        tokens = []
        
        for word in words:
            word_tokens = self.apply_bpe(word)
            tokens.extend(word_tokens)
            
        return tokens
    
    def get_vocab_list(self) -> List[str]:
        """
        Get vocabulary as a sorted list
        """
        return sorted(list(self.vocab))
    
    def save_model(self, filepath: str):
        """
        Save the trained BPE model
        """
        model_data = {
            'vocab': list(self.vocab),
            'merges': self.merges,
            'vocab_size': self.vocab_size
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)
        
        print(f"Model saved to {filepath}")

def demonstrate_bpe_step_by_step():
    """
    Demonstrate BPE training step by step with a small example
    """
    print("=" * 60)
    print("Step-by-Step BPE Training Example")
    print("=" * 60)
    
    # Small corpus for demonstration
    corpus = [
        "low lower newest",
        "low lower newest wider",
        "new newer newest",
        "wide wider",
        "low low low",
        "new new new"
    ]
    
    print("Training corpus:")
    for i, text in enumerate(corpus, 1):
        print(f"  {i}. '{text}'")
    
    # Manual step-by-step demonstration
    print(f"\nStep-by-step manual BPE process:")
    
    # Step 1: Tokenize and count words
    word_counts = Counter()
    for text in corpus:
        words = text.split()
        for word in words:
            word_counts[word] += 1
    
    print(f"\nWord frequencies:")
    for word, count in sorted(word_counts.items()):
        print(f"  '{word}': {count}")
    
    # Step 2: Character-level initialization
    print(f"\nInitial representation (character level with </w>):")
    word_representations = {}
    for word, count in word_counts.items():
        repr_str = ' '.join(list(word)) + ' </w>'
        word_representations[word] = repr_str
        print(f"  '{word}' ({count}x): {repr_str}")
    
    # Step 3: Show first few iterations manually
    print(f"\nFirst few merge iterations:")
    
    # Count initial pairs
    pair_counts = Counter()
    for word, count in word_counts.items():
        chars = list(word) + ['</w>']
        for i in range(len(chars) - 1):
            pair = (chars[i], chars[i + 1])
            pair_counts[pair] += count
    
    print(f"\nInitial pair frequencies:")
    for pair, count in sorted(pair_counts.items(), key=lambda x: x[1], reverse=True)[:10]:
        print(f"  {pair}: {count}")
    
    # Show most frequent pair
    most_frequent = pair_counts.most_common(1)[0]
    print(f"\nMost frequent pair: {most_frequent[0]} (count: {most_frequent[1]})")
    print(f"This pair will be merged into: '{most_frequent[0][0] + most_frequent[0][1]}'")

def demonstrate_bpe_training():
    """
    Demonstrate full BPE training on a larger corpus
    """
    def load_texts(dataset_name: str, split: str = "train") -> List[str]:
        """
        Load texts from a dataset
        """
        from datasets import load_dataset
        dataset = load_dataset(dataset_name, split=split)
        return [item['text'] for item in dataset]

    training_texts = load_texts("roneneldan/TinyStories", split="train")
    
    print("Training BPE tokenizer...")
    print(f"Training corpus size: {len(training_texts)} sentences")
    
    # Train BPE
    bpe_trainer = BPETrainer(vocab_size=10000)
    bpe_trainer.train(training_texts)
    
    # Test the trained tokenizer
    print("\n" + "=" * 60)
    print("Testing Trained BPE Tokenizer")
    print("=" * 60)
    
    test_sentences = [
        "The quick programming fox",
        "Machine learning tokenization",
        "Unseen words like supercalifragilisticexpialidocious",
        "New combinations of known subwords"
    ]
    
    for sentence in test_sentences:
        tokens = bpe_trainer.encode(sentence)
        print(f"\nInput: '{sentence}'")
        print(f"Tokens: {tokens}")
        print(f"Token count: {len(tokens)}")
    
    # Show final vocabulary sample
    print(f"\nFinal vocabulary sample (first 50 tokens):")
    vocab_list = bpe_trainer.get_vocab_list()
    for i, token in enumerate(vocab_list[:50]):
        print(f"  {i}: '{token}'")
    
    if len(vocab_list) > 50:
        print(f"  ... and {len(vocab_list) - 50} more tokens")
    
    # Save the model
    bpe_trainer.save_model('/home/yyx/srtp_learn/yyx/trained_bpe_model.json')
    
    return bpe_trainer

if __name__ == "__main__":
    # # First show step-by-step process
    # demonstrate_bpe_step_by_step()
    
    # print("\n" + "=" * 80 + "\n")
    
    # Then show full training
    trained_model = demonstrate_bpe_training()
    
    print("\n" + "=" * 60)
    print("BPE Training Demo Completed!")
    print("=" * 60)
