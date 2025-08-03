#!/usr/bin/env python3
"""
BPE Tokenizer Test Script
Loads and tests the pretrained tokenizer from pretrained_tokenizer_10k.json
"""

import json
import re
from typing import List


class BPETokenizer:
    def __init__(self, vocab_file: str):
        """Initialize BPE tokenizer from vocabulary file"""
        with open(vocab_file, "r", encoding="utf-8") as f:
            self.tokenizer_data = json.load(f)

        # Create vocabulary mapping
        self.vocab = self.tokenizer_data["vocab"]
        self.merges = self.tokenizer_data.get("merges", [])

        # Create reverse mapping for encoding
        self.token_to_id = {token: idx for idx, token in enumerate(self.vocab)}
        self.id_to_token = {idx: token for idx, token in enumerate(self.vocab)}

        # Create merge rules for BPE
        self.merge_rules = {}
        for merge in self.merges:
            if isinstance(merge, list) and len(merge) == 2:
                pair = (merge[0], merge[1])
                self.merge_rules[pair] = "".join(merge)

    def get_vocab_size(self) -> int:
        """Return vocabulary size"""
        return len(self.vocab)

    def encode(self, text: str) -> List[int]:
        """Encode text to token IDs using BPE"""
        # Simple BPE encoding - this is a basic implementation
        # The actual implementation would use the merge rules

        # Split into words and add end-of-word markers
        words = re.findall(r"\w+|[^\w\s]+", text.lower())
        tokens = []

        for word in words:
            word_tokens = self._encode_word(word + "</w>")
            tokens.extend(word_tokens)

        return tokens

    def _encode_word(self, word: str) -> List[int]:
        """Encode a single word using the vocabulary"""
        # This is a simplified greedy encoding
        # In practice, you'd use the BPE merge rules

        tokens = []
        i = 0
        while i < len(word):
            # Find the longest matching token
            longest_match = None
            longest_length = 0

            for token in self.vocab:
                if word[i:].startswith(token):
                    if len(token) > longest_length:
                        longest_match = token
                        longest_length = len(token)

            if longest_match:
                tokens.append(self.token_to_id[longest_match])
                i += len(longest_match)
            else:
                # Fallback to character-level encoding
                char = word[i]
                if char in self.token_to_id:
                    tokens.append(self.token_to_id[char])
                else:
                    tokens.append(self.token_to_id.get("<unk>", 0))
                i += 1

        return tokens

    def decode(self, token_ids: List[int]) -> str:
        """Decode token IDs back to text"""
        tokens = [self.id_to_token.get(id, "<unk>") for id in token_ids]
        text = "".join(tokens)
        # Remove end-of-word markers and clean up spacing
        text = text.replace("</w>", " ")
        text = text.replace("  ", " ")
        # Handle punctuation spacing
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text.strip()

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into subword tokens"""
        token_ids = self.encode(text)
        return [self.id_to_token[id] for id in token_ids]


def test_tokenizer():
    """Test the BPE tokenizer with various samples"""

    # Initialize tokenizer
    print("Loading pretrained tokenizer...")
    tokenizer = BPETokenizer("pretrained_tokenizer_10k.json")

    print(f"Vocabulary size: {tokenizer.get_vocab_size()}")
    print(f"First 10 tokens: {tokenizer.vocab[:10]}")

    # Test samples
    test_samples = [
        "Once upon a time, a little girl named Lily wanted to play with her new red ball.",
        "The ball was bright and shiny, and Lily loved it very much.",
        "She took the ball outside and started to bounce it on the ground.",
        "Up and down, up and down, the ball went as Lily giggled with joy.",
        "Then, a little puppy saw Lily and wanted to play too.",
        "The puppy ran to Lily and barked happily, wagging his fluffy tail.",
        "Lily smiled and said, 'Hello puppy! Do you want to play with my ball?'",
        "The puppy barked again and jumped up, trying to catch the ball in the air.",
        "Lily laughed and rolled the ball toward the puppy, who chased it quickly.",
        "The puppy grabbed the ball with his mouth and ran around the yard happily.",
        "Lily clapped her hands and ran after the puppy, both playing together.",
        "They played for a long time until the sun started to go down in the sky.",
        "Lily's mom called from inside the house, 'Lily, it's time to come in for dinner!'",
        "Lily picked up her ball and gave the puppy a big hug before going inside.",
        "The puppy wagged his tail and watched Lily go, hoping to play again tomorrow.",
        "In a small village, there lived a little boy named Tim who loved to paint pictures.",
        "Tim had many colors of paint and would spend hours making beautiful paintings.",
        "His favorite thing to paint was the big tree in his backyard with its green leaves.",
        "One day, Tim decided to paint a picture of his cat, Whiskers, who was orange and fluffy.",
        "He mixed orange and yellow paint to make the perfect color for Whiskers' fur.",
    ]

    print("\n" + "=" * 60)
    print("TOKENIZATION RESULTS")
    print("=" * 60)

    for i, sample in enumerate(test_samples, 1):
        print(f"\nSample {i}: {sample}")

        # Tokenize
        tokens = tokenizer.tokenize(sample)
        token_ids = tokenizer.encode(sample)

        print(f"Tokens: {tokens}")
        print(f"Token IDs: {token_ids}")
        print(f"Number of tokens: {len(tokens)}")

        # Decode back to text
        decoded = tokenizer.decode(token_ids)
        print(f"Decoded: {decoded}")

        # Check if round-trip is successful
        if decoded.lower() == sample.lower().strip():
            print(" Round-trip successful")
        else:
            print(" Round-trip failed")


if __name__ == "__main__":
    test_tokenizer()
