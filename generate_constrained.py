import torch
import torch.nn as nn
from typing import List
from collections import defaultdict
import warnings

from jaxtyping import Bool, Float, Int
from transformers import AutoTokenizer, AutoModelForCausalLM


class TrieNode:
    def __init__(self):
        self.children = defaultdict(TrieNode)
        self.is_word = False

class Trie:
    def __init__(self, tokenizer):
        self.root = TrieNode()
        self.tokenizer = tokenizer
    
    def insert(self, word: str) -> None:
        """Insert a word into the trie after tokenizing it."""
        tokens = self.tokenizer.encode(word, add_special_tokens=False)
        if tokens:  # Only insert if word tokenizes to non-empty sequence
            node = self.root
            for token in tokens:
                node = node.children[token]
            node.is_word = True
    
    def get_valid_next_tokens(self, prefix_tokens: List[int]) -> List[int]:
        """
        Given a prefix token sequence, return all possible next tokens that could
        lead to a valid word in the trie.
        """
        node = self.root
        for token in prefix_tokens:
            if token not in node.children:
                return []
            node = node.children[token]
        return list(node.children.keys())
    
    def is_word(self, tokens: List[int]) -> bool:
        """Check if the sequence of tokens forms a complete word in the trie."""
        node = self.root
        for token in tokens:
            if token not in node.children:
                return False
            node = node.children[token]
        return node.is_word

class ConstrainedTextGenerator:
    def __init__(
        self, 
        model: AutoModelForCausalLM, 
        tokenizer: AutoTokenizer, 
        eos_id: int, 
        max_output_len: int = 10,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.eos_token_id = eos_id
        self.max_output_len = max_output_len

    def __call__(
        self, input_ids: Int[torch.Tensor, "batch in_seq_len"], word_list: list
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        # Initialize trie with the allowed words
        trie = Trie(self.tokenizer)
        for word in word_list:
            trie.insert(word)
        
        generated_tokens = []
        current_input = input_ids
        current_word_tokens = []  # Tracks tokens of current word being built
        
        for _ in range(self.max_output_len):
            with torch.no_grad():
                outputs = self.model(current_input)
            
            # Get logits for the last token position
            next_token_logits = outputs.logits[:, -1, :]
            
            # Create mask for valid tokens
            mask = torch.ones_like(next_token_logits) * float('-inf')
            
            if current_word_tokens:
                # We're in the middle of building a word - must continue it
                valid_next_tokens = trie.get_valid_next_tokens(current_word_tokens)
                if not valid_next_tokens:
                    # No valid continuation - force EOS
                    next_token = torch.tensor([self.eos_token_id], device=input_ids.device)
                else:
                    # Only allow tokens that continue current word
                    mask[:, valid_next_tokens] = 0
                    next_token_logits = next_token_logits + mask
                    next_token = torch.argmax(next_token_logits, dim=-1)
            else:
                # We can start a new word - must choose from word-starting tokens
                all_valid_starts = set()
                for word in word_list:
                    tokens = self.tokenizer.encode(word, add_special_tokens=False)
                    if tokens:
                        all_valid_starts.add(tokens[0])
                
                if not all_valid_starts:
                    # No valid words left - force EOS
                    next_token = torch.tensor([self.eos_token_id], device=input_ids.device)
                else:
                    # Only allow tokens that start valid words
                    mask[:, list(all_valid_starts)] = 0
                    next_token_logits = next_token_logits + mask
                    next_token = torch.argmax(next_token_logits, dim=-1)
            
            next_token_item = next_token.item()
            current_word_tokens.append(next_token_item)
            
            # Check if current token sequence forms a complete word
            if trie.is_word(current_word_tokens):
                generated_tokens.extend(current_word_tokens)
                current_word_tokens = []  # Reset for next word
            
            # Check for EOS token
            if next_token_item == self.eos_token_id:
                break
            
            # Update input for next iteration
            current_input = torch.cat([current_input, next_token.unsqueeze(0)], dim=1)
        
        return torch.tensor(generated_tokens, device=input_ids.device)