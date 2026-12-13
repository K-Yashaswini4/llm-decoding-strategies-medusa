import torch
import torch.nn as nn
import torch.nn.functional as F
import warnings

from jaxtyping import Bool, Float, Int
from transformers import AutoModelForCausalLM
from typing import List

warnings.filterwarnings("ignore")

class TextGenerator:
    def __init__(
        self, 
        model: AutoModelForCausalLM, 
        decoding_strategy: str, 
        eos_id: int, 
        max_output_len: int = 10,
        tau: float = 1.0,
        k: int = 10,
        p: float = 0.5
    ) -> None:
        self.model = model
        self.decoding_strategy = decoding_strategy
        
        self.max_output_len = max_output_len
        self.eos_token_id = eos_id
        self.tau = tau
        self.k = k 
        self.p = p
        
        if decoding_strategy == "greedy":
            self.generator_func = self.greedy_decoding
        elif decoding_strategy == "random":
            self.generator_func = self.random_sampling
        elif decoding_strategy == "topk":
            self.generator_func = self.topk_sampling
        elif decoding_strategy == "nucleus":
            self.generator_func = self.nucleus_sampling

    def __call__(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"], 
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        return self.generator_func(input_ids)
                
    def greedy_decoding(
        self,
        input_ids: Int[torch.Tensor, "batch in_seq_len"],
    ) -> Int[torch.Tensor, "batch out_seq_len"]: 
        generated_tokens = []
        for _ in range(self.max_output_len):
            outputs = self.model(input_ids)
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1).item()
            
            if next_token == self.eos_token_id:
                break
            
            generated_tokens.append(next_token)
            input_ids = torch.cat([input_ids, torch.tensor([[next_token]], dtype=torch.long, device=input_ids.device)], dim=-1)
        
        return torch.tensor(generated_tokens, dtype=torch.long)
        
    def random_sampling(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        generated_tokens = []
        for _ in range(self.max_output_len):
            outputs = self.model(input_ids)
            logits = outputs.logits[:, -1, :] / self.tau
            probabilities = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1).item()
            
            if next_token == self.eos_token_id:
                break
            
            generated_tokens.append(next_token)
            input_ids = torch.cat([input_ids, torch.tensor([[next_token]], dtype=torch.long, device=input_ids.device)], dim=-1)
        
        return torch.tensor(generated_tokens, dtype=torch.long)
    
    def topk_sampling(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        generated_tokens = []
        for _ in range(self.max_output_len):
            outputs = self.model(input_ids)
            logits = outputs.logits[:, -1, :]
            topk_logits, topk_indices = torch.topk(logits, self.k, dim=-1)
            probabilities = F.softmax(topk_logits, dim=-1)
            next_token = topk_indices[0, torch.multinomial(probabilities, num_samples=1)].item()
            
            if next_token == self.eos_token_id:
                break
            
            generated_tokens.append(next_token)
            input_ids = torch.cat([input_ids, torch.tensor([[next_token]], dtype=torch.long, device=input_ids.device)], dim=-1)
        
        return torch.tensor(generated_tokens, dtype=torch.long)
    
    def nucleus_sampling(
        self, 
        input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        generated_tokens = []
        for _ in range(self.max_output_len):
            outputs = self.model(input_ids)
            logits = outputs.logits[:, -1, :]
            probabilities = F.softmax(logits, dim=-1)
            
            sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            nucleus_mask = cumulative_probs <= self.p
            nucleus_mask[..., 0] = True  # Always include at least one token
            nucleus_probs = sorted_probs * nucleus_mask
            nucleus_probs /= nucleus_probs.sum()
            
            next_token = sorted_indices[0, torch.multinomial(nucleus_probs, num_samples=1)].item()
            
            if next_token == self.eos_token_id:
                break
            
            generated_tokens.append(next_token)
            input_ids = torch.cat([input_ids, torch.tensor([[next_token]], dtype=torch.long, device=input_ids.device)], dim=-1)
        
        return torch.tensor(generated_tokens, dtype=torch.long)
