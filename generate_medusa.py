import torch
import torch.nn as nn
import warnings

from jaxtyping import Bool, Float, Int
from transformers import AutoModelForCausalLM
from typing import List

warnings.filterwarnings("ignore")

class MedusaTextGenerator:
    def __init__(
        self, 
        model: AutoModelForCausalLM, 
        decoding_strategy: str, 
        eos_id: int, 
        use_no_medusa_heads: int = 5,
        beam_width: int = 2,
        max_output_len: int = 10,
    ) -> None:
        '''
            Initialize the MedusaTextGenerator class.
            
            model: LLM
            decoding_strategy: str describing the decoding strategy to be used.
            eos_id: End-of-sequence token id 
            use_no_medusa_heads: Number of medusa heads to be used (maximum:5) (denoted as S).
            beam_width: Maximum number of candidates that can be present in the beam (denoted as W).
            max_output_len: Maximum number of tokens to be generated.
            
            Do not edit.
        '''
        self.model = model
        self.decoding_strategy = decoding_strategy
        
        self.max_output_len = max_output_len
        self.eos_token_id = eos_id
        self.beam_width = beam_width
        
        assert use_no_medusa_heads <= 5, "The current medusa model supports at max 5 heads"
        self.no_heads = use_no_medusa_heads + 1
        
        if decoding_strategy == "single-head":
            self.generator_func = self.single_head_decoding
        elif decoding_strategy == "multi-head":
            self.generator_func = self.multi_head_decoding
        
    def __call__(
        self, input_ids: Int[torch.Tensor, "batch in_seq_len"]
    ) -> Int[torch.Tensor, "batch out_seq_len"]:
        '''
            Do not edit.
        '''
        return self.generator_func(input_ids)
                
    def single_head_decoding(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Perform single-head decoding using only the LM head.

        Args:
            input_ids (torch.Tensor): Tensor of shape (1, P) representing input tokens.

        Returns:
            torch.Tensor: Tensor of shape (T,) representing generated tokens.
        """
        # Ensure batch size is 1
        assert input_ids.shape[0] == 1, "Batch size must be 1 for single-head decoding"
        
        generated_tokens = []
        current_input_ids = input_ids.clone()
        
        for _ in range(self.max_output_len):
            # Forward pass through the model to get logits
            with torch.no_grad():
                outputs = self.model(input_ids=current_input_ids)
                logits = outputs.logits[:, -1, :]  # Get logits for the last token

            # Apply softmax to get probabilities and select the most probable token
            predicted_token = torch.argmax(logits, dim=-1)
            
            # Append predicted token to the generated sequence
            generated_tokens.append(predicted_token.item())
            
            # Check for EOS token to stop generation
            if predicted_token.item() == self.eos_token_id:
                break
            
            # Update input for the next step
            current_input_ids = torch.cat([current_input_ids, predicted_token.unsqueeze(0)], dim=1)
        
        return torch.tensor(generated_tokens)

    def multi_head_decoding(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Perform multi-head decoding using Medusa's heads and LM head.

        Args:
            input_ids (torch.Tensor): Tensor of shape (1, P) representing input tokens.

        Returns:
            torch.Tensor: Tensor of shape (T,) representing generated tokens.
        """
        assert input_ids.shape[0] == 1, "Batch size must be 1 for multi-head decoding"
        
        generated_tokens = []
        current_input_ids = input_ids.clone()

        for _ in range(self.max_output_len):
            # Forward pass to get logits from all heads (LM head + Medusa heads)
            with torch.no_grad():
                outputs = self.model(input_ids=current_input_ids)
                logits = outputs.logits[:, -1, :]

            # Compute log probabilities using softmax
            log_probs = torch.log_softmax(logits, dim=-1)
            
            # Perform beam search
            candidates = [current_input_ids.clone()]
            scores = torch.tensor([0.0], device=logits.device)
            
            for s in range(self.no_heads):
                new_candidates = []
                new_scores = []
                for c, score in zip(candidates, scores):
                    top_k_probs, top_k_tokens = torch.topk(log_probs, self.beam_width, dim=-1)
                    for i in range(self.beam_width):
                        new_candidate = torch.cat([c, top_k_tokens[:, i].unsqueeze(0)], dim=1)
                        new_score = score + top_k_probs[:, i].item()
                        new_candidates.append(new_candidate)
                        new_scores.append(new_score)
                
                # Keep top W candidates
                scores_tensor = torch.tensor(new_scores, device=logits.device)
                top_w_indices = torch.topk(scores_tensor, self.beam_width).indices
                candidates = [new_candidates[i] for i in top_w_indices]
                scores = scores_tensor[top_w_indices]
            
            # Select the best candidate sequence
            best_candidate = candidates[torch.argmax(scores)]
            best_token = best_candidate[:, -1]
            generated_tokens.append(best_token.item())

            # Stop if EOS token is generated
            if best_token.item() == self.eos_token_id:
                break
            
            current_input_ids = best_candidate
        
        return torch.tensor(generated_tokens)

            