import torch
from transformers import DynamicCache
from transformers.generation.beam_search import BeamSearchScorer

def generate(model, generation_config=None, **kwargs):
    
    inputs = kwargs["inputs"]
    num_beams = kwargs.get("num_beams") if kwargs.get("num_beams") is not None else 1
    scale_factor = kwargs.get("scale_factor") if kwargs.get("scale_factor") is not None else 50.0
    threshold = kwargs.get("threshold") if kwargs.get("threshold") is not None else 15
    num_attention_candidates = kwargs.get("num_attention_candidates") if kwargs.get("num_attention_candidates") is not None else 1
    penalty_weights = kwargs.get("penalty_weights") if kwargs.get("penalty_weights") is not None else 1.0
    window_size = kwargs.get("window_size") if kwargs.get("window_size") is not None else 512

    generation_config = generation_config or model.generation_config  # default to the model generation config
    cur_length = inputs["input_ids"].shape[1]
    max_length = cur_length + kwargs["max_new_tokens"] or generation_config.max_length

    inputs["input_ids"] = inputs["input_ids"].repeat_interleave(num_beams, dim=0)
    inputs["attention_mask"] = inputs["attention_mask"].repeat_interleave(num_beams, dim=0)
    inputs["pixel_values"] = inputs["pixel_values"].repeat_interleave(num_beams, dim=0)

    past_key_values = DynamicCache(config=model.config)
    cache_position = torch.arange(inputs["input_ids"].shape[1], dtype=torch.int64, device=model.device)
    finished_mask = torch.zeros(inputs["input_ids"].shape[0], dtype=torch.bool, device=model.device)
    eos_token_id = model.config.text_config.eos_token_id

    output_ids = inputs["input_ids"]
    batch_size = output_ids.size(0)
    beam_indices = []

    # beam_scores = torch.zeros((batch_size, num_beams), dtype=torch.float, device=output_ids.device)
    # beam_scores[:, 1:] = -1e9
    # beam_scores = beam_scores.view((batch_size * num_beams, ))

    # history_states = []
    # history_rollback_locs = None
    # beam_next_tokens = None
    # beam_idx = None
    # rollback_pos = 0
    # max_rollback_time = torch.zeros(window_size)
    # history_length = window_size
    # reject_token_pos_gather = [[] for _ in range(window_size)]
    # attn_previous = None

    # while cur_length < max_length:
    #     # opera
    #     current_state = {}
    #     current_state["input_ids"] = inputs["input_ids"].clone()
    #     current_state["cur_length"] = cur_length

    #     output = model(
    #         **inputs, 
    #         cache_position=cache_position, 
    #         past_key_values=past_key_values, 
    #         output_attention=True,
    #         use_cache=True
    #     )

    #     if attn_previous is None:
    #         attn_previous = output.attentions[-1].clone()  # [B*N, H, Q, KV] 
    #     else:
    #         attn_previous = torch.cat([
    #             attn_previous, torch.zeros_like(attn_previous).sum(-1, keepdim=True) 
    #         ], dim=-1)
    #         attn_previous = torch.cat([
    #             attn_previous, output.attention[-1].clone().max(1, keepdim=True).values.data
    #         ], dim=-2)

    #     attn_previous = attn_previous.max(1, keepdim=True).values.data  # [B*N, 1, Q, KV]
    #     current_state["attn_previous"] = attn_previous.data.cpu()

    #     next_token_logits = output.logits[:, -1, :]
    #     candidate_token_scores, candidate_tokens = torch.topk(
    #         next_token_logits, num_attention_candidates, dim=-1, largest=True, sorted=True
    #     )  # [B*N, K]
    #     current_state["candidate_tokens"] = candidate_tokens.clone()
    #     current_state["beam_scores"] = beam_scores.clone()
    #     current_state["beam_next_tokens"] = beam_next_tokens.clone() if beam_next_tokens is not None else None
    #     current_state["beam_idx"] = beam_idx.clone() if beam_idx is not None else None

    #     for candidate_id in range(num_attention_candidates):
    #         input_ids_tmp = torch.cat([
    #             inputs["input_ids"], candidate_tokens[: candidate_id].unsqueeze(-1)
    #         ], dim=-1)


    #     next_tokens = torch.argmax(next_token_logits, dim=-1)

    #     finished_mask = finished_mask | (next_tokens == eos_token_id)
    #     next_tokens = torch.where(finished_mask, eos_token_id, next_tokens).unsqueeze(-1)

    #     attention_mask = inputs["attention_mask"]
    #     attention_mask = torch.cat([
    #         attention_mask, (~finished_mask).unsqueeze(-1).float()
    #     ], dim=-1)
    #     inputs = { "input_ids": next_tokens, "attention_mask": attention_mask }
    #     cache_position = cache_position[-1:] + 1

    #     output_ids = torch.cat((output_ids, next_tokens), dim=-1)
            
    #     cur_length += 1

    #     if finished_mask.all():
    #         break

    return output_ids