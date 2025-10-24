import torch
from transformers import DynamicCache

def generate(model, generation_config=None, **kwargs):
    
    inputs = kwargs["inputs"]
    start_image_token_id = kwargs["start_image_token_id"]
    end_image_token_id = kwargs["end_image_token_id"]
    image_token_id = model.config.image_token_id

    generation_config = generation_config or model.generation_config  # default to the model generation config
    cur_length = inputs["input_ids"].shape[1]
    max_length = cur_length + kwargs["max_new_tokens"] or generation_config.max_length

    past_key_values = DynamicCache(config=model.config)
    past_key_values_cd = DynamicCache(config=model.config)
    cache_position = torch.arange(inputs["input_ids"].shape[1], dtype=torch.int64, device=model.device)
    finished_mask = torch.zeros(inputs["input_ids"].shape[0], dtype=torch.bool, device=model.device)
    eos_token_id = model.config.text_config.eos_token_id

    output_ids = inputs["input_ids"]
    system_prompt_length = torch.where(output_ids == start_image_token_id)[1]
    image_prompt_length = torch.where(output_ids == end_image_token_id)[1]
    image_prompt_length = image_prompt_length - system_prompt_length + 1
    # curr_attn_vis_scores = None

    while cur_length < max_length:
        # vluh
        outputs = model(
            **inputs, 
            cache_position=cache_position, 
            past_key_values=past_key_values, 
            past_key_values_cd=past_key_values_cd,
            system_prompt_length=system_prompt_length,
            image_prompt_length=image_prompt_length,
            use_cache=True
        )

        logits = outputs.logits
        next_token_logits = logits[:, -1, :]
        next_tokens = torch.argmax(next_token_logits, dim=-1)

        finished_mask = finished_mask | (next_tokens == eos_token_id)
        next_tokens = torch.where(finished_mask, eos_token_id, next_tokens).unsqueeze(-1)

        attention_mask = inputs["attention_mask"]
        attention_mask = torch.cat([
            attention_mask, (~finished_mask).unsqueeze(-1).float()
        ], dim=-1)
        inputs = { "input_ids": next_tokens, "attention_mask": attention_mask }
        cache_position = cache_position[-1:] + 1

        output_ids = torch.cat((output_ids, next_tokens), dim=-1)
            
        cur_length += 1

        if finished_mask.all():
            break

    return output_ids