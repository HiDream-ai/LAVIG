import torch
from transformers import DynamicCache

def generate(model, generation_config=None, left_padding=None, **kwargs):
    
    inputs = kwargs["inputs"]
    inputs_no_text = kwargs["inputs_no_text"]
    inputs_no_image = inputs.copy()
    inputs_no_image["pixel_values"] = torch.rand_like(inputs["pixel_values"], device=model.device)
    inputs_no_all = inputs_no_text.copy()
    inputs_no_all["pixel_values"] = torch.rand_like(inputs_no_text["pixel_values"], device=model.device)
    beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
    var_k = kwargs.get("var_k") if kwargs.get("var_k") is not None else 1.0

    generation_config = generation_config or model.generation_config  # default to the model generation config
    cur_length = inputs["input_ids"].shape[1]
    max_length = cur_length + kwargs["max_new_tokens"] or generation_config.max_length

    # Example of custom argument: add `left_padding` (integer) pad tokens before the prompt
    if left_padding is not None:
        if not isinstance(left_padding, int) or left_padding < 0:
            raise ValueError(f"left_padding must be an integer larger than 0, but is {left_padding}")

        pad_token = kwargs.pop("pad_token", None) or generation_config.pad_token_id or model.config.pad_token_id
        if pad_token is None:
            raise ValueError("pad_token is not defined")
        batch_size = inputs["input_ids"].shape[0]
        pad_tensor = torch.full(size=(batch_size, left_padding), fill_value=pad_token).to(inputs["input_ids"].device)
        inputs["input_ids"] = torch.cat((pad_tensor, inputs["input_ids"]), dim=1)
        cur_length = inputs["input_ids"].shape[1]

    past_key_values = DynamicCache(config=model.config)
    past_key_values_no_text = DynamicCache(config=model.config)
    past_key_values_no_image = DynamicCache(config=model.config)
    past_key_values_no_all = DynamicCache(config=model.config)
    cache_position = torch.arange(inputs["input_ids"].shape[1], dtype=torch.int64, device=model.device)
    cache_position_no_text = torch.arange(inputs_no_text["input_ids"].shape[1], dtype=torch.int64, device=model.device)
    finished_mask = torch.zeros(inputs["input_ids"].shape[0], dtype=torch.bool, device=model.device)
    eos_token_id = model.config.text_config.eos_token_id

    output_ids = inputs["input_ids"]

    while cur_length < max_length:
        # inter
        logits = model(**inputs, cache_position=cache_position, past_key_values=past_key_values, use_cache=True).logits
        next_token_logits = logits[:, -1, :]
        logits_no_text = model(**inputs_no_text, cache_position=cache_position_no_text, past_key_values=past_key_values_no_text, use_cache=True).logits
        next_token_logits_no_text = logits_no_text[:, -1, :]
        logits_no_image = model(**inputs_no_image, cache_position=cache_position, past_key_values=past_key_values_no_image, use_cache=True).logits
        next_token_logits_no_image = logits_no_image[:, -1, :]
        logits_no_all = model(**inputs_no_all, cache_position=cache_position_no_text, past_key_values=past_key_values_no_all, use_cache=True).logits
        next_token_logits_no_all = logits_no_all[:, -1, :]

        cutoff = torch.log(torch.tensor(beta)) + next_token_logits.max(dim=-1, keepdim=True).values
        shapley_value = next_token_logits - next_token_logits_no_text - next_token_logits_no_image + next_token_logits_no_all
        shapley_variance = torch.var(shapley_value, dim=-1)
        mask = shapley_variance < var_k
        shapley_value[mask] = 0

        diffs = next_token_logits + shapley_value
        logits_final = diffs.masked_fill(next_token_logits < cutoff, -float("inf"))
        next_tokens = torch.argmax(logits_final, dim=-1)

        finished_mask = finished_mask | (next_tokens == eos_token_id)
        next_tokens = torch.where(finished_mask, eos_token_id, next_tokens).unsqueeze(-1)

        attention_mask = inputs["attention_mask"]
        attention_mask = torch.cat([
            attention_mask, (~finished_mask).unsqueeze(-1).float()
        ], dim=-1)
        inputs = { "input_ids": next_tokens, "attention_mask": attention_mask }
        inputs_no_text = { "input_ids": next_tokens, "attention_mask": attention_mask }
        inputs_no_image = { "input_ids": next_tokens, "attention_mask": attention_mask }
        inputs_no_all = { "input_ids": next_tokens, "attention_mask": attention_mask }
        cache_position = cache_position[-1:] + 1
        cache_position_no_text = cache_position_no_text[-1:] + 1

        output_ids = torch.cat((output_ids, next_tokens), dim=-1)
            
        cur_length += 1

        if finished_mask.all():
            break

    return output_ids