import torch
from transformers import DynamicCache

def generate(model, generation_config=None, left_padding=None, **kwargs):
    
    # print("✨ Using VCD Generation ✨")
    
    inputs = kwargs["inputs"]
    inputs_cd = kwargs["inputs_cd"]
    alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 0.5
    beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1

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
        inputs_cd["input_ids"] = torch.cat((pad_tensor, inputs_cd["input_ids"]), dim=1)
        cur_length = inputs["input_ids"].shape[1]

    past_key_values = DynamicCache(config=model.config)
    past_key_values_cd = DynamicCache(config=model.config)
    cache_position = torch.arange(inputs["input_ids"].shape[1], dtype=torch.int64, device=model.device)
    finished_mask = torch.zeros(inputs["input_ids"].shape[0], dtype=torch.bool, device=model.device)
    eos_token_id = model.config.text_config.eos_token_id

    output_ids = inputs["input_ids"]

    while cur_length < max_length:
        # vcd
        logits = model(**inputs, cache_position=cache_position, past_key_values=past_key_values, use_cache=True).logits
        next_token_logits = logits[:, -1, :]
        logits_cd = model(**inputs_cd, cache_position=cache_position, past_key_values=past_key_values_cd, use_cache=True).logits
        next_token_logits_cd = logits_cd[:, -1, :]

        cutoff = torch.log(torch.tensor(beta)) + next_token_logits.max(dim=-1, keepdim=True).values
        diffs = (1 + alpha) * next_token_logits - alpha * next_token_logits_cd
        logits_final = diffs.masked_fill(next_token_logits < cutoff, -float("inf"))
        next_tokens = torch.argmax(logits_final, dim=-1, keepdim=True)

        finished_mask = finished_mask | (next_tokens.squeeze(-1) == eos_token_id)
        # next_tokens = torch.where(finished_mask, pad_token_id, next_tokens)

        attention_mask = inputs["attention_mask"]
        attention_mask = torch.cat([
            attention_mask, (~finished_mask).unsqueeze(-1).float()
        ], dim=-1)
        inputs = { "input_ids": next_tokens, "attention_mask": attention_mask }
        inputs_cd = { "input_ids": next_tokens, "attention_mask": attention_mask }
        cache_position = cache_position[-1:] + 1

        output_ids = torch.cat((output_ids, next_tokens), dim=-1)
            
        cur_length += 1

        if finished_mask.all():
            break

    return output_ids