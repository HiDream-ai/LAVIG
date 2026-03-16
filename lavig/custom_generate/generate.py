import torch
from transformers import DynamicCache

def generate(model, generation_config=None, **kwargs):
    
    inputs = kwargs["inputs"]
    start_image_token_id = kwargs["start_image_token_id"]
    end_image_token_id = kwargs["end_image_token_id"]
    tts_beta = kwargs["tts_beta"] if kwargs.get("tts_beta") is not None else 0.05
    image_token_id = model.config.image_token_id

    generation_config = generation_config or model.generation_config  # default to the model generation config
    cur_length = inputs["input_ids"].shape[1]
    max_length = cur_length + kwargs["max_new_tokens"] or generation_config.max_length

    past_key_values = DynamicCache(config=model.config)
    past_key_values_cd = DynamicCache(config=model.config)
    cache_position = torch.arange(inputs["input_ids"].shape[1], dtype=torch.int64, device=model.device)
    finished_mask = torch.zeros(inputs["input_ids"].shape[0], dtype=torch.bool, device=model.device)
    eos_token_id = model.config.text_config.eos_token_id
    eos_dot_token_id = 13  # period, for internvl35 and qwen3vl

    output_ids = inputs["input_ids"]
    system_prompt_length = torch.where(output_ids == start_image_token_id)[1]
    image_prompt_length = torch.where(output_ids == end_image_token_id)[1]
    image_prompt_length = image_prompt_length - system_prompt_length + 1
    tts_enh_ratio = None

    while cur_length < max_length:
        # lavig
        outputs = model(
            **inputs, 
            cache_position=cache_position, 
            past_key_values=past_key_values, 
            past_key_values_cd=past_key_values_cd,
            system_prompt_length=system_prompt_length,
            image_prompt_length=image_prompt_length,
            output_attentions=False,
            tts_enh_ratio=tts_enh_ratio,
            use_cache=True
        )

        # attentions = outputs.attentions    # l, [B, H, 1, KV]
        # attn_vis_mask = (output_ids == image_token_id)
        # attn_vis_mask = attn_vis_mask[:, None, None, :]
        # attn_vis_scores = []
        # for attention in attentions:
        #     attn_vis_score = (attention[..., -1:, :attn_vis_mask.size(-1)] * attn_vis_mask).sum(dim=-1)
        #     attn_vis_scores.append(attn_vis_score)
        # attn_vis_scores = torch.stack(attn_vis_scores, dim=0).mean(-2)  # l, B, 1
        # del attentions

        if tts_enh_ratio is None:
            # tts_enh_ratio = torch.ones_like(attn_vis_scores, dtype=attn_vis_scores.dtype, device=attn_vis_scores.device)  # l, B, 1
            # last_vis_scores = attn_vis_scores.clone()
            # last_vis_scores = - torch.ones_like(attn_vis_scores, dtype=attn_vis_scores.dtype, device=attn_vis_scores.device)  # l, B, 1
            # first_vis_scores = - torch.ones_like(attn_vis_scores, dtype=attn_vis_scores.dtype, device=attn_vis_scores.device)  # l, B, 1
            tts_enh_ratio = torch.zeros(inputs["input_ids"].size(0), dtype=torch.float32, device=model.device)
            tts_enh_cnt = torch.zeros(inputs["input_ids"].size(0), dtype=torch.int, device=model.device)

        logits = outputs.logits
        next_token_logits = logits[:, -1, :]
        next_tokens = torch.argmax(next_token_logits, dim=-1)

        finished_mask = finished_mask | (next_tokens == eos_token_id)
        next_tokens = torch.where(finished_mask, eos_token_id, next_tokens).unsqueeze(-1)

        # tts enhancement
        for id in range(next_tokens.size(0)):
            if next_tokens[id, 0] == eos_dot_token_id:
                tts_enh_ratio[id] += tts_beta * (0.5 ** tts_enh_cnt[id])
                tts_enh_cnt[id] += 1
                # if first_vis_scores[0, id, 0] < 0:
                #     first_vis_scores[:, id, :] = attn_vis_scores[:, id, :].clone()
                # tts_enh_ratio[:, id, :] = tts_enh_ratio[:, id, :] * (1 + tts_beta * torch.clamp((last_vis_scores[:, id, :] - attn_vis_scores[:, id, :]) / first_vis_scores[:, id, :], min=0, max=1))
                # tts_enh_ratio[:, id, :] = tts_enh_ratio[:, id, :] * (1 + tts_beta)
                # last_vis_scores[:, id, :] = attn_vis_scores[:, id, :].clone()

        attention_mask = inputs["attention_mask"]
        attention_mask = torch.cat([
            attention_mask, (~finished_mask).unsqueeze(-1).float()
        ], dim=-1)
        inputs = { "input_ids": next_tokens, "attention_mask": attention_mask }
        cache_position = cache_position[-1:] + 1

        output_ids = torch.cat((output_ids, next_tokens), dim=-1)
            
        cur_length += 1
        # output_attentions = True

        if finished_mask.all():
            break

    return output_ids