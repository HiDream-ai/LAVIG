import torch


def process_input(processor, messages, device):
    inputs = processor.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_dict=True, 
        return_tensors="pt",
        padding=True
    ).to(device, dtype=torch.bfloat16)
    return inputs


def generate_completion_ids(model, processor, method, messages, **kwargs):

    max_new_tokens = kwargs.get("max_new_tokens") if kwargs.get("max_new_tokens") is not None else 2048

    # lavig (ours)
    if method == "lavig":
        # kwargs
        start_image_token_id = processor.start_image_token_id if hasattr(processor, "start_image_token_id") else processor.vision_start_token_id
        end_image_token_id = processor.end_image_token_id if hasattr(processor, "end_image_token_id") else processor.vision_end_token_id
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else None
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            inputs=inputs, 
            start_image_token_id=start_image_token_id,
            end_image_token_id=end_image_token_id,
            max_new_tokens=max_new_tokens,
            custom_generate=custom_generate
        )
        
    # baselines    
    elif method == "greedy":
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens
        )

    elif method == "beam":
        # kwargs
        num_beams = kwargs.get("num_beams") if kwargs.get("num_beams") is not None else 1
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            num_beams=num_beams
        )

    elif method == "nucleus":
        # kwargs
        top_p = kwargs.get("top_p") if kwargs.get("top_p") is not None else 0.95
        top_k = kwargs.get("top_k") if kwargs.get("top_k") is not None else 0
        # inputs
        inputs = process_input(processor, messages, model.device)
        # generation
        generate_ids = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            top_p=top_p, 
            top_k=top_k,
            do_sample=True,
        )

    completion_ids = generate_ids[:, inputs["input_ids"].shape[1]:]

    return completion_ids