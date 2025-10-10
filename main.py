from omegaconf import OmegaConf
from data.phd import *
from transformers import AutoProcessor, AutoModelForImageTextToText
from baselines.vcd.utils import vcd_generate

import torch
from tqdm import tqdm
import json


def chat(samples, method="greedy", think=False, **kwargs):
    messages = []
    for sample in samples:
        sample_messages = process_phd_sample_pair_messages(sample, think=think)
        messages.extend(sample_messages)

    max_new_tokens = kwargs.get("max_new_tokens") if kwargs.get("max_new_tokens") is not None else 2048

    inputs = processor.apply_chat_template(
        messages, 
        tokenize=True, 
        add_generation_prompt=True, 
        return_dict=True, 
        return_tensors="pt",
        padding=True
    ).to(model.device, dtype=torch.bfloat16)

    if method == "greedy":
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    elif method == "beam":
        num_beams = kwargs.get("num_beams") if kwargs.get("num_beams") is not None else 1
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
    elif method == "nucleus":
        top_p = kwargs.get("top_p") if kwargs.get("top_p") is not None else 0.95
        top_k = kwargs.get("top_k") if kwargs.get("top_k") is not None else 0
        generate_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, top_p=top_p, top_k=top_k)
    elif method == "vcd":
        alpha = kwargs.get("alpha") if kwargs.get("alpha") is not None else 1.0
        beta = kwargs.get("beta") if kwargs.get("beta") is not None else 0.1
        generate_ids = vcd_generate(model, inputs, max_new_tokens=max_new_tokens, alpha=alpha, beta=beta, custom_generate="./baselines/vcd")

    completion_ids = generate_ids[:, inputs["input_ids"].shape[1]:]
    
    decoded_outputs = processor.batch_decode(
        completion_ids, 
        skip_special_tokens=True
    )

    return decoded_outputs


def main(method="greedy", **kwargs):    
    batch = 8
    subset = phd_ccs

    instruct_save_path = f"results/PhD/ccs-InternVL3.5-4B-instruct-{method}.jsonl"
    with open(instruct_save_path, "w") as file:
        for sid in tqdm(range(0, len(subset), batch)):
            outputs = chat(subset[sid : min(sid+batch, len(subset))], method=method, **kwargs)
            for id, output in enumerate(outputs):
                if id % 2 == 0:
                    result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "yes", "response": output}
                else:
                    result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "no", "response": output}
                file.write(json.dumps(result) + '\n')

    think_save_path = f"results/PhD/ccs-InternVL3.5-4B-think-{method}.jsonl"
    with open(think_save_path, "w") as file:
        for sid in tqdm(range(0, len(subset), batch)):
            outputs = chat(subset[sid : min(sid+batch, len(subset))], method=method, think=True, **kwargs)
            for id, output in enumerate(outputs):
                if id % 2 == 0:
                    result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "yes", "response": output}
                else:
                    result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "no", "response": output}
                file.write(json.dumps(result) + '\n')


    save_path = f"results/PhD/ccs-InternVL3.5-4B-instruct-{method}.jsonl"
    acc = 0
    with open(save_path, "r") as file:
        results = [json.loads(line) for line in file.readlines()]
        for item in results:
            answer = item["response"].lower().strip()
            if answer.split(item["type"])[0] == "":
                acc += 1

    print(acc, len(results), acc / len(results))

    save_path = f"results/PhD/ccs-InternVL3.5-4B-think-{method}.jsonl"
    acc = 0
    with open(save_path, "r") as file:
        results = [json.loads(line) for line in file.readlines()]
        for item in results:
            answer = item["response"].lower().split("</think>")[-1].strip("\n")
            if answer.split(item["type"])[0] == "":
                acc += 1

    print(acc, len(results), acc / len(results))


if __name__ == "__main__":
    config = OmegaConf.load("config.yaml")

    data_root = f"{config["dataset"]["path_root"]}/PhD"
    phd_base, phd_sec, phd_icc, phd_ccs = get_phd_dataset(data_root)

    model_checkpoint = f"{config["model"]["path_root"]}/InternVL3.5-4B-HF"
    processor = AutoProcessor.from_pretrained(model_checkpoint)
    model = AutoModelForImageTextToText.from_pretrained(
        model_checkpoint, 
        device_map="auto",
        attn_implementation="flash_attention_2",
        dtype=torch.bfloat16
    )

    method = "beam"
    main(method, kwargs=config["baselines"][method])