from omegaconf import OmegaConf
from data.phd import *
from transformers import AutoProcessor, AutoModelForImageTextToText
from baselines.vcd.utils import vcd_generate

import torch
import os
import json
from tqdm import tqdm
from argparse import ArgumentParser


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
        custom_generate = kwargs.get("custom_generate") if kwargs.get("custom_generate") is not None else "./baselines/vcd"
        generate_ids = vcd_generate(model, inputs, max_new_tokens=max_new_tokens, alpha=alpha, beta=beta, custom_generate=custom_generate)

    completion_ids = generate_ids[:, inputs["input_ids"].shape[1]:]
    
    decoded_outputs = processor.batch_decode(
        completion_ids, 
        skip_special_tokens=True
    )

    return decoded_outputs


def main(args, config):    
    method = args.method
    kwargs = config["baselines"][method]
    batch = args.batch

    if args.think:
        save_path = f"results/{args.dataset}/ccs-{args.vlm}-think-{method}.jsonl"
        if not args.eval:
            with open(save_path, "w") as file:
                for sid in tqdm(range(0, len(subset), batch)):
                    outputs = chat(subset[sid : min(sid+batch, len(subset))], method=method, think=True, **kwargs)
                    for id, output in enumerate(outputs):
                        if id % 2 == 0:
                            result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "yes", "response": output}
                        else:
                            result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "no", "response": output}
                        file.write(json.dumps(result) + '\n')
        acc = 0
        with open(save_path, "r") as file:
            results = [json.loads(line) for line in file.readlines()]
            for item in results:
                answer = item["response"].lower().split("</think>")[-1].strip("\n")
                if answer.split(item["type"])[0] == "":
                    acc += 1
    else:
        save_path = f"results/{args.dataset}/ccs-{args.vlm}-instruct-{method}.jsonl"
        if not args.eval:
            with open(save_path, "w") as file:
                for sid in tqdm(range(0, len(subset), batch)):
                    outputs = chat(subset[sid : min(sid+batch, len(subset))], method=method, **kwargs)
                    for id, output in enumerate(outputs):
                        if id % 2 == 0:
                            result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "yes", "response": output}
                        else:
                            result = {"id": sid * 2 + id, "sid": sid + id // 2, "type": "no", "response": output}
                        file.write(json.dumps(result) + '\n')
        acc = 0
        with open(save_path, "r") as file:
            results = [json.loads(line) for line in file.readlines()]
            for item in results:
                answer = item["response"].lower().strip()
                if answer.split(item["type"])[0] == "":
                    acc += 1
                    
    print(acc, len(results), acc / len(results))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--method", type=str, default="greedy")
    parser.add_argument("--dataset", type=str, default="PhD")
    parser.add_argument("--vlm", type=str, default="InternVL3.5-4B-HF")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--think", action="store_true")
    args = parser.parse_args() 

    config = OmegaConf.load("config.yaml")

    if not args.eval:
        data_root = os.path.join(config["dataset"]["path_root"], args.dataset)
        phd_base, phd_sec, phd_icc, phd_ccs = get_phd_dataset(data_root)

        model_checkpoint = os.path.join(config["model"]["path_root"], args.vlm)
        processor = AutoProcessor.from_pretrained(model_checkpoint)
        model = AutoModelForImageTextToText.from_pretrained(
            model_checkpoint, 
            device_map="auto",
            attn_implementation="flash_attention_2",
            dtype=torch.bfloat16
        )
        subset = phd_ccs

    main(args, config)