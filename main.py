from omegaconf import OmegaConf
from data.phd import *
from transformers import AutoProcessor, AutoModelForImageTextToText, set_seed
from baselines.decoding import generate_completion_ids

import random
import torch
import numpy as np
import os
import json
from tqdm import tqdm
from argparse import ArgumentParser


def chat(samples, model, processor, method="greedy", think=False, **kwargs):
    messages = []
    for sample in samples:
        sample_messages = process_phd_sample_pair_messages(sample, think=think)
        messages.extend(sample_messages)

    with torch.no_grad():
        completion_ids = generate_completion_ids(model, processor, method, messages, **kwargs)
    
    decoded_outputs = processor.batch_decode(
        completion_ids, 
        skip_special_tokens=True
    )

    return decoded_outputs


def set_overall_seed(SEED):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_seed(SEED)


def ensure_dirs(*dirs):
    for dir in dirs:
        if not os.path.exists(dir):
            os.makedirs(dir)


def main(args, config):    
   
    method = args.method
    if args.method == "vluh":
        kwargs = config["vluh"]
    else:
        kwargs = config["baselines"][method]
    batch = args.batch

    if not args.eval:
        if method == "vaf":
            from baselines.vaf.utils import vaf_renew
            args.model = vaf_renew(args.model, **kwargs)
        elif method == "memvr":
            from baselines.memvr.utils import memvr_renew
            args.model = memvr_renew(args.model, **kwargs)

        subset = args.subset
        args.model.eval()

    ensure_dirs("results", f"results/{args.dataset}", f"results/{args.dataset}/{args.vlm}")
    save_path_root = f"results/{args.dataset}/{args.vlm}"

    if args.think:
        save_path = f"{save_path_root}/ccs-think-{method}.jsonl"
        if not args.eval:
            with open(save_path, "w") as file:
                for sid in tqdm(range(0, len(subset), batch)):
                    outputs = chat(subset[sid : min(sid+batch, len(subset))], model=args.model, processor=args.processor, method=method, think=True, **kwargs)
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
        save_path = f"{save_path_root}/ccs-instruct-{method}.jsonl"
        if not args.eval:
            with open(save_path, "w") as file:
                for sid in tqdm(range(0, len(subset), batch)):
                    outputs = chat(subset[sid : min(sid+batch, len(subset))], model=args.model, processor=args.processor, method=method, **kwargs)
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


def init():
    parser = ArgumentParser()
    parser.add_argument("--method", type=str, default="vluh")
    parser.add_argument("--dataset", type=str, default="PhD")
    parser.add_argument("--vlm", type=str, default="InternVL3.5-4B-HF")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args() 

    config = OmegaConf.load("config.yaml")
    set_overall_seed(args.seed)

    if not args.eval:
        data_root = os.path.join(config["dataset"]["path_root"], args.dataset)
        phd_base, phd_sec, phd_icc, phd_ccs = get_phd_dataset(data_root)

        attn_implementation = "flash_attention_2"
        if args.method in ["vaf", "opera"]:
            attn_implementation = "eager"

        model_checkpoint = os.path.join(config["model"]["path_root"], args.vlm)
        processor = AutoProcessor.from_pretrained(
            model_checkpoint,
            padding_side="left"
        )
        model = AutoModelForImageTextToText.from_pretrained(
            model_checkpoint, 
            device_map="auto",
            attn_implementation=attn_implementation,
            dtype=torch.bfloat16
        )
        subset = phd_ccs

        args.model = model
        args.processor = processor
        args.subset = subset

    return args, config


if __name__ == "__main__":
    args, config = init()
    main(args, config)