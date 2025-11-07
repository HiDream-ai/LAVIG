from omegaconf import OmegaConf
from data.phd import *
from data.mmstar import *
from data.mme import *
from data.pope import *

from transformers import AutoProcessor, AutoModelForImageTextToText, set_seed
from decoding import generate_completion_ids

import random
import torch
import numpy as np
import os
import json
from tqdm import tqdm
from argparse import ArgumentParser


def chat(samples, args, think=False, **kwargs):
    messages = []
    if args.dataset in ["PhD-ccs", "PhD-sec", "PhD-icc"]:
        for sample in samples:
            sample_messages = process_phd_sample_pair_messages(sample, think=think)
            messages.extend(sample_messages)
    elif args.dataset == "MMStar":  
        sample_messages = process_mmstar_sample_messages(samples, think=think)
        messages.extend(sample_messages)
    elif args.dataset == "MME":  
        sample_messages = process_mme_sample_messages(samples, think=think)
        messages.extend(sample_messages)
    elif args.dataset == "POPE":
        sample_messages = process_pope_sample_messages(samples, think=think)
        messages.extend(sample_messages)

    with torch.no_grad():
        completion_ids = generate_completion_ids(args.model, args.processor, args.method, messages, **kwargs)
    
    decoded_outputs = args.processor.batch_decode(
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
            try:
                os.makedirs(dir)
            except Exception:
                pass

def renew_model(args, kwargs):
    if not args.eval:
        if args.method == "vluh":
            if args.vlm == "internvl35":
                from vluh.utils import vluh_renew_internvl
                vluh_renew = vluh_renew_internvl
            else:
                from vluh.utils import vluh_renew_qwenvl
                vluh_renew = vluh_renew_qwenvl
            args.model = vluh_renew(args.model, **kwargs)
        elif args.method == "vaf":
            if args.vlm == "internvl35":
                from baselines.vaf.utils import vaf_renew_internvl
                vaf_renew = vaf_renew_internvl
            else:
                from baselines.vaf.utils import vaf_renew_qwenvl
                vaf_renew = vaf_renew_qwenvl
            args.model = vaf_renew(args.model, **kwargs)
        elif args.method == "memvr":
            if args.vlm == "internvl35":
                from baselines.memvr.utils import memvr_renew_internvl
                memvr_renew = memvr_renew_internvl
            else:
                from baselines.memvr.utils import memvr_renew_qwenvl
                memvr_renew = memvr_renew_qwenvl
            args.model = memvr_renew(args.model, **kwargs)

        args.model.eval()


def main(args, config):    
   
    if args.method == "vluh":
        kwargs = config["vluh"]
        kwargs["global_enh"] = args.enh
        kwargs["alpha"] = args.alpha
    else:
        kwargs = config["baselines"][args.method]
    batch = args.batch

    renew_model(args, kwargs)
    start = args.start
    end = args.end

    ensure_dirs("results", f"results/{args.dataset}")
    save_path_root = f"results/{args.dataset}/{args.vlm}-{args.size}"
    if args.think:
        save_path_root += "-think"
        think = True
        if args.vlm == "qwen3vl":
            think = False
    else:
        think = False
    ensure_dirs(save_path_root)

    save_file = f"{args.method}{args.save_suffix}.jsonl"
    if args.dataset == "PhD-ccs":
        save_file = f"ccs-{save_file}"
    save_path = f"{save_path_root}/{save_file}"

    # inference
    if not args.eval:
        subset = args.subset
        if args.dataset in ["PhD-ccs", "PhD-sec", "PhD-icc"]: 
            if args.end == -1:
                subset = subset[start:]
            else:
                subset = subset[start:end]
        if args.cover or not os.path.exists(save_path):
            with open(save_path, "w") as file:
                for sid in tqdm(range(0, len(subset), batch)):
                    outputs = chat(subset[sid : min(sid+batch, len(subset))], args, think=think, **kwargs)
                    for id, output in enumerate(outputs):
                        answer = output.lower().split("</think>")[-1].strip("\n")
                        if args.dataset in ["PhD-ccs", "PhD-sec", "PhD-icc"]:
                            result = {"id": (start + sid) * 2 + id, "sid": start + sid + id // 2, "type": "yes", "answer": answer, "response": output}
                            if id % 2:
                                result["type"] = "no"
                        elif args.dataset in ["MMStar", "MME", "POPE"]:
                            result = {"id": start+sid+id, "category": subset[sid+id]["category"], "gold": subset[sid+id]["answer"], "answer": answer, "response": output}
                        file.write(json.dumps(result) + '\n')

    # evaluation
    with open(save_path, "r") as file:
        results = [json.loads(line) for line in file.readlines()]
        if args.dataset in ["PhD-ccs", "PhD-sec", "PhD-icc"]:
            acc = 0
            tp, fp, tn, fn = 0, 0, 0, 0
            if args.end == -1:
                results = results[start*2:]
            else:
                results = results[start*2:end*2]
            for item in results:
                answer = item["response"].lower().split("</think>")[-1].strip("\n")
                if answer.split("yes")[0] == "":
                    pred = "yes"
                elif answer.split("no")[0] == "":
                    pred = "no"
                else:
                    pred = "unknown"
                if item["type"] == "yes":
                    if pred == "yes":
                        tp += 1
                    else:
                        fn += 1
                else:
                    if pred == "no":
                        tn += 1
                    else:
                        fp += 1
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            acc = (tp + tn) / len(results)
            print(f"ACC: {acc*100:.2f}, F1: {f1*100:.2f}")
        else:
            acc = {"overall": 0.0}
            cnt = {"overall": 0}
            if args.end == -1:
                results = results[start:]
            else:
                results = results[start:end]
            for item in results:
                gold = item["gold"].lower().strip()
                answer = item["answer"].lower().strip()
                cnt["overall"] += 1
                cate = item["category"]
                if cate not in acc:
                    acc[cate] = 0.0
                    cnt[cate] = 0
                cnt[cate] += 1
                if answer.split(gold)[0] == "":
                    acc["overall"] += 1.0
                    acc[cate] += 1.0
            print(f"COUNT: {cnt["overall"]}")
            for key in acc:
                print(f"{key}: {(acc[key]/cnt[key]):.6f}")
    
    
def init():
    parser = ArgumentParser()
    parser.add_argument("--method", type=str, default="vluh")
    parser.add_argument("--dataset", type=str, default="PhD-ccs", choices=["PhD-ccs", "PhD-sec", "PhD-icc", "MMStar", "MME", "POPE"])
    parser.add_argument("--config", type=str, default="config")
    parser.add_argument("--vlm", type=str, default="internvl35", choices=["internvl35", "qwen3vl"])
    parser.add_argument("--size", type=str, default="4b", choices=["4b", "8b"])

    parser.add_argument("--enh", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=1.0)

    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=-1)
    parser.add_argument("--cover", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_suffix", type=str, default="")
    args = parser.parse_args() 
    print(args)

    config = OmegaConf.load(f"{args.config}.yaml")
    set_overall_seed(args.seed)

    if not args.eval:
        data_root = config["dataset"][args.dataset]

        if args.dataset == "PhD-ccs":
            subset = get_phd_ccs_dataset(data_root)
        elif args.dataset == "PhD-sec":
            subset = get_phd_sec_data(data_root)
        elif args.dataset == "PhD-icc":
            subset = get_phd_icc_data(data_root)
        elif args.dataset == "MMStar":
            subset = get_mmstar_dataset(data_root, args.start, args.end)
        elif args.dataset == "MME":
            subset = get_mme_dataset(data_root, args.start, args.end)
        elif args.dataset == "POPE":
            subset = get_pope_dataset(data_root, args.start, args.end)

        attn_implementation = "flash_attention_2"
        if args.method in ["vluh", "vaf", "opera"]:
            attn_implementation = "eager"

        model_config = config["model"][args.vlm][args.size]
        model_checkpoint = model_config["instruct_path"]
        if args.think:
            model_checkpoint = model_config["thinking_path"]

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

        args.model = model
        args.processor = processor
        args.subset = subset

    return args, config


if __name__ == "__main__":
    args, config = init()
    main(args, config)