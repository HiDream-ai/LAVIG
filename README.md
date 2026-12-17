# LAVIG

This is the official repository of ACM MM 2026 paper: [Beyond the Logits: Mitigating Hallucinations in Multimodal Large Language Models with Layer-Adaptive Visual Guidance](https://dl.acm.org/doi/abs/10.1145/3767308.3835945) 

## Preparing Environments

Install conda environments:

```
conda create -n lavig python=3.12 -y
conda activate lavig
pip install torch==2.7.1
pip install -r requirements.txt
```

Download `flash-attn` from official releases and install it locally:

```
pip install flash_attn-2.8.0.post2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
```

## Preparing Datasets & Models

Download datasets into `./datas` and LVLM models into `./models`.

## LVLM Inference

Running the main script:

```
python main.py
```

Do not forget to localize the arguments:

```
--method        # Inference method
--dataset       # Inference dataset
--config        # Configuration File
--vlm           # Base LVLM
--size          # LVLM size
--enh           # LAVIG enh, only when method="lavig"
--alpha         # LAVIG alpha, only when method="lavig"
--batch         # Inference batch size
--eval          # Evaluate the generation file without inference
--think         # Thinking mode
--start         # Dataset starting sample ID
--end           # Dataset ending sample ID
--cover         # Cover the generation file with new generation
--seed          # Random seed
--save_suffix   # Suffix of the generation file
```

## Citation

If you use LAVIG in your research, please cite:

```bibtex
@inproceedings{mao2026beyond,
  title={Beyond the Logits: Mitigating Hallucinations in Multimodal Large Language Models with Layer-Adaptive Visual Guidance},
  author={Mao, Qingyang and Cai, Qi and Li, Yehao and Pan, Yingwei and Cheng, Mingyue and Yao, Ting and Liu, Qi and Mei, Tao},
  booktitle={Proceedings of the 34th ACM International Conference on Multimedia},
  pages={7652--7660},
  year={2026}
}
```