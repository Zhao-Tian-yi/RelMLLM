# 【AAAI 2027】RelMLLM——Beyond Paired Inputs: Learning to Leverage RGB-T Cross-Modal Relations in Multimodal Large Language Models

Tianyi Zhao, Qihao Xu, Jiawen Xi, Duanni Meng, Bo Zhao, Maoxun Yuan<sup>&#42;</sup>, Xingxing Wei<sup>&#42;</sup>, Bo Li<br><sup>&#42;</sup> Corresponding authors.

[Paper (arXiv)](https://arxiv.org/abs/2611.19493) · [RelMLLM-4B weights](https://huggingface.co/tyy1850819840/RelMLLM-4B) · [RelMLLM-8B weights](https://huggingface.co/tyy1850819840/RelMLLM-8B) · [Evaluation data](DATASETS.md)

RelMLLM uses Qwen3-VL to locate objects and answer questions about aligned visible (RGB) and thermal infrared (TIR) images. During training, we compare RGB-only, TIR-only, and paired predictions on the same query to learn which sensor provides reliable evidence and when the two views agree, complement each other, or conflict. At inference, one generation from the image pair produces a bounding box or an answer.

[![RelMLLM learns relation labels from three sensor settings, uses those labels in reinforcement learning, and predicts from one RGB and thermal image pair at inference.](docs/assets/relmllm-overview.png)](docs/assets/relmllm-overview.png)

[Figure 4 in the paper](https://arxiv.org/html/2611.19493v1#S4.F4) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Quick start

Use Linux, Python 3.10, and a CUDA GPU with BF16 support. This example downloads the merged 4B checkpoint. To use 8B, replace `RelMLLM-4B` with `RelMLLM-8B` in the commands below.

```bash
git clone https://github.com/Zhao-Tian-yi/RelMLLM.git
cd RelMLLM
python3.10 -m venv .venv
source .venv/bin/activate
# Click is needed by the Hugging Face download CLI.
python -m pip install -r requirements.txt "click>=8.1,<9"
hf download tyy1850819840/RelMLLM-4B --revision recovered-20261012 \
  --local-dir models/RelMLLM-4B
```

### Ground an object

Set `RGB` and `TIR` to your own aligned images of the same scene, then describe the object you want to locate.

```bash
RGB=/path/to/visible.jpg
TIR=/path/to/thermal.png
python inference.py --model models/RelMLLM-4B --task grounding \
  --rgb "$RGB" --tir "$TIR" --query "the pedestrian crossing the street" --pixel-bbox
```

The JSON output includes the decoded text in `response`. When the model returns a valid box, `parsed.bbox` holds `[x1, y1, x2, y2]` on a 0–1000 scale and `bbox_pixels` gives the same box in the RGB image’s pixel coordinates. The relation fields include `rgb_reliability`, `tir_reliability`, `relation`, and `dominant_modality`.

### Ask a yes/no question

```bash
python inference.py --model models/RelMLLM-4B --task vqa \
  --rgb "$RGB" --tir "$TIR" --query "Is a pedestrian crossing the street?"
```

Read `answer` for the normalized `Yes` or `No`. Add `--prompt-mode relation-state` to request the evidence from each sensor alongside the answer. The benchmark launchers below use each dataset’s own question and scoring protocol.

## Benchmark results

Scores are percentages. Grounding accuracy counts predictions with box IoU ≥ 0.5. RGB-Th-Bench reports macro question accuracy (QAcc), and DV-1K-Balanced reports answer accuracy. The **paper** rows give the results reported in the paper. The **release** rows give the recorded scores for the downloadable weights. [Full-precision scores and evaluation settings](docs/REPRODUCIBILITY.md#released-checkpoint-results)

| Weights | RGBT-GroundBench Acc@0.5 | Degraded-1K Acc@0.5 | RGB-Th-Bench QAcc | DV-1K-Balanced Acc |
|---|---:|---:|---:|---:|
| RelMLLM-4B (paper) | 72.36 | 48.70 | 75.46 | 79.30 |
| RelMLLM-4B (release) | 72.68 | 54.20 | 75.25 | 79.30 |
| RelMLLM-8B (paper) | 73.30 | 61.10 | 75.61 | 78.30 |
| RelMLLM-8B (release) | 73.16 | 59.80 | 75.67 | 78.40 |

## Evaluate a checkpoint

| Benchmark | What to prepare |
|---|---|
| [RGBT-GroundBench](DATASETS.md#rgbt-groundbench) | A grounding JSON manifest for the 10,124 test queries across FLIR, M3FD, and MFAD. The exact conversion from the upstream release to the paper manifest is still unverified. [Zhao et al., ECCV 2026](https://doi.org/10.1007/978-3-032-37422-6_24) |
| [Degraded-1K](DATASETS.md#degraded-1k) | The release contains 1,000 grounding queries, 1,910 original image files, and 1,334 degraded image files. Submit the Hugging Face access form, run `hf auth login` with the same account, and extract all six archives before building the manifest. [Dataset on Hugging Face](https://huggingface.co/datasets/tyy1850819840/RelMLLM-Degraded-1K) |
| [RGB-Th-Bench](DATASETS.md#rgb-th-bench) | The extracted benchmark directory containing `questions.json` files for 1,856 questions. |
| [DV-1K-Balanced](DATASETS.md#dv-1k-balanced) | The original DV-500 plus 500 TIR-category questions held out from RelMLLM training. Both images are supplied for each question. Combine the public selector with upstream DualVision annotations and images to build the JSONL. [TIR-500 selector](https://huggingface.co/datasets/tyy1850819840/RelMLLM-DV-TIR-500) |

Follow the preparation link for your benchmark, then run its command from the repository root. Replace the input paths with your prepared data and choose a new output directory for each run.

```bash
MODEL=models/RelMLLM-4B
bash scripts/evaluate.sh groundbench "$MODEL" /data/groundbench.json outputs/groundbench
bash scripts/evaluate.sh degraded "$MODEL" data/degraded.json outputs/degraded
bash scripts/evaluate.sh rgbth "$MODEL" /data/RGB-Th-Bench outputs/rgbth
bash scripts/evaluate.sh dv1k "$MODEL" /data/dv1k.jsonl outputs/dv1k
```

Each run writes `predictions.jsonl`. Grounding runs also write `summary.json`, and question-answering runs write `report.md`.

## Train

Start with a Qwen3-VL-Instruct base model and two BF16-capable GPUs. Supply your supervised fine-tuning (SFT) conversations and relation-labeled grounding data. To build the relation labels, the repository provides a script that takes RGB-only, TIR-only, and paired predictions for the same training queries. [Relation-label construction](docs/REPRODUCIBILITY.md#relation-data) · [SFT conversation format](docs/REPRODUCIBILITY.md#sft-warm-up)

```bash
python -m pip install -r requirements-train.txt
CUDA_VISIBLE_DEVICES=0,1 bash scripts/train.sh Qwen/Qwen3-VL-8B-Instruct \
  /data/sft_train.jsonl /data/sft_val.jsonl \
  /data/relation_train.json /data/relation_val.json outputs/train-8b
```

The launcher checks reward computation, runs 600 SFT steps followed by one epoch of relation-guided Group Sequence Policy Optimization (GSPO), and exports merged weights to `outputs/train-8b/merged`. Set `DRY_RUN=1` to run just the CPU reward check. For 4B, use `Qwen/Qwen3-VL-4B-Instruct` and a fresh output directory. The launcher uses an RL batch size of 1 per device, and the paper reports 2. [Training settings and reproduction limits](docs/REPRODUCIBILITY.md#gspo-training-and-export)

Run the repository tests with `python -m unittest discover -s tests -v`. For agent-assisted evaluation or training, point your agent to the repository-local skill and provide the model, data paths, allowed GPUs, and a fresh output directory. [Reproduction skill](skills/relmllm-reproduce/SKILL.md)

## Citation

### RelMLLM

```bibtex
@inproceedings{zhao2027relmllm,
  title     = {Beyond Paired Inputs: Learning to Leverage {RGB-T} Cross-Modal Relations in Multimodal Large Language Models},
  author    = {Zhao, Tianyi and Xu, Qihao and Xi, Jiawen and Meng, Duanni and Zhao, Bo and Yuan, Maoxun and Wei, Xingxing and Li, Bo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  url       = {https://arxiv.org/abs/2611.19493}
}
```

### RGBT-GroundBench

If you use the RGBT-GroundBench dataset or evaluation protocol, please cite the benchmark paper. [ECCV 2026 proceedings](https://doi.org/10.1007/978-3-032-37422-6_24)

```bibtex
@inproceedings{zhao2026rgbtgroundbench,
  title     = {{RGBT-GroundBench}: Visual Grounding Beyond {RGB} in Complex Real-World Scenarios},
  author    = {Zhao, Tianyi and Xi, Jiawen and Xiao, Linhui and Li, Junnan and Yang, Xue and Yuan, Maoxun and Wei, Xingxing},
  booktitle = {Computer Vision -- ECCV 2026},
  year      = {2026},
  pages     = {429--447},
  doi       = {10.1007/978-3-032-37422-6_24}
}
```

## License

The code is licensed under Apache 2.0. Upstream model and dataset terms apply to their respective assets. The Degraded-1K dataset card documents the status of image redistribution permissions. [Code license](LICENSE) · [Upstream attribution](NOTICE) · [Degraded-1K image rights](https://huggingface.co/datasets/tyy1850819840/RelMLLM-Degraded-1K#sources-and-rights)
