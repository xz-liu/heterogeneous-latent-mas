# [*Vision Wormhole*: Latent-Space Communication in Heterogeneous Multi-Agent Systems](https://openreview.net/forum?id=AGeAHsA41k)

[ICLR 2027](https://openreview.net/forum?id=AGeAHsA41k) · [arXiv](https://arxiv.org/abs/2602.15382) · [Checkpoints](https://huggingface.co/xz-liu/vision-wormhole)

Vision Wormhole lets heterogeneous, frozen vision-language models exchange continuous messages through their native image-token spans. Each model learns its own codec through self-distillation. Affine maps connect the codecs through a shared reference space. Across six team configurations and nine reasoning benchmarks, Vision Wormhole improves accuracy by 6.0 percentage points on average over text-mediated MAS and achieves a 1.69× geometric-mean speedup in batch-normalized end-to-end runtime.

![Vision Wormhole teaser](assets/teaser_wormhole_page2.png)

## Updates

- **December 2026** — Vision Wormhole was accepted at ICLR 2027. The [six main-experiment checkpoints](https://huggingface.co/xz-liu/vision-wormhole/tree/main) include the codecs and alignment maps for every team in Figures 4 and 5.
- **March 2026** — We added OCR relay and [LatentMAS-Hybrid](https://github.com/nhminle/LatentMAS-Hybrid).

## Environment Setup

Use Python 3.10+ and a CUDA-enabled PyTorch installation. The SmolVLM2/Qwen example below was tested with Python 3.10, PyTorch 2.9.1 and Transformers 4.57.1.

```bash
pip install transformers==4.57.1 datasets accelerate numpy tqdm pillow matplotlib torchvision "huggingface_hub>=0.34,<1"
```

Install vLLM separately for the LatentMAS-Hybrid baseline. For LFM teams, use a separate environment with the [LFM-compatible Transformers revision](https://github.com/huggingface/transformers/commit/2a5ba8b53d298ed8421e09831bf96bb6d056a24d). For Gemma teams, make sure your Hugging Face account can access [Gemma 3 4B](https://huggingface.co/google/gemma-3-4b-it).

```bash
# LFM teams
pip install git+https://github.com/huggingface/transformers.git@2a5ba8b53d298ed8421e09831bf96bb6d056a24d
```

## Run a released checkpoint

Each file contains the trained encoders, decoders and alignment maps for one team. The runner loads the frozen backbones separately. To run one GSM8K question with SmolVLM2 and Qwen, run the following commands from the repository root.

```bash
hf download xz-liu/vision-wormhole codec_qwen3vl2b_smolvlm22b_merged.pt --local-dir checkpoints
python run.py --method vision_latent_mas_codec_new \
  --task gsm8k --prompt sequential --max_samples 1 \
  --agent_model_names 'Qwen/Qwen3-VL-2B-Thinking,HuggingFaceTB/SmolVLM2-2.2B-Instruct' \
  --role_model_map '{"planner":1,"critic":0,"refiner":1,"judger":0}' \
  --vision_codec_path checkpoints/codec_qwen3vl2b_smolvlm22b_merged.pt \
  --agent_devices cuda:0 --latent_steps 8 --generate_bs 4 --max_new_tokens 2048
```

Remove `--max_samples 1` to evaluate the full split. In the main experiments each intermediate role runs **8 latent steps**. The 1,024-step rollout in the training recipe is used to train the codec.

| Checkpoint | Planner → Critic → Refiner → Judger | Alignment anchors |
|---|---|---:|
| [SmolVLM2 / Gemma](https://huggingface.co/xz-liu/vision-wormhole/resolve/main/codec_gemma_smol_merged.pt) | Smol → Gemma → Smol → Gemma | 300 |
| [SmolVLM2 / Qwen](https://huggingface.co/xz-liu/vision-wormhole/resolve/main/codec_qwen3vl2b_smolvlm22b_merged.pt) | Smol → Qwen → Smol → Qwen | 300 |
| [Gemma / Qwen](https://huggingface.co/xz-liu/vision-wormhole/resolve/main/codec_qwen_gemma_merged.pt) | Gemma → Qwen → Gemma → Qwen | 300 |
| [LFM / Gemma](https://huggingface.co/xz-liu/vision-wormhole/resolve/main/codec_lfm25_16b_gemma34b_merged.pt) | LFM → Gemma → LFM → Gemma | 300 |
| [LFM / Qwen](https://huggingface.co/xz-liu/vision-wormhole/resolve/main/codec_lfm25_16b_qwen3vl2b_merged.pt) | LFM → Qwen → LFM → Qwen | 300 |
| [Four-model pool](https://huggingface.co/xz-liu/vision-wormhole/resolve/main/codec_lfm25_qwen3vl2b_gemma34b_smolvlm22b_merged_qwenref_a300_b2.pt) | Smol → LFM → Gemma → Qwen | 10 |

To limit alignment cost, we use [10 shared anchors](https://github.com/xz-liu/heterogeneous-latent-mas/blob/main/train_vision_latent_mas_codec_new.py#L2291-L2303) for the four-model pool.

Use [teams.json](https://huggingface.co/xz-liu/vision-wormhole/blob/main/teams.json) for the exact model IDs and zero-based role assignments. For each checkpoint, join the `models` list with commas for `--agent_model_names` and pass `role_model_map` as JSON. The four-model pool uses `--agent_devices cuda:0,cuda:1,cuda:1,cuda:0` in that order.

To download and verify all six files on Linux, run

```bash
hf download xz-liu/vision-wormhole --include "*.pt" "teams.json" "SHA256SUMS" --local-dir checkpoints
(cd checkpoints && sha256sum -c SHA256SUMS)
```

## Training and evaluation

Steps 1–3 are optional when using a released checkpoint. Step 4 shows a partitioned run with the LFM/Qwen team.

### 1) Train a codec for one model (run once per model)

```bash
python train_vision_latent_mas_codec_new.py \
  --model_name "Qwen/Qwen3-VL-2B-Thinking" \
  --vision_codec_path checkpoints/codec_qwen3vl2b_mixed_cose_ocr_prm800k_large.pt \
  --vision_codec_partial_ckpt_path checkpoints/codec_qwen3vl2b_mixed_cose_ocr_prm800k_large.partial.pt \
  --vision_codec_anchor_texts_path data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl \
  --vision_codec_dim 512 \
  --vision_codec_tokens 1024 \
  --vision_codec_img_tokens 256 \
  --vision_codec_heads 8 \
  --vision_codec_layers 6 \
  --vision_codec_dropout 0.10 \
  --vision_codec_train_steps 400 \
  --vision_codec_train_batch_size 2 \
  --vision_codec_train_lr 2e-4 \
  --latent_steps 1024 \
  --vision_codec_skip_alignment_if_single 1 \
  --vision_codec_save_per_model 1
```

### 2) Merge codecs across model families

```bash
# Example: merge Qwen3-VL-2B and LFM2.5-VL-1.6B codecs.
# (Run step 1 for each model first to produce both checkpoints.)
python merge_vision_codec_checkpoints.py \
  --codec_paths checkpoints/codec_qwen3vl2b_mixed_cose_ocr_prm800k_large.pt checkpoints/codec_lfm25vl16b_mixed_cose_ocr_prm800k_large.pt \
  --vision_codec_path checkpoints/codec_lfm25_16b_qwen3vl2b_merged.pt \
  --agent_model_names "Qwen/Qwen3-VL-2B-Thinking,LiquidAI/LFM2.5-VL-1.6B" \
  --ref_model_name "Qwen/Qwen3-VL-2B-Thinking" \
  --vision_codec_anchor_texts_path data/vision_codec_anchor_text/mixed_cose_ocr_prm800k.jsonl \
  --vision_codec_align_max_anchors 300 \
  --vision_codec_align_batch_size 2 \
  --latent_steps 1024
```

### 3) (Optional) Build anchor-text files from datasets

```bash
python scripts/preprocess_dataset.py \
  --datasets "salesforce/cos_e,nvidia/opencodereasoning,openai/prm800k" \
  --splits "validation,split_0,train" \
  --limit_per_dataset 1000 \
  --shuffle \
  --format jsonl \
  --out data/vision_codec_anchor_text/mixed_custom.jsonl
```

### 4) Launch partitioned experiments with `launch_partition_run.sh` (2-model example)

This example distributes nine benchmarks across eight GPUs with one GPU per worker. Adjust `GPUS` to match your system. Set a new `RUN_NAME`, log directory and prediction directory when changing the checkpoint or rollout length to avoid reusing previous results.

```bash
mkdir -p logs preds_jsonl
nohup env \
  RUN_NAME=exp_lfm25_qwen2b_vcodec \
  GPUS=0,1,2,3,4,5,6,7 \
  GPUS_PER_JOB=1 \
  TASKS=gsm8k,arc_easy,arc_challenge,gpqa,medqa,mbppplus,humanevalplus,aime2024,aime2025 \
  METHODS=vision_latent_mas_codec_new \
  AGENT_MODEL_NAMES="LiquidAI/LFM2.5-VL-1.6B,Qwen/Qwen3-VL-2B-Thinking" \
  ROLE_MODEL_MAP='{"planner":0,"critic":1,"refiner":0,"judger":1}' \
  AGENT_DEVICES=cuda:0 \
  VISION_CODEC_PATH=checkpoints/codec_lfm25_16b_qwen3vl2b_merged.pt \
  VISION_CODEC_DECODE_CHUNKS=1 \
  VISION_CODEC_DUMMY_IMAGE_COUNT=1 \
  VISION_CODEC_DUMMY_IMAGE_SIZE=224 \
  GENERATE_BS=12 \
  AUTO_GENERATE_BS=1 \
  OOM_RETRY_LEVELS=12,8,4,2,1 \
  LATENT_STEPS=8 \
  SCHEDULER=queue \
  LOG_DIR=logs/exp_lfm25_qwen2b_vcodec \
  JSONL_DIR=preds_jsonl/exp_lfm25_qwen2b_vcodec \
  SUMMARY_JSON=logs/exp_lfm25_qwen2b_vcodec_partition_pool_summary.json \
  bash scripts/launch_partition_run.sh \
  > logs/exp_lfm25_qwen2b_vcodec.launch.log 2>&1 < /dev/null &
```

This writes per-partition logs to `logs/` and predictions to `preds_jsonl/` by default.

## Citation

```bibtex
@inproceedings{liu2027visionwormhole,
  title = {Vision Wormhole: Latent-Space Communication in Heterogeneous Multi-Agent Systems},
  author = {Xiaoze Liu and Ruowang Zhang and Weichen Yu and Siheng Xiong and Liu He and Feijie Wu and Hoin Jung and Matt Fredrikson and Xiaoqian Wang and Jing Gao},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=AGeAHsA41k}
}
```

## Acknowledgements
We thank [Contextual AI](https://contextual.ai) for their support and resources that made this research possible. We also thank the open-source community for providing invaluable tools and datasets that facilitated our experiments. We build our code based on the [LatentMAS](https://github.com/Gen-Verse/LatentMAS) codebase, and we are grateful for their contributions to the field of multi-agent systems. We also thank the developers of the various models and libraries we used in our experiments.
