# memora

A command-line tool for fine-tuning language models with LoRA, built on Hugging Face Transformers and PEFT. I wrote it in 2025 as an experiment and it is not finished.

## What is there

- `memora list` prints the supported base models (Llama 3, Mistral, Gemma) with the VRAM I would recommend for each.
- `memora train` is meant to fine-tune one of those models on a JSON or CSV dataset, with 4-bit or 8-bit quantization. Right now it fails: the CLI calls `fine_tune()` with arguments that do not match the function in `tuner.py`.
- `memora docker-build` runs `docker build` in the current folder, optionally with GPU support. The repository does not ship a Dockerfile.
- `src/memora/optim/` has the LoRA setup (rank 8 on `q_proj` and `v_proj`) and a 4-bit NF4 quantization config.
- The tuner asks for a Hugging Face token when the model needs one and checks that you have access before downloading it.
- `data/venezia.json` is a tiny sample dataset in Italian about Venice.

## Install

From the source (the `memora-ai` name on PyPI now belongs to a different project):

```bash
git clone https://github.com/tictacguy/memora.git
cd memora
pip install -e ".[full]"
```

## Usage

```bash
memora list
memora train --model mistral --dataset data/venezia.json --output ./output --epochs 3 --quantize 4bit
```

## License

MIT
