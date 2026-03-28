# imagenet-pytorch

Minimal script for training a modern ViT on ImageNet1K and ImageNet21K on one single GPU, for example A100 40GB.

### Install

```bash
uv pip install -r requirements.txt
```

### Datasets

Both datasets are distributed as WebDataset tar shards via Hugging Face. First login in huggingface cli and accept the terms of both the datasets [i1k](https://huggingface.co/datasets/timm/imagenet-1k-wds), [i21k](https://huggingface.co/datasets/timm/imagenet-w21-wds). 

```bash
# download i1k
huggingface-cli download timm/imagenet-1k-wds --repo-type dataset --local-dir $PATH_DATADIR
# download i21k
huggingface-cli download timm/imagenet-w21-wds --repo-type dataset --local-dir $PATH_DATADIR
```

### Training

Request a GPU node and run.

```bash
chmod +x run.sh
./run.sh
```