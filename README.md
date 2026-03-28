# imagenet-pytorch

Minimal training script for training a modern ViT on ImageNet1K and ImageNet21K. 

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

### Run

Request a GPU node and run the code.

```bash
chmod +x run_i1k.sh
chmod +x run_i21k.sh

./run_i1k.sh
./run_i21k.sh
```