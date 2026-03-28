import os

import torchvision.transforms as T
import webdataset as wds
from torch.utils.data import DataLoader

TRAIN_SAMPLES = {
    "i1k": 1_281_167,
    "i21k": 13_125_676,
}

N_CLASSES = {
    "i1k": 1_000,
    "i21k": 19_167,
}

_TRANSFORM_VL = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

_TRANSFORM_TR = T.Compose([
    T.RandomResizedCrop(224, scale=(0.05, 1.0)),
    T.RandomHorizontalFlip(),
    T.ToTensor(),
    T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])


def get_dataloaders(dataset, dir_data, batch_size=256, n_workers=8):
    if dataset == "i1k":
        tr_dataset = (
            wds.WebDataset(
                os.path.join(dir_data, "imagenet1k", "imagenet1k-train-{0000..1023}.tar"),
                shardshuffle=True,
            )
            .decode("pil")
            .map(lambda x: (_TRANSFORM_TR(x["jpg"]), int(x["cls"])))
            .with_length(TRAIN_SAMPLES["i1k"])
        )
        vl_dataset = (
            wds.WebDataset(
                os.path.join(dir_data, "imagenet1k", "imagenet1k-validation-{00..63}.tar"),
                shardshuffle=False,
            )
            .decode("pil")
            .map(lambda x: (_TRANSFORM_VL(x["jpg"]), int(x["cls"])))
            .with_length(50_000)
        )
    elif dataset == "i21k":
        tr_dataset = (
            wds.WebDataset(
                os.path.join(dir_data, "imagenet21k", "imagenet_w21-train-{0000..2042}.tar"),
                shardshuffle=True,
            )
            .decode("pil")
            .map(lambda x: (_TRANSFORM_TR(x["jpg"]), int(x["cls"])))
            .with_length(TRAIN_SAMPLES["i21k"] - 25_600)
        )
        vl_dataset = (
            wds.WebDataset(
                os.path.join(dir_data, "imagenet21k", "imagenet_w21-train-{2043..2047}.tar"),
                shardshuffle=False,
            )
            .decode("pil")
            .map(lambda x: (_TRANSFORM_VL(x["jpg"]), int(x["cls"])))
            .slice(25_600)
            .with_length(25_600)
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")

    tr_loader = DataLoader(tr_dataset, batch_size=batch_size, num_workers=n_workers, persistent_workers=True, pin_memory=True)
    vl_loader = DataLoader(vl_dataset, batch_size=batch_size, num_workers=4, persistent_workers=True, pin_memory=True)
    return tr_loader, vl_loader, N_CLASSES[dataset]
