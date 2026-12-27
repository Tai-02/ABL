from pathlib import Path
from random import choice, randint, sample
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import yaml


class Example:
    def __init__(self, x, y, z, image_idxs):
        self.x, self.y, self.z = x, y, z
        self.x_digits = [int(d) for d in str(x)]
        self.y_digits = [int(d) for d in str(y)]
        self.x_idxs = [choice(image_idxs[i]) for i in self.x_digits]
        self.y_idxs = [choice(image_idxs[i]) for i in self.y_digits]

    def __str__(self):
        return f"{self.x:d}, {self.y:d}, {self.z}\n{self.x_idxs}\n{self.y_idxs}"


class Example_Monadic:
    def __init__(self, x, y, image_idxs=None, x_idxs=None):
        self.x = list(x)
        self.y = int(y)
        if x_idxs is not None:
            self.x_idxs = list(x_idxs)
        elif image_idxs is not None:
            self.x_idxs = [choice(image_idxs[i]) for i in self.x]
        else:
            self.x_idxs = []

    def __str__(self):
        return f"{self.x}, {self.y:d}\n{self.x_idxs}"


class Example_Sort:
    def __init__(self, x, y, srtd, image_idxs):
        self.x, self.y, self.srtd = x, y, srtd
        self.x_idxs = [choice(image_idxs[i]) for i in self.x]

    def __str__(self):
        return f"{self.x}, {self.y}, {self.srtd}\n{self.x_idxs}"


class Dataset_Dyadic(Dataset):
    def __init__(self, pairs, targets, imgs_data):
        self.imgs_data = imgs_data
        self.pairs = pairs
        self.targets = torch.LongTensor(targets)

    def __getitem__(self, index):
        i, j = self.pairs[index]
        img1 = self.imgs_data[i][0]
        img2 = self.imgs_data[j][0]
        img = torch.stack([img1, img2])
        return img, int(self.targets[index])

    def __len__(self):
        return len(self.pairs)

    def get_data(self, device=None):
        imgs = [
            torch.stack([self.imgs_data[i][0], self.imgs_data[j][0]])
            for i, j in self.pairs
        ]
        img_tensor = torch.stack(imgs, dim=0)
        if device is not None:
            img_tensor = img_tensor.to(device)
        return img_tensor


def get_default_data_root() -> Path:
    local_data = Path(__file__).resolve().parent / "data"
    ref_data = Path(__file__).resolve().parent / "Meta_Abd_ref" / "data"
    if (local_data / "MNIST").exists():
        return local_data
    if (ref_data / "MNIST").exists():
        return ref_data
    return local_data


def load_mnist(data_root=None, download=True):
    root = Path(data_root) if data_root is not None else get_default_data_root()
    transform = transforms.Compose([transforms.ToTensor()])
    train_ds = datasets.MNIST(str(root), train=True, download=download, transform=transform)
    test_ds = datasets.MNIST(str(root), train=False, download=download, transform=transform)
    return train_ds, test_ds


def group_mnist(dataset):
    targets = dataset.targets
    if isinstance(targets, torch.Tensor):
        targets_list = targets.tolist()
    else:
        targets_list = list(targets)
    groups = [[] for _ in range(10)]
    for idx, label in enumerate(targets_list):
        groups[int(label)].append(idx)
    return groups


def get_mnist_imgs(dataset, indices, device=None):
    imgs = []
    targets = []
    for idx in indices:
        img, tgt = dataset[idx]
        imgs.append(img)
        targets.append(int(tgt))
    img_tensor = torch.stack(imgs, dim=0)
    if device is not None:
        img_tensor = img_tensor.to(device)
    return img_tensor, targets


def _register_yaml_constructors():
    base_loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)

    class _SafeMetaAbdLoader(base_loader):
        pass

    def _construct_example_monadic(loader, node):
        mapping = loader.construct_mapping(node, deep=True)
        return Example_Monadic(
            x=mapping["x"],
            y=mapping["y"],
            x_idxs=mapping["x_idxs"],
        )

    def _construct_example(loader, node):
        mapping = loader.construct_mapping(node, deep=True)
        ex = object.__new__(Example)
        ex.__dict__.update(mapping)
        return ex

    _SafeMetaAbdLoader.add_constructor(
        "tag:yaml.org,2002:python/object:data.Example_Monadic",
        _construct_example_monadic,
    )
    _SafeMetaAbdLoader.add_constructor(
        "tag:yaml.org,2002:python/object:data.Example",
        _construct_example,
    )
    return _SafeMetaAbdLoader


def load_monadic_yaml(file_path, max_examples=None):
    loader_cls = _register_yaml_constructors()
    with open(file_path, "r", encoding="utf-8") as f:
        examples = yaml.load(f, Loader=loader_cls)
    if max_examples is not None:
        examples = examples[:max_examples]
    return examples


def gen_dataset(num, fun, img_idxs, min_val=0, max_val=100):
    re = []
    while len(re) < num:
        x = randint(min_val, max_val)
        y = randint(min_val, max_val)
        try:
            z = fun(x, y)
            re.append(Example(x, y, z, img_idxs))
        except Exception:
            continue
    return re


def gen_dataset_monadic(num, fun, img_idxs, min_val=0, max_val=9, min_len=2, max_len=10):
    re = []
    while len(re) < num:
        length = randint(min_len, max_len)
        x = [randint(min_val, max_val) for _ in range(length)]
        try:
            y = fun(x)
            re.append(Example_Monadic(x, y, image_idxs=img_idxs))
        except Exception:
            continue
    return re


def gen_dataset_sort(num, img_idxs, min_val=0, max_val=9, length=5, reverse=True):
    rg = list(range(min_val, max_val + 1))
    re = []
    while len(re) < num:
        x = sample(rg, length)
        y = sort_permutation(x, reverse=reverse)
        srtd = 1 if all(y[i] <= y[i + 1] for i in range(len(y) - 1)) else 0
        re.append(Example_Sort(x, y, srtd, img_idxs))
    return re


def mysum(x):
    return int(np.sum(x))


def myprod(x):
    return int(np.prod(x))


def myprod_sum(x):
    re = x[0]
    for i in range(1, len(x)):
        if i % 2 == 1:
            re = re * x[i]
        else:
            re = re + x[i]
    return int(re)


def sort_permutation(seq, reverse=True):
    ordered = sorted(seq, reverse=reverse)
    return [ordered.index(e) + 1 for e in seq]
