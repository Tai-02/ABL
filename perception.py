import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_mnist_imgs


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


def conv_net(outdim):
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, 1),
        nn.ReLU(),
        nn.Conv2d(32, 64, 3, 1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Dropout(0.25),
        Flatten(),
        nn.Linear(9216, 128),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(128, outdim),
        nn.LogSoftmax(dim=1),
    )


def auto_enc(outdim):
    return nn.Sequential(
        nn.Linear(outdim, 128),
        nn.ReLU(),
        nn.Linear(128, 784),
        nn.Sigmoid(),
    )


def mlp(indim, outdim):
    return nn.Sequential(
        nn.Linear(indim, 32),
        nn.ReLU(),
        nn.Linear(32, outdim),
        nn.LogSoftmax(dim=1),
    )


def weights_init(m):
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)


class Net(nn.Module):
    def __init__(self, outdim=10):
        super().__init__()
        self.outdim = outdim
        self.enc = conv_net(outdim)

    def forward(self, x):
        return self.enc(x)

    def loss_function(self, pred, y):
        return F.nll_loss(pred, y)


class PairCMLP(nn.Module):
    def __init__(self, cov_outdim=10, mlp_outdim=2):
        super().__init__()
        self.enc = conv_net(cov_outdim)
        self.mlp = mlp(cov_outdim * 2, mlp_outdim)

    def forward(self, x):
        e0 = self.enc(x[:, 0, :, :])
        e1 = self.enc(x[:, 1, :, :])
        return self.mlp(torch.cat((e0, e1), dim=1))

    def loss_function(self, pred, y):
        return F.nll_loss(pred, y)


class AutoEncoder(nn.Module):
    def __init__(self, outdim=10):
        super().__init__()
        self.enc = conv_net(outdim)
        self.dec = auto_enc(outdim)

    def forward(self, x):
        return self.dec(self.enc(x))

    def loss_function(self, pred, y):
        return F.binary_cross_entropy(pred, y.view(-1, 784), reduction="sum")


def train_epoch(model, device, train_loader, optimizer, epoch, log_interval=0):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = model.loss_function(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
        if log_interval and batch_idx % log_interval == 0:
            pct = 100.0 * batch_idx / max(len(train_loader), 1)
            print(
                f"Epoch {epoch} [{batch_idx * len(data)}/{len(train_loader.dataset)} ({pct:.0f}%)]"
                f" loss={loss.item():.4f}"
            )
    return total_loss / max(n_batches, 1)


def test_model(model, device, test_loader, verbose=False):
    model.eval()
    test_loss = 0.0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += F.nll_loss(output, target, reduction="sum").item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    total = len(test_loader.dataset)
    test_loss /= max(total, 1)
    acc = correct / max(total, 1)
    if verbose:
        print(f"test_loss={test_loss:.4f} | test_acc={correct}/{total} ({100.0 * acc:.2f}%)")
    return test_loss, acc


def predict_idx_prob(model, img_data, idxs, device=None):
    img_tensor, _ = get_mnist_imgs(img_data, idxs, device=device)
    model.eval()
    with torch.no_grad():
        probs = torch.exp(model(img_tensor))
    return probs


def predict_idx_labels(model, img_data, idxs, label_names=None, device=None):
    probs = predict_idx_prob(model, img_data, idxs, device=device)
    indices = probs.argmax(dim=1).tolist()
    if label_names is None:
        return indices
    return [label_names[i] for i in indices]


def batch_pseudo_label_probs(model, all_examples, indices, img_data, device=None, chunk_size=512):
    import numpy as np

    flat_idxs = []
    spans = []
    for ex_idx in indices:
        ex_imgs = all_examples[ex_idx].x_idxs
        start = len(flat_idxs)
        flat_idxs.extend(ex_imgs)
        spans.append((start, len(flat_idxs)))

    if not flat_idxs:
        return []

    unique_idxs = list(dict.fromkeys(flat_idxs))
    pos_map = {img_id: pos for pos, img_id in enumerate(unique_idxs)}

    raw_data = getattr(img_data, "data", None)
    use_fast_mnist = isinstance(raw_data, torch.Tensor) and raw_data.ndim == 3

    model.eval()
    chunks = []
    with torch.no_grad():
        for s in range(0, len(unique_idxs), chunk_size):
            batch_ids = unique_idxs[s : s + chunk_size]
            if use_fast_mnist:
                tensor = raw_data[batch_ids].unsqueeze(1).float().div_(255.0)
                if device is not None:
                    tensor = tensor.to(device, non_blocking=True)
            else:
                tensor, _ = get_mnist_imgs(img_data, batch_ids, device=device)
            probs = torch.exp(model(tensor)).cpu().numpy()
            chunks.append(probs)

    unique_probs = np.concatenate(chunks, axis=0)
    mapped_indices = [pos_map[i] for i in flat_idxs]
    all_probs = unique_probs[mapped_indices]
    return [all_probs[start:end] for start, end in spans]
