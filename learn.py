from collections import Counter
import random
from typing import List, Optional, Sequence
import torch
from torch.utils.data import DataLoader, Dataset

from meta_abd_engine import MetaAbdEngine
from perception import batch_pseudo_label_probs, test_model, train_epoch


class AbducedLabelDataset(Dataset):
    def __init__(self, base_dataset, img_indices: Sequence[int], pseudo_labels: Sequence[int]):
        self.base_dataset = base_dataset
        self.img_indices = list(img_indices)
        self.pseudo_labels = [int(y) for y in pseudo_labels]

    def __len__(self):
        return len(self.img_indices)

    def __getitem__(self, idx):
        img, _ = self.base_dataset[self.img_indices[idx]]
        return img, self.pseudo_labels[idx]


def sample_batches(all_examples, batch_size: int, shuffle: bool = True) -> List[List[int]]:
    indices = list(range(len(all_examples)))
    if shuffle:
        random.shuffle(indices)
    return [indices[i : i + batch_size] for i in range(0, len(indices), batch_size)]


def sample_curriculums(
    all_examples,
    batch_vars: int,
    n_batches: int = 500,
    shuffle: bool = True,
) -> List[List[int]]:
    n_samples = len(all_examples)
    indices = list(range(n_samples))
    if shuffle:
        random.shuffle(indices)

    batches: List[List[int]] = []
    used = [False] * n_samples
    cursor = 0

    for i in range(n_samples):
        if len(batches) >= n_batches:
            break
        idx = indices[i]
        if used[idx]:
            continue
        n_vars = len(all_examples[idx].x_idxs)
        if n_vars > batch_vars:
            continue

        used[idx] = True
        batch = [idx]

        while batch_vars - n_vars >= 2 and cursor < n_samples:
            cand = indices[cursor]
            cursor += 1
            if used[cand]:
                continue
            c_vars = len(all_examples[cand].x_idxs)
            if n_vars + c_vars <= batch_vars:
                batch.append(cand)
                used[cand] = True
                n_vars += c_vars

        batches.append(batch)

    return batches


def train_abduce(
    batches: Sequence[Sequence[int]],
    model,
    optimizer,
    scheduler,
    engine: MetaAbdEngine,
    all_examples,
    train_img_data,
    test_img_data,
    train_img_labels: Sequence[int],
    device: torch.device,
    epochs: int = 1,
    batch_size: int = 64,
    num_workers: int = 0,
    log_interval: int = 0,
    verbose: bool = False,
):
    all_ex_idxs = [idx for batch in batches for idx in batch]
    all_probs_list = batch_pseudo_label_probs(
        model, all_examples, all_ex_idxs, train_img_data, device=device
    )

    ex_prob_map = {}
    for ex_idx, probs in zip(all_ex_idxs, all_probs_list):
        ex_prob_map[ex_idx] = probs

    train_img_indices: List[int] = []
    train_img_targets: List[int] = []
    prog_counter: Counter[str] = Counter()
    succ = 0

    for b_idx, batch in enumerate(batches):
        b_probs = [ex_prob_map[ex_idx] for ex_idx in batch]
        b_targets = [all_examples[ex_idx].y for ex_idx in batch]

        result = engine.abduce(b_probs, b_targets)
        if result is None:
            continue

        succ += 1
        prog_counter[result.program.pretty()] += 1
        train_img_targets.extend(result.labels_flat)
        for ex_idx in batch:
            train_img_indices.extend(all_examples[ex_idx].x_idxs)

        if verbose and b_idx % 200 == 0:
            print(f"[batch {b_idx}] program={result.program.name} score={result.total_score:.4e}")

    if not prog_counter:
        print(f"abduced=0/{len(batches)} | skip update")
        return {"succ": 0, "abd_acc": 0.0, "test_loss": 0.0, "test_acc": 0.0, "top_program": None}

    top_program, top_count = prog_counter.most_common(1)[0]
    prog_one_line = " ".join(top_program.splitlines())

    correct = sum(
        1
        for img_idx, pred_y in zip(train_img_indices, train_img_targets)
        if pred_y == train_img_labels[img_idx]
    )
    abd_acc = correct / max(len(train_img_indices), 1)

    pin_memory = device.type == "cuda"
    abduced_ds = AbducedLabelDataset(train_img_data, train_img_indices, train_img_targets)
    train_loader = DataLoader(
        abduced_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_img_data,
        batch_size=256,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    train_loss, test_loss, test_acc = 0.0, 0.0, 0.0
    for ep in range(1, epochs + 1):
        train_loss = train_epoch(model, device, train_loader, optimizer, ep, log_interval=log_interval)
        test_loss, test_acc = test_model(model, device, test_loader, verbose=False)
        if scheduler is not None:
            scheduler.step()

    print(
        f"abd={succ}/{len(batches)} | abd_acc={abd_acc:.4f} | "
        f"loss={train_loss:.4f} | test_acc={100.0 * test_acc:.2f}% | "
        f"prog({top_count}/{succ}): {prog_one_line}"
    )

    return {
        "succ": succ,
        "abd_acc": abd_acc,
        "train_loss": train_loss,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "top_program": top_program,
    }
