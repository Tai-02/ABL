import argparse
from pathlib import Path
import random
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Subset

from data import get_default_data_root, group_mnist, load_mnist, load_monadic_yaml
from learn import sample_curriculums, train_abduce
from meta_abd_engine import MetaAbdEngine
from perception import Net, train_epoch, weights_init


def one_shot_pretrain(model, mnist_imgs_train, device, batch_size=64, epochs=20):
    print("One-shot pretraining (1 example per digit class)...")
    groups = group_mnist(mnist_imgs_train)
    few_shot_indices = []
    for i in range(10):
        few_shot_indices.extend(random.sample(groups[i], 1))
    loader = DataLoader(Subset(mnist_imgs_train, few_shot_indices), batch_size=batch_size, shuffle=True)
    optimizer = optim.Adadelta(model.parameters(), lr=1.0)
    scheduler = StepLR(optimizer, step_size=1, gamma=0.7)
    for ep in range(1, epochs + 1):
        train_epoch(model, device, loader, optimizer, ep, log_interval=0)
        scheduler.step()


def parse_args():
    parser = argparse.ArgumentParser(description="Meta_Abd MNIST cumulative sum")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-examples", type=int, default=3000)
    parser.add_argument("--n-batches", type=int, default=3000)
    parser.add_argument("--batch-vars", type=int, default=7)
    parser.add_argument("--nn-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--lr-growth", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--one-shot-pretrain", action="store_true")
    parser.add_argument("--save-path", type=str, default="models/sum_full.pt")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    data_root = get_default_data_root()
    yaml_path = data_root / "monadic" / "mysum_full.yaml"
    print(f"Loading examples from: {yaml_path}")
    examples = load_monadic_yaml(yaml_path, max_examples=args.n_examples)

    imgs_train, imgs_test = load_mnist(data_root=data_root)
    imgs_train_targets = imgs_train.targets.tolist()

    model = Net(outdim=10).to(device)
    model.apply(weights_init)

    if args.one_shot_pretrain:
        one_shot_pretrain(model, imgs_train, device, batch_size=args.batch_size)

    engine = MetaAbdEngine(label_names=tuple(range(10)), max_clauses=2)
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        lr_t = args.lr * ((1.0 + args.lr_growth) ** epoch)
        optimizer = optim.SGD(model.parameters(), lr=lr_t)
        scheduler = StepLR(optimizer, step_size=1, gamma=1.0)

        batches = sample_curriculums(
            examples, args.batch_vars, n_batches=args.n_batches, shuffle=True
        )
        print(f"[Epoch {epoch + 1}/{args.epochs}] lr={lr_t:.5f} | ", end="")

        train_abduce(
            batches=batches,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            engine=engine,
            all_examples=examples,
            train_img_data=imgs_train,
            test_img_data=imgs_test,
            train_img_labels=imgs_train_targets,
            device=device,
            epochs=args.nn_epochs,
            batch_size=args.batch_size,
        )
        torch.save(model.state_dict(), save_path)
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    main()
