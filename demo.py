import argparse
from pathlib import Path
import random
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from torchvision.utils import save_image

from data import get_default_data_root, load_mnist, load_monadic_yaml
from learn import sample_curriculums, train_abduce
from meta_abd_engine import MetaAbdEngine, PRODUCT_PROGRAM, SUM_PROGRAM
from perception import Net, batch_pseudo_label_probs, weights_init


def render_digit_ascii(img_tensor, size=10):
    pooled = torch.nn.functional.avg_pool2d(
        img_tensor.unsqueeze(0), kernel_size=2, stride=2
    ).squeeze(0).squeeze(0)
    if size != 14:
        pooled = torch.nn.functional.interpolate(
            pooled.unsqueeze(0).unsqueeze(0), size=(size, size), mode="area"
        ).squeeze(0).squeeze(0)
    ramp = " .:-=+*#%@"
    lines = []
    for row in pooled.tolist():
        line = "".join(ramp[min(int(v * len(ramp)), len(ramp) - 1)] for v in row)
        lines.append(line)
    return lines


def print_side_by_side(img_tensors, labels=None, size=10):
    blocks = [render_digit_ascii(t, size=size) for t in img_tensors]
    sep = "  |  "
    if labels is not None:
        header = sep.join(f"{lbl:^{size}}" for lbl in labels)
        print(header)
        print("-" * len(header))
    for r in range(size):
        print(sep.join(b[r] for b in blocks))


def quick_train(model, task, data_root, imgs_train, device, epochs=3, n_examples=1500, n_batches=1500):
    yaml_file = "mysum_full.yaml" if task == "sum" else "myprod_full.yaml"
    examples = load_monadic_yaml(data_root / "monadic" / yaml_file, max_examples=n_examples)
    train_targets = imgs_train.targets.tolist()
    engine = MetaAbdEngine(label_names=tuple(range(10)), max_clauses=2)

    print(f"\n[Quick Train] Training Meta_Abd ({task}) for {epochs} epoch(s) on {device}...")
    if task == "sum":
        for ep in range(epochs):
            lr_t = 0.01 * ((1.0 + 0.005) ** ep)
            optimizer = optim.SGD(model.parameters(), lr=lr_t)
            scheduler = StepLR(optimizer, step_size=1, gamma=1.0)
            batches = sample_curriculums(examples, batch_vars=7, n_batches=n_batches, shuffle=True)
            print(f"\n--- Epoch {ep + 1}/{epochs} (lr={lr_t:.5f}) ---")
            train_abduce(
                batches, model, optimizer, scheduler, engine,
                examples, imgs_train, imgs_train, train_targets,
                device=device, epochs=1, batch_size=64, log_interval=0,
            )
    else:
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        scheduler = StepLR(optimizer, step_size=1, gamma=0.9)
        for ep in range(epochs):
            batches = sample_curriculums(examples, batch_vars=7, n_batches=n_batches, shuffle=True)
            print(f"\n--- Epoch {ep + 1}/{epochs} ---")
            train_abduce(
                batches, model, optimizer, scheduler, engine,
                examples, imgs_train, imgs_train, train_targets,
                device=device, epochs=2, batch_size=64, log_interval=0,
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Meta_Abd input/output demo")
    parser.add_argument("--task", choices=["sum", "product"], default="sum")
    parser.add_argument("--model-path", type=str, default=None, help="Path to trained .pt state_dict")
    parser.add_argument("--n-samples", type=int, default=5, help="Number of test examples to display")
    parser.add_argument("--train-epochs", type=int, default=0, help="If >0, quick-train before demo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-ascii", action="store_true", help="Disable ASCII art preview of MNIST digits")
    parser.add_argument("--save-images", action="store_true", default=True, help="Save real MNIST input strips as PNG files")
    parser.add_argument("--out-dir", type=str, default="demo_outputs", help="Folder to save PNG input previews")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    data_root = get_default_data_root()
    imgs_train, imgs_test = load_mnist(data_root=data_root)

    model = Net(outdim=10).to(device)
    model_path = Path(args.model_path) if args.model_path else Path(f"models/{args.task}_full.pt")

    if model_path.exists() and args.train_epochs == 0:
        state = torch.load(model_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        print(f"Loaded trained model from: {model_path}")
    elif args.train_epochs > 0:
        model.apply(weights_init)
        quick_train(model, args.task, data_root, imgs_train, device, epochs=args.train_epochs)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), model_path)
        print(f"\nSaved demo model to: {model_path}")
    else:
        model.apply(weights_init)
        print(
            f"[Note] Checkpoint '{model_path}' not found -> using UNTRAINED model.\n"
            f"       Run with --train-epochs 3 to train first and see accurate predictions!"
        )

    test_yaml = "mysum_full_test.yaml" if args.task == "sum" else "myprod_full_test.yaml"
    all_test = load_monadic_yaml(data_root / "monadic" / test_yaml)
    chosen_idxs = random.sample(range(len(all_test)), min(args.n_samples, len(all_test)))
    samples = [all_test[i] for i in chosen_idxs]

    program = SUM_PROGRAM if args.task == "sum" else PRODUCT_PROGRAM
    engine = MetaAbdEngine(candidate_programs=(program,), label_names=tuple(range(10)))

    probs_list = batch_pseudo_label_probs(
        model, samples, list(range(len(samples))), imgs_test, device=device
    )

    op_sym = " + " if args.task == "sum" else " * "
    print("\n" + "=" * 70)
    print(f"META_ABD DEMO | Task: {args.task.upper()} | Device: {device}")
    print("Learned Logic Program:")
    print(program.pretty())
    print("=" * 70)

    out_dir = Path(args.out_dir)
    if args.save_images:
        out_dir.mkdir(parents=True, exist_ok=True)

    exact_ok = 0
    for idx, (ex, probs) in enumerate(zip(samples, probs_list), start=1):
        pred_digits = probs.argmax(axis=1).tolist()
        confs = [float(probs[i, d]) for i, d in enumerate(pred_digits)]
        y_pred = program.execute(pred_digits)
        is_exact = y_pred == ex.y
        if is_exact:
            exact_ok += 1

        abd = engine.abduce([probs], [ex.y])
        abd_digits = abd.labels_flat if abd is not None else None

        print(f"\n[Sample {idx}]")
        print(f"  INPUT  (MNIST test image indices): {ex.x_idxs}")
        print(f"  (Ground-truth digits - hidden from model): {ex.x}  ->  true y = {ex.y}")

        img_tensors = [imgs_test[i][0] for i in ex.x_idxs]
        if args.save_images:
            upscaled = [
                torch.nn.functional.interpolate(
                    t.unsqueeze(0), size=(112, 112), mode="nearest"
                ).squeeze(0)
                for t in img_tensors
            ]
            sep_col = torch.ones(1, 112, 8)
            row_parts = []
            for j, u in enumerate(upscaled):
                if j > 0:
                    row_parts.append(sep_col)
                row_parts.append(u)
            strip = torch.cat(row_parts, dim=2)
            img_path = out_dir / f"{args.task}_sample_{idx}.png"
            save_image(strip, str(img_path))
            print(f"  Saved PNG input image: {img_path.resolve()}")

        if not args.no_ascii and len(ex.x_idxs) <= 7:
            print("\n  MNIST images (ASCII preview):")
            print_side_by_side(
                img_tensors,
                labels=[f"pred={d} ({c*100:.0f}%)" for d, c in zip(pred_digits, confs)],
                size=10,
            )

        expr = op_sym.join(str(d) for d in pred_digits)
        status = "CORRECT" if is_exact else "WRONG"
        print(f"\n  CNN Prediction (digits): {pred_digits}")
        print(f"  OUTPUT (Logic exec)    : {expr} = {y_pred}  (true y = {ex.y}) -> {status}")
        if abd_digits is not None:
            print(f"  Abduced labels (given y={ex.y}): {abd_digits}  (joint prob={abd.abd_prob:.4e})")

    print("\n" + "=" * 70)
    print(f"Summary: Exact match = {exact_ok}/{len(samples)} ({100.0 * exact_ok / max(len(samples), 1):.1f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
