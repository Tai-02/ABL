import argparse
import torch

from data import get_default_data_root, load_mnist, load_monadic_yaml
from meta_abd_engine import PRODUCT_PROGRAM, SUM_PROGRAM
from perception import Net, batch_pseudo_label_probs


def evaluate_monadic(model, examples, imgs_data, program, device, log_mae=False):
    all_probs = batch_pseudo_label_probs(
        model, examples, list(range(len(examples))), imgs_data, device=device
    )
    preds = []
    targets = []
    for ex, probs in zip(examples, all_probs):
        digits = probs.argmax(axis=1).tolist()
        pred_y = program.execute(digits)
        preds.append(float(pred_y))
        targets.append(float(ex.y))

    pred_t = torch.tensor(preds, dtype=torch.float64)
    tgt_t = torch.tensor(targets, dtype=torch.float64)

    if log_mae:
        mae = torch.abs(torch.log(pred_t + 1e-10) - torch.log(tgt_t + 1e-10)).mean().item()
    else:
        mae = torch.abs(pred_t - tgt_t).mean().item()
    exact_acc = (pred_t == tgt_t).float().mean().item()
    return mae, exact_acc


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Meta_Abd model")
    parser.add_argument("--task", choices=["sum", "product"], required=True)
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--max-examples", type=int, default=None, help="Optional limit per test file")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    data_root = get_default_data_root()
    _, imgs_test = load_mnist(data_root=data_root)

    model = Net(outdim=10).to(device)
    state = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    if args.task == "sum":
        program = SUM_PROGRAM
        test_files = [
            ("len 5", data_root / "monadic" / "mysum_full_test.yaml"),
            ("len 10", data_root / "monadic" / "mysum_full_test_10.yaml"),
            ("len 100", data_root / "monadic" / "mysum_full_test_100.yaml"),
        ]
        log_mae = False
    else:
        program = PRODUCT_PROGRAM
        test_files = [
            ("len 5", data_root / "monadic" / "myprod_full_test.yaml"),
            ("len 10", data_root / "monadic" / "myprod_full_test_10.yaml"),
            ("len 15", data_root / "monadic" / "myprod_full_test_15.yaml"),
        ]
        log_mae = True

    print(f"Evaluating task={args.task} with program:\n{program.pretty()}\n")
    for label, path in test_files:
        if not path.exists():
            print(f"[{label}] Missing file: {path}")
            continue
        examples = load_monadic_yaml(path, max_examples=args.max_examples)
        mae, exact = evaluate_monadic(model, examples, imgs_test, program, device, log_mae=log_mae)
        metric = "log-MAE" if log_mae else "MAE"
        print(f"[{label}] {metric}: {mae:.4f} | Exact match: {exact * 100:.2f}% ({len(examples)} examples)")


if __name__ == "__main__":
    main()
