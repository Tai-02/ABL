import argparse
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch

from meta_abd_engine import PRODUCT_PROGRAM, SUM_PROGRAM
from perception import Net


def preprocess_image(image_path: Path) -> torch.Tensor:
    img = Image.open(image_path).convert("L")
    arr = np.array(img, dtype=np.float32)

    if arr.mean() > 127.0:
        img = ImageOps.invert(img)
        arr = np.array(img, dtype=np.float32)

    mask = arr > 30.0
    if mask.any():
        ys, xs = np.where(mask)
        y0, y1 = ys.min(), ys.max() + 1
        x0, x1 = xs.min(), xs.max() + 1
        crop = img.crop((x0, y0, x1, y1))
        w, h = crop.size
        if w > h:
            new_w = 20
            new_h = max(1, int(round(20.0 * h / w)))
        else:
            new_h = 20
            new_w = max(1, int(round(20.0 * w / h)))
        crop = crop.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (28, 28), color=0)
        canvas.paste(crop, ((28 - new_w) // 2, (28 - new_h) // 2))
        img = canvas
    else:
        img = img.resize((28, 28), Image.Resampling.LANCZOS)

    tensor = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)
    return tensor.unsqueeze(0)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["sum", "product"], default="sum")
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--images", nargs="+", required=True)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main():
    args = parse_args()
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    model = Net(outdim=10).to(device)
    state = torch.load(args.model_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    paths = [Path(p) for p in args.images]
    tensors = [preprocess_image(p) for p in paths]
    batch = torch.stack(tensors, dim=0).to(device)

    with torch.no_grad():
        probs = torch.exp(model(batch)).cpu().numpy()

    pred_digits = probs.argmax(axis=1).tolist()
    confs = [float(probs[i, d]) for i, d in enumerate(pred_digits)]

    program = SUM_PROGRAM if args.task == "sum" else PRODUCT_PROGRAM
    y_pred = program.execute(pred_digits)
    op_sym = " + " if args.task == "sum" else " * "
    expr = op_sym.join(str(d) for d in pred_digits)

    print(f"Task: {args.task}")
    for p, d, c in zip(paths, pred_digits, confs):
        print(f"  {p.name} -> {d} ({c * 100:.1f}%)")
    print(f"Output: {expr} = {y_pred}")


if __name__ == "__main__":
    main()
