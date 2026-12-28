# Meta_Abd - Hướng dẫn chạy

## 1. Huấn luyện (Train)

### Cumulative Sum (Tổng tích lũy)
```bash
python run_sum.py --epochs 20 --n-examples 3000 --n-batches 3000 --batch-vars 7 --batch-size 64 --nn-epochs 1 --lr 0.01 --lr-growth 0 --seed 42 --save-path models/sum_full.pt
```

### Cumulative Product (Tích tích lũy)
```bash
python run_product.py --epochs 20 --n-examples 3000 --n-batches 3000 --batch-vars 7 --batch-size 64 --nn-epochs 2 --lr 0.001 --gamma 0.9 --seed 42 --save-path models/prod_full.pt
```

Thêm `--one-shot-pretrain` nếu muốn tiền huấn luyện (1 ảnh mỗi chữ số `0..9`):
```bash
python run_sum.py --epochs 15 --n-examples 3000 --n-batches 3000 --one-shot-pretrain --seed 42 --save-path models/sum_full.pt
```

## 2. Đánh giá (Evaluate)

```bash
python eval_model.py --task sum --model-path models/sum_full.pt
python eval_model.py --task product --model-path models/prod_full.pt
```

## 3. Demo trên tập test MNIST(đổi seed để thay bộ ảnh)

```bash
python demo.py --task sum --model-path models/sum_full.pt --n-samples 5 --seed 42
python demo.py --task product --model-path models/prod_full.pt --n-samples 5 --seed 42
```

Tắt preview ASCII: thêm `--no-ascii`. Ảnh ghép đầu vào được lưu trong `demo_outputs/`.

## 4. Dự đoán trên ảnh mới

Mỗi chữ số là 1 file ảnh riêng (`.png`, `.jpg`, ...):
```bash
python predict.py --task sum --model-path models/sum_full.pt --images img1.png img2.png img3.png
python predict.py --task product --model-path models/prod_full.pt --images img1.png img2.png img3.png
```