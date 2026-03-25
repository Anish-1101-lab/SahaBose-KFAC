# Verification Commands (Prepared, Not Executed)

## Script smoke runs

```bash
python src/train_cifar.py --epochs 1 --batch-size 32
python src/train_mnist.py
python src/train_qa_model.py --epochs 1 --dataset-size 16 --batch-size 2
python src/train_rnns.py --epochs 1 --steps-per-epoch 5
python src/train_text_classification.py
python src/train_transformer.py --epochs 1 --max-steps 5 --batch-size 4
```

## Expected output pattern

```text
src/results/<run_name>/<timestamp>/
```
