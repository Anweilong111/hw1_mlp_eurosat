# EuroSAT_RGB MLP Classifier

This repository contains a NumPy implementation of a three-layer multilayer perceptron for the EuroSAT_RGB land-cover classification task.

The implementation follows the homework constraints:

- no PyTorch, TensorFlow, JAX, or automatic differentiation framework is used for the model or training loop;
- forward propagation, softmax cross-entropy, backpropagation, SGD, learning-rate decay, and L2 weight decay are implemented with NumPy;
- the best checkpoint is selected by validation accuracy;
- the experiment reports test accuracy, confusion matrix, training curves, first-layer weight visualization, and error analysis.

## Repository Structure

```text
.
├── configs/
│   ├── final.json
│   └── search.json
├── scripts/
│   ├── environment_snapshot.py
│   ├── gradient_check.py
│   ├── preflight.py
│   └── run_autodl.sh
├── src/
│   ├── data.py
│   ├── main.py
│   ├── metrics.py
│   ├── model.py
│   ├── reporting.py
│   ├── search.py
│   ├── train.py
│   └── visualize.py
├── requirements.txt
└── run_experiment.py
```

The EuroSAT_RGB dataset is not included in this repository.

## Environment

Install dependencies with:

```bash
python -m pip install -r requirements.txt
```

The project uses:

- NumPy
- Pillow
- Matplotlib
- tqdm
- ReportLab

## Dataset Layout

Place the dataset in a directory with one subdirectory per class:

```text
EuroSAT_RGB/
├── AnnualCrop/
├── Forest/
├── HerbaceousVegetation/
├── Highway/
├── Industrial/
├── Pasture/
├── PermanentCrop/
├── Residential/
├── River/
└── SeaLake/
```

## Run the Experiment

From the repository root:

```bash
python run_experiment.py --data-dir /path/to/EuroSAT_RGB --output-dir ./results --run-name eurosat_mlp
```

On AutoDL, the command used for the final run was:

```bash
DATA_DIR=/root/autodl-tmp/EuroSAT_RGB \
OUT_DIR=/root/autodl-tmp/hw1_results \
RUN_NAME=eurosat_mlp_autodl \
bash scripts/run_autodl.sh
```

The default final configuration is stored in `configs/final.json`. Hyperparameter search settings are stored in `configs/search.json`.

## Final Result

The final model used:

- hidden dimension: 512
- activation: tanh
- batch size: 256
- epochs: 40
- initial learning rate: 0.01
- learning-rate decay: 0.85 every 10 epochs
- L2 weight decay: 0.0005

The final test accuracy was 59.88% on the independent test split.

## Model Weights

Best checkpoint:

```text
best_model.npz
```

Download link:

```text
https://pan.baidu.com/s/1LyHnh78SHF4VZMfhyHxiow?pwd=b3f8
Extraction code: b3f8
```

## Checks

Run the gradient check:

```bash
python scripts/gradient_check.py
```

Run the preflight check:

```bash
python scripts/preflight.py --data-dir /path/to/EuroSAT_RGB --project-dir .
```
