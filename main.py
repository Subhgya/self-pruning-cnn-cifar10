import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import copy, json, os

from models.cnn_model import CNN
from train import train_model
from prune import apply_pruning
from utils import get_model_size, measure_inference_time, evaluate_model
from visualize import plot_accuracy, plot_sparsity, plot_confusion_matrix
from config import BATCH_SIZE, LR

import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

base_path = os.path.join(BASE_DIR, "results", "plots")

os.makedirs(base_path, exist_ok=True)

# Dataset
transform = transforms.Compose([transforms.ToTensor()])

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True, transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# Model
model = CNN()
optimizer = optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.CrossEntropyLoss()

# BEFORE
size_before = get_model_size(model)
sample = torch.randn(1, 3, 32, 32)
time_before = measure_inference_time(model, sample)

# TRAIN
model, acc_list, sparsity_list = train_model(model, train_loader, optimizer, loss_fn)

model_before = copy.deepcopy(model)

# PRUNE
model = apply_pruning(model)

# TEST
test_acc, preds, labels = evaluate_model(model, test_loader)
print(f"Test Accuracy: {test_acc:.4f}")

# AFTER
size_after = get_model_size(model)
time_after = measure_inference_time(model, sample)

# Save metrics
metrics = {
    "size_before": size_before,
    "size_after": size_after,
    "time_before": time_before,
    "time_after": time_after,
    "train_accuracy": acc_list[-1],
    "test_accuracy": test_acc,
    "sparsity": sparsity_list[-1]
}

with open("results/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

# Plots
acc_path = os.path.join(base_path, "accuracy.png")
print("DEBUG PATH:", acc_path)
plot_accuracy(acc_list, acc_path)
sparsity_path = os.path.join(base_path, "sparsity.png")
print("DEBUG PATH:", sparsity_path)
plot_sparsity(sparsity_list, sparsity_path)
plot_confusion_matrix(labels, preds, os.path.join(base_path, "confusion_matrix.png"))

print("Done! Check results folder.")