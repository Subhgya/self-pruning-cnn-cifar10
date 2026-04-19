import time
import torch

def get_sparsity(model):
    total, zero = 0, 0
    for p in model.parameters():
        total += p.numel()
        zero += (p == 0).sum().item()
    return zero / total

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def measure_inference_time(model, sample):
    start = time.time()
    _ = model(sample)
    end = time.time()
    return (end - start) * 1000

def evaluate_model(model, test_loader):
    model.eval()
    correct, total = 0, 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in test_loader:
            outputs = model(x)
            _, predicted = outputs.max(1)

            correct += (predicted == y).sum().item()
            total += y.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    accuracy = correct / total
    return accuracy, all_preds, all_labels