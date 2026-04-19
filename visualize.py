import os
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np


def plot_accuracy(acc, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    plt.figure()
    plt.plot(acc)
    plt.title("Accuracy vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid()

    plt.savefig(path)
    plt.close()


def plot_sparsity(sparsity, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    plt.figure()
    plt.plot(sparsity)
    plt.title("Sparsity vs Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Sparsity")
    plt.grid()

    plt.savefig(path)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)

    plt.figure()
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.colorbar()

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.savefig(path)
    plt.close()