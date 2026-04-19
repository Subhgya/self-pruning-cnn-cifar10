# 🚀 Self-Pruning CNN on CIFAR-10

## 📌 Overview

This project implements a **CNN with pruning techniques** to improve efficiency on real-world image data.

Dataset: CIFAR-10

---

## 🧠 Approach

* CNN for feature extraction
* Unstructured pruning (weights)
* Structured pruning (filters)
* Evaluation using test accuracy

---

## 📊 Results

| Metric        | Before  | After   |
| ------------- | ------- | ------- |
| Accuracy      | ~70–75% | ~65–70% |
| Test Accuracy | —       | ~65–70% |
| Sparsity      | 0%      | ~60–80% |
| Model Size    | Reduced | Smaller |

---

## 📈 Visualizations

### Accuracy

![Accuracy](results/plots/accuracy.png)

### Sparsity

![Sparsity](results/plots/sparsity.png)

### Confusion Matrix

![Confusion Matrix](results/plots/confusion_matrix.png)

---

## ⚙️ Run

```bash
pip install -r requirements.txt
python main.py
```

---

## 🧠 Key Insights

* CNN handles complex data better than MLP
* Pruning reduces model size significantly
* Trade-off between accuracy and efficiency

---

## 🚀 Future Work

* Gradual pruning
* ResNet pruning
* Deployment optimization

---

## 🧑‍💻 Tech Stack

* PyTorch
* Python
* Matplotlib
