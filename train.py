from config import EPOCHS
from utils import get_sparsity

def train_model(model, train_loader, optimizer, loss_fn):
    acc_list = []
    sparsity_list = []

    for epoch in range(EPOCHS):
        correct, total = 0, 0

        for x, y in train_loader:
            pred = model(x)
            loss = loss_fn(pred, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            _, predicted = pred.max(1)
            correct += (predicted == y).sum().item()
            total += y.size(0)

        acc = correct / total
        acc_list.append(acc)
        sparsity_list.append(get_sparsity(model))

        print(f"Epoch {epoch+1}: Acc={acc:.4f}, Sparsity={sparsity_list[-1]:.4f}")

    return model, acc_list, sparsity_list