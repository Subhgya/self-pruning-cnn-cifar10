import torch.nn.utils.prune as prune
from config import PRUNE_AMOUNT, STRUCTURED_AMOUNT

def apply_pruning(model):
    prune.l1_unstructured(model.conv1, "weight", amount=PRUNE_AMOUNT)
    prune.l1_unstructured(model.conv2, "weight", amount=PRUNE_AMOUNT)
    prune.l1_unstructured(model.fc1, "weight", amount=PRUNE_AMOUNT)

    prune.ln_structured(model.conv1, "weight", amount=STRUCTURED_AMOUNT, n=2, dim=0)

    for layer in [model.conv1, model.conv2, model.fc1]:
        prune.remove(layer, "weight")

    return model