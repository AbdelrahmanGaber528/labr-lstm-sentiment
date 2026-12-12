import torch

def evaluate_val_loss(model, val_loader, criterion, device):

    total_loss = 0.0
    total_samples = 0

    model.eval()
    with torch.no_grad():
        for X_batch, Y_batch in val_loader:
            X_batch = X_batch.to(device , non_blocking=True)
            Y_batch = Y_batch.to(device, non_blocking=True)

            outputs = model(X_batch)
            loss = criterion(outputs, Y_batch)

            total_loss += loss.item() * X_batch.size(0)
            total_samples += X_batch.size(0)

    return total_loss / total_samples