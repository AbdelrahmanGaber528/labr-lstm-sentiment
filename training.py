from evaluation import evaluate_val_loss


def train_model(model, train_loader, val_loader, criterion, optimizer, device, epochs):
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        running_train_loss = 0.0
        running_train_count = 0

        model.train()
        for X_batch, Y_batch in train_loader:
            X_batch = X_batch.to(device, non_blocking=True)
            Y_batch = Y_batch.to(device, non_blocking=True)

            outputs = model(X_batch)
            loss = criterion(outputs, Y_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * X_batch.size(0)
            running_train_count += X_batch.size(0)

        train_loss = running_train_loss / running_train_count
        val_loss = evaluate_val_loss(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        print(f"Epoch [{epoch + 1}/{epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

    return train_losses, val_losses