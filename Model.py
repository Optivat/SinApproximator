import torch
import torch.nn as nn
import torch.utils.data as data

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

from tqdm import tqdm

class SinDataset(data.Dataset):
    def __init__(self, num_samples):
        self.data = None
        self.num_samples = num_samples
        self.x = torch.linspace(0, 2 * torch.pi, num_samples, dtype=torch.float32).unsqueeze(1)
        self.y = torch.sin(self.x)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]

class SinModule(nn.Module):
    def __init__(self, num_inputs, num_hidden, num_outputs):
        super().__init__()
        #Using tan(h) since its from -1 to 1, which matches the range of sin(x)
        self.net = nn.Sequential(
            nn.Linear(num_inputs, num_hidden),
            nn.Tanh(),
            nn.Linear(num_hidden, num_hidden),
            nn.Tanh(),
            nn.Linear(num_hidden, num_hidden),
            nn.Tanh(),
            nn.Linear(num_hidden, num_outputs),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # squeeze to match label shape
    def train_model(self, optimizer, data_loader, loss_module, device, num_epochs=100, scheduler=None):
        # Set model to train mode
        self.train()

        # Training loop
        for epoch in tqdm(range(num_epochs)):
            for data_inputs, data_labels in data_loader:

                ## Step 1: Move input data to device (only strictly necessary if we use GPU)
                data_inputs = data_inputs.to(device)
                data_labels = data_labels.to(device).squeeze(-1)

                ## Step 2: Run the model on the input data
                preds = self(data_inputs)

                ## Step 3: Calculate the loss
                loss = loss_module(preds, data_labels)

                ## Step 4: Perform backpropagation
                # Before calculating the gradients, we need to ensure that they are all zero.
                # The gradients would not be overwritten, but actually added to the existing ones.
                optimizer.zero_grad()
                # Perform backpropagation
                loss.backward()

                ## Step 5: Update the parameters
                optimizer.step()

            # Step the scheduler after each epoch
            if scheduler is not None:
                scheduler.step()
    def eval_model(self, data_loader, device, tolerance=0.1):
        self.eval()
        mse_sum = 0.0
        total_count = 0
        within_tol = 0

        with torch.no_grad():
            for data_inputs, data_labels in data_loader:
                data_inputs = data_inputs.to(device)
                data_labels = data_labels.to(device).float().squeeze(-1)

                preds = self(data_inputs)  # keep preds shape [batch, 1]

                # accumulate squared error and count
                mse_sum += ((preds - data_labels) ** 2).sum().item()
                total_count += data_labels.numel()

                # accuracy: percent of samples with absolute error <= tolerance
                within_tol += (torch.abs(preds - data_labels) <= tolerance).sum().item()

        mse = mse_sum / total_count if total_count else float('nan')
        acc_pct = 100.0 * within_tol / total_count if total_count else float('nan')

        print(f"MSE of the model: {mse:0.6f}")
        print(f"Accuracy of the model: {acc_pct:0.6f}")

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print("Device", device)

model = SinModule(num_inputs=1, num_hidden=128, num_outputs=1).to(device)
dataset = SinDataset(num_samples=1000)
#
# data_loader = data.DataLoader(dataset=dataset, batch_size=32, shuffle=True)
# loss_module = nn.MSELoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
# scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1000, eta_min=1e-6)
#
# model.train_model(optimizer=optimizer, data_loader=data_loader, loss_module=loss_module, num_epochs=1000, device=device, scheduler=scheduler)
#
# state_dict = model.state_dict()
# torch.save(state_dict, "model.tar")
#
# model.eval_model(data_loader, device)

print("Testing...")

# 1. Create model with same architecture
# Load model
loaded_model = SinModule(num_inputs=1, num_hidden=128, num_outputs=1).to(device)
state_dict = torch.load("model.tar", map_location=device)
loaded_model.load_state_dict(state_dict)
loaded_model.eval()

# Predict for a single value
x = torch.tensor([[1.5]], dtype=torch.float32).to(device)  # shape [1, 1]
with torch.no_grad():
    prediction = loaded_model(x)
print(f"sin({x.item():.4f}) ≈ {prediction.item():.4f}  (actual: {torch.sin(x).item():.4f})")

# Predict for multiple values
x_batch = torch.linspace(0, 4 * 3.1416, 50, dtype=torch.float32).unsqueeze(1).to(device)
with torch.no_grad():
    preds = loaded_model(x_batch)

# Plot predictions vs actual
x_np = x_batch.cpu().numpy()
plt.figure(figsize=(12, 4))
plt.plot(x_np, torch.sin(x_batch).cpu().numpy(), label="Actual sin(x)")
plt.plot(x_np, preds.cpu().numpy(), '--', label="Model prediction")
plt.legend()
plt.grid()
plt.title("Model vs Actual sin(x)")
plt.show()

print("Dataset size", len(dataset))
print("Dataset 0", dataset[0])
print(model)
