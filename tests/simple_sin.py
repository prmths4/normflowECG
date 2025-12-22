import torch
import os
import numpy as np
import normflows as nf
from matplotlib import pyplot as plt
from tqdm import tqdm
import random

DIM = 128


def scaled_sin(x, a, b):
    return np.sin(x * a + b)


current_dir = os.getcwd()

interval = np.linspace(0, 10, DIM)
y = [scaled_sin(interval, 2, 1) + np.random.rand(DIM) for _ in range(10)]
plt.plot(interval, np.array(y).T)
plt.savefig(f"{current_dir}/img/test.png")
plt.clf()
# base distribution
base = nf.distributions.base.DiagGaussian(DIM)

# real_nvp network
num_layers = 128
flows = []
for i in range(num_layers):
    param_map = nf.nets.MLP([int(DIM / 2), 512, 512, DIM], init_zeros=True)
    # Add flow layer
    flows.append(nf.flows.AffineCouplingBlock(param_map, split_mode="channel"))
    # Swap dimensions
    flows.append(nf.flows.Permute(int(DIM / 2), mode="checkerboard"))

# Construct flow model
model = nf.NormalizingFlow(base, flows)

# Train model
max_iter = 100  # 1000
num_samples = 30  # 2**9
show_iter = 10

loss_hist = np.array([])
device = torch.device("cpu")
model = model.to(device)
# Get training samplest
# x = [scaled_sin(interval, 2, 1) + np.random.rand(DIM) for _ in range(num_samples)]  # target.sample(num_samples).to(device)
x = [
    scaled_sin(interval, 2, 1) for _ in range(num_samples)
]  # target.sample(num_samples).to(device)
x = torch.FloatTensor(np.array(x)).to(device)
print(x.shape)
optimizer = torch.optim.Adam(model.parameters(), lr=6e-4, weight_decay=1e-6)

for it in (pbar := tqdm(range(max_iter))):
    optimizer.zero_grad()

    # Compute loss
    loss = model.forward_kld(x)
    pbar.set_description(str(loss.detach().to("cpu")))

    # Do backprop and optimizer step
    # if ~(torch.isnan(loss) | torch.isinf(loss)):
    #    loss.backward()
    #    optimizer.step()
    if torch.isnan(loss) or torch.isinf(loss):
        print(f"Warning: Invalid loss value at epoch {it + 1}")
        continue

    loss = torch.clamp(loss, -1e6, 1e6)
    loss.backward()
    # Clip gradients for stability
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    # Log loss
    loss_hist = np.append(loss_hist, loss.to("cpu").data.numpy())

    # Plot samples from learned distribution
    if (it + 1) % show_iter == 0:
        model.eval()
        with torch.no_grad():
            n_samp = 3
            sampled, _ = model.sample(n_samp)
            plt.plot(interval, sampled.detach().numpy().T)
            plt.savefig(f"{current_dir}/img/batch_{it + 1}.png")
            plt.clf()
        model.train()

# Plot loss
print(loss_hist)
# plt.figure(figsize=(10, 10))
plt.plot(loss_hist, label="loss")
plt.ylim(-1000, 1000)
plt.legend()
plt.savefig(f"{current_dir}/img/loss.png")
plt.clf()
