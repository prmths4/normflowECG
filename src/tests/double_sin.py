import os
from tqdm import tqdm
import normflows as nf
import torch
import numpy as np
from matplotlib import pyplot as plt

DIM = 128  # signal length
NCLS = 2  # number of classes (normal or shifted)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LAYERS = 16
WIDTH = 32
interval = np.linspace(0, 10, DIM)

base = nf.distributions.base.ClassCondDiagGaussian(
    DIM, NCLS
)  # DIM dimensions, NCLS classes


def scaled_sin(x, a, b):
    return np.sin(x * a + b)


def gen_cond_flow(layers=32, width=32):
    flows = []
    for i in range(layers):
        param_map = nf.nets.MLP(
            [int(DIM / 2), width, width, DIM], init_zeros=True, output_fn="tanh"
        )
        # Add flow layer
        flows.append(nf.flows.AffineCouplingBlock(param_map, split_mode="channel"))
        # Swap dimensions
        flows.append(nf.flows.Permute(int(DIM), mode="swap"))

    # Construct flow model
    model = nf.ClassCondFlow(base, flows)
    return model


def generate_data(interval, labels):
    return np.asarray(
        [scaled_sin(interval, 1 + l, 1 + l) + np.random.rand(DIM) - 0.5 for l in labels]
    )


def train_model(model, x, y, max_iter, show_iter=0):
    loss_hist = np.array([])
    optimizer = torch.optim.Adam(model.parameters(), lr=6e-4, weight_decay=1e-6)
    for it in (pbar := tqdm(range(max_iter))):
        optimizer.zero_grad()

        # Compute loss
        loss = model.forward_kld(x, y)
        pbar.set_description(str(loss.detach().to("cpu")))

        # Do backprop and optimizer step
        # if ~(torch.isnan(loss) | torch.isinf(loss)):
        #    loss.backward()
        #    optimizer.step()
        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: Invalid loss value at epoch {it + 1}")
            continue
        # not needed with tanh
        # loss = torch.clamp(loss, -1e6, 1e6)
        loss.backward()
        # Clip gradients for stability (not needed with tanh)
        # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        # Log loss
        loss_hist = np.append(loss_hist, loss.to("cpu").data.numpy())

        # Plot samples from learned distribution
        if show_iter > 0 and (it + 1) % show_iter == 0:
            model.eval()
            with torch.no_grad():
                n_samp = 2
                sampled_0, _ = model.sample(y=torch.full((n_samp,), 0).to(DEVICE))
                sampled_1, _ = model.sample(y=torch.full((n_samp,), 1).to(DEVICE))
                plt.plot(interval, sampled_0.cpu().numpy().T, color="red")
                plt.plot(interval, sampled_1.cpu().numpy().T, color="blue")
                plt.savefig(f"{current_dir}/img/batch_{it + 1}.png")
                plt.clf()
            model.train()
    return loss_hist

if __name__ == "__main__":
    current_dir = "/home/user/tests"
    model = gen_cond_flow(LAYERS, WIDTH)
    model = model.to(DEVICE)

    max_iter = 1000  # 1000
    num_samples = 1000  # 2**9
    show_iter = max_iter / 10

    y = np.random.randint(NCLS, size=DIM)
    x = generate_data(interval, y)
    print(x.shape, y.shape, interval.shape)
    plt.plot(interval, x[y == 0].T, color="red")
    plt.plot(interval, x[y == 1].T, color="blue")
    plt.savefig(f"{current_dir}/img/test.png")
    plt.clf()
    x = torch.FloatTensor(x).to(DEVICE)
    y = torch.from_numpy(y).to(DEVICE)
    print(x.shape)

    loss = train_model(model, x, y, max_iter, show_iter)

    # Plot loss
    print(loss)
    # plt.figure(figsize=(10, 10))
    plt.plot(loss, label="loss")
    # plt.ylim(-1000, 1000)
    plt.legend()
    plt.savefig(f"{current_dir}/img/loss.png")
    plt.clf()
