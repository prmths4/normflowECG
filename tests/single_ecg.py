# %% imports
import os
import torch
import ecg_plot
import numpy as np
import pandas as pd
from tqdm import tqdm
import normflows as nf
from matplotlib import pyplot as plt
from torch.utils.data import Dataset,DataLoader
from torchinfo import summary

ROOT = "/home/user/ptbxlplus/"
CMB = "/home/user/centered_mb/test/"
ST = "/home/user/centered_mb/statements.csv"
WD = "/home/user/tests/"
DIM = (12,270)


# %% LOAD DATASET
#ecg = []
#for umb in tqdm(os.listdir(CMB)):
#    ecg.append(np.loadtxt(CMB+umb,delimiter=',', skiprows=1).T)
#    break
#ecg = np.asarray(ecg)
#print(ecg.shape)
#DIM = ecg[0].shape
#ecg_plot.plot(ecg[0], sample_rate=500)
#ecg_plot.show()

# %% Dataset
class ECGDataset(Dataset):
    def __init__(self, data_folder, statements, transform=None):
        self.statements = pd.read_csv(statements,sep=',')
        self.dir = data_folder
        self.signals = os.listdir(data_folder)
        self.transform = transform
    def __len__(self):
        return len(self.signals)
    def __getitem__(self, idx):
        path = os.path.join(self.dir, self.signals[idx])
        signal = np.loadtxt(path,delimiter=',', skiprows=1).T
        s_num = int(self.signals[idx][:6])
        label = self.statements[self.statements['ecg_id'] == s_num]['statement'].values[0]
        return torch.FloatTensor(signal), label
        
train_ds = ECGDataset(CMB, ST)
train_ds[4]

# %% DataLoader
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)
sig,lbl = next(iter(train_dl))
for idx in range(10):
    sig_i = sig[idx]
    lbl_i = lbl[idx]
    plt.plot(sig_i[0],color='red' if lbl_i=="MI" else 'green')
plt.show()


# %% MODEL
DEPTH_NF = 16
WIDTH_NN = 270*12#DIM[0]*DIM[1]
base = nf.distributions.base.DiagGaussian(DIM, trainable=False)
class FlattenedMLP(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module        
    def forward(self, x):
        batch_size,d0,d1 = x.shape
        x = x.reshape(batch_size, d0*d1)
        output = self.module(x)
        output = output.reshape(batch_size,d0*2,d1)
        return output
    
flows=[]
for f in range(DEPTH_NF):
    mlp = nf.nets.MLP([(DIM[0]*DIM[1])//2 , WIDTH_NN, WIDTH_NN, (DIM[0]*DIM[1])], init_zeros=True, output_fn="tanh")
    param_map = FlattenedMLP(mlp)
    # Add flow layer
    flows.append(nf.flows.AffineCouplingBlock(param_map, split_mode="channel"))
    # Swap dimensions
    flows.append(nf.flows.Permute(DIM[0]*DIM[1], mode="swap"))

model = nf.NormalizingFlow(base, flows)
summary(model, (64, DIM[0], DIM[1]))

# %% TRAINING
epochs = 100  # 1000
show_epoch = epochs / 10

loss_hist = np.array([])
device = torch.device("cuda")
model = model.to(device)
print(torch.cuda.memory_summary(device=0, abbreviated=True))
# %%
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
#optimizer = torch.optim.SGD(model.parameters(), lr=6e-4, weight_decay=1e-6)
for epoch in (pbar := tqdm(range(epochs))):
    optimizer.zero_grad()

    for b_num, batch in enumerate(train_dl):
        batch,lbls = batch
        batch = batch.to(device)
        # Compute loss
        loss = model.forward_kld(batch)
        pbar.set_description(f"loss at {b_num}:{loss.detach().to('cpu').data.numpy()}")

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: Invalid loss value at epoch {epoch + 1} batch {b_num}")
            continue

        loss.backward()
        optimizer.step()
        # Append loss
        loss_hist = np.append(loss_hist, loss.detach().to("cpu").data.numpy())

    # Plot samples from learned distribution
    if (epoch + 1) % show_epoch == 0:
        model.eval()
        with torch.no_grad():
            n_samp = 5
            sampled, _ = model.sample(n_samp)
            plt.plot(sampled[:,0,:].cpu().numpy().T)
            #plt.savefig(f"{current_dir}/img/batch_{it + 1}.png")
            #plt.clf()
            plt.show()
        model.train()

# Plot loss
print(loss_hist)
# plt.figure(figsize=(10, 10))
plt.plot(loss_hist, label="loss")
#plt.ylim(-1000, 1000)
plt.show()
#plt.clf()
# %%
