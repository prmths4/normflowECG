# %% imports
import os
import torch
from torch import nn
import ecg_plot
import numpy as np
import pandas as pd
from tqdm import tqdm
import normflows as nf
from matplotlib import pyplot as plt
import torch.nn.functional as F
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader, random_split
from torchinfo import summary

ROOT = "/home/user/ptbxlplus/"
CMB = "/home/user/centered_mb/test/"
ST = "/home/user/centered_mb/statements.csv"
WD = "/home/user/tests/"
DIM = (12, 270)
BATCH_SIZE = 256
NOISE_VAR = 0.1


# %% LOAD DATASET
# ecg = []
# for umb in tqdm(os.listdir(CMB)):
#    ecg.append(np.loadtxt(CMB+umb,delimiter=',', skiprows=1).T)
#    break
# ecg = np.asarray(ecg)
# print(ecg.shape)
# DIM = ecg[0].shape
# ecg_plot.plot(ecg[0], sample_rate=500)
# ecg_plot.show()


# %% Dataset
torch.cuda.manual_seed_all(42)
class ECGDataset(Dataset):
    def __init__(self, data_folder, statements, transform=None):
        self.statements = pd.read_csv(statements, sep=",")
        self.dir = data_folder
        self.signals = os.listdir(data_folder)
        self.transform = transform

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        path = os.path.join(self.dir, self.signals[idx])
        signal = np.loadtxt(path, delimiter=",", skiprows=1).T
        s_num = int(self.signals[idx][:6])
        label = self.statements[self.statements["ecg_id"] == s_num]["statement"].values[
            0
        ]
        out = torch.FloatTensor(signal)
        if self.transform:
            out = self.transform(out)
        return out, label


train_ds = ECGDataset(CMB, ST)
train_ds[4]
# %% normalize dataset using mean and std
first=True
for data,_ in train_ds:
    if (first):
        acc = data
        first=False
    else:
        acc = torch.cat((acc, data), dim=1)
print(acc.shape)
mean = acc.mean(dim=1)
std = acc.std(dim=1)
print(f"std:{std}, mean: {mean}")

class ChannelNormalize:
    def __init__(self,mean,std):
        self.mean = torch.as_tensor(mean).view(-1,1)
        self.std = torch.as_tensor(std).view(-1,1)
    def __call__(self, x):
        return (x-self.mean.to(x.device)) / self.std.to(x.device)
class GaussianNoise:
    def __init__(self,var):
        self.var = var
    def ___call__(self, x):
        return x + (self.var**0.5)*torch.randn_like(x)
train_ds, val_ds = random_split(train_ds, [0.8,0.2])
train_ds.transform = v2.Compose([ChannelNormalize(mean,std), GaussianNoise(NOISE_VAR)])
val_ds.transform = ChannelNormalize(mean,std)

# %% DataLoader
v = []
for x,_ in val_ds:
    v.append(x.unsqueeze(0))
val_ds = torch.cat(v, dim=0)

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

sig, lbl = next(iter(train_dl))
for idx in range(10):
    sig_i = sig[idx]
    lbl_i = lbl[idx]
    plt.plot(sig_i[0], color="red" if lbl_i == "MI" else "green")
plt.show()


# %% MODEL
DEPTH_NF = 32
base = nf.distributions.base.DiagGaussian(DIM)#, trainable=False)


class FlattenedMLP(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.mlp = nf.nets.MLP(**kwargs)

    def forward(self, x):
        batch_size, d0, d1 = x.shape
        x = x.reshape(batch_size, d0 * d1)
        output = self.mlp(x)
        output = output.reshape(batch_size, d0 * 2, d1)
        return output

class CustomCNN(torch.nn.Module):
    def __init__(self,mode,f_act=nn.ReLU,f_out=nn.Tanh):
        super().__init__()
        if(mode=='channel'):
            ch = 6
        elif(mode == "checkerboard"):
            ch = 12
        else:
            raise NameError
        self.conv1 = nn.Conv1d(ch, 12, 3, stride=2)
        self.conv2 = nn.Conv1d(12,24, 3, stride=2)
        self.conv3 = nn.Conv1d(24,48, 3, stride=2)
        self.conv_t1 = nn.ConvTranspose1d(48,24,3,stride=2)
        if(mode =='checkerboard'):
            self.conv_t2 = nn.ConvTranspose1d(24,12,3,stride=2)
            self.conv_t3 = nn.ConvTranspose1d(12,ch*2,3,stride=2)
        if(mode=='channel'):
            self.conv_t2 = nn.ConvTranspose1d(24,12,5,stride=2)
            self.conv_t3 = nn.ConvTranspose1d(12,ch*2,6,stride=2)
        self.f_act = f_act() # default ReLU()
        self.f_out = f_out() # default Tanh()

    def forward(self, x):
        x = self.f_act(self.conv1(x))
        x = self.f_act(self.conv2(x))
        x = self.f_act(self.conv3(x))
        x = self.f_act(self.conv_t1(x))
        x = self.f_act(self.conv_t2(x))
        x = self.f_out(self.conv_t3(x))
        return x

net_type = 'cnn'
flows = []
for f in range(DEPTH_NF):
    #nf.flows.GlowBlock()
    if(f%2==0):
        param_map = CustomCNN(mode="channel")
        flows.append(nf.flows.AffineCouplingBlock(param_map, split_mode="channel"))
    else:
        param_map = CustomCNN(mode="checkerboard")
        flows.append(nf.flows.AffineCouplingBlock(param_map, split_mode="checkerboard"))
    # Swap dimensions
    flows.append(nf.flows.Permute(DIM[0] * DIM[1], mode="swap"))
    #flows.append(nf.flows.Invertible1x1Conv(12))
    flows.append(nf.flows.ActNorm(DIM)) #actnorm requires a bigger batch size in order to work poperly


model = nf.NormalizingFlow(base, flows)
summary(model, (64, DIM[0], DIM[1]))

# %% TRAINING
torch.cuda.manual_seed_all(42)
epochs = 250
show_epoch = epochs / 50

loss_hist = np.array([])
val_loss_hist = np.array([])
device = torch.device("cuda")
model = model.to(device)
val_ds = val_ds.to(device)
print(torch.cuda.memory_summary(device=0, abbreviated=True))
# %%
optimizer = torch.optim.Adam(model.parameters(), lr=2e-4, weight_decay=1e-5)
#optimizer = torch.optim.SGD(model.parameters(), lr=6e-4, weight_decay=1e-6)
for epoch in (pbar := tqdm(range(epochs))):
    optimizer.zero_grad()
    acc_loss = 0

    for b_num, batch in enumerate(train_dl):
        batch, lbls = batch
        batch = batch.to(device)
        # Compute loss
        loss = model.forward_kld(batch)
        pbar.set_description(f"loss at {b_num}:{loss.detach().to('cpu').data.numpy()}")

        if torch.isnan(loss) or torch.isinf(loss):
            print(f"Warning: Invalid loss value at epoch {epoch + 1} batch {b_num}")
            continue

        loss.backward()
        optimizer.step()
        acc_loss += loss.detach().to("cpu").data.numpy()
        
    # Append loss
    loss_hist = np.append(loss_hist, acc_loss/b_num)

    # evaluation and plot
    model.eval()

    val_loss = model.forward_kld(val_ds)
    val_loss_hist = np.append(val_loss_hist, loss.detach().to('cpu').data.numpy())
    # Plot samples from learned distribution
    if (epoch + 1) % show_epoch == 0:
        with torch.no_grad():
            n_samp = 3
            sampled, _ = model.sample(n_samp)
            plt.plot(sampled[:, 0, :].cpu().numpy().T)
            # plt.savefig(f"{current_dir}/img/batch_{it + 1}.png")
            # plt.clf()
            plt.show()
    
    model.train()
#loss_hist = loss_hist/64
#%%
# Plot loss
#tmp = loss_hist
print(loss_hist)
# plt.figure(figsize=(10, 10))
#plt.yscale('log')
plt.title(f"net depth {DEPTH_NF}\nbatch size:{BATCH_SIZE}\n gaussian noise var {NOISE_VAR}")
plt.plot(loss_hist, label="train loss")
plt.plot(val_loss_hist, label="val loss")
#plt.ylim(-10000, 10000)
plt.legend()
plt.show()

# plt.clf()
# %%
