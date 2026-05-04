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
from torch.utils.data import Dataset, DataLoader, random_split
from torchinfo import summary

ROOT = "/home/user/ptbxlplus/"
CMB = "/home/user/centered_mb/test/"
ST = "/home/user/centered_mb/statements.csv"
WD = "/home/user/tests/"
DIM = (12, 270)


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
    
train_ds.transform = ChannelNormalize(mean,std)

# %% DataLoader
train_ds, val_ds = random_split(train_ds, [0.8,0.2])
v = []
for x,_ in val_ds:
    v.append(x.unsqueeze(0))
val_ds = torch.cat(v, dim=0)

train_dl = DataLoader(train_ds, batch_size=32, shuffle=True)

sig, lbl = next(iter(train_dl))
for idx in range(10):
    sig_i = sig[idx]
    lbl_i = lbl[idx]
    plt.plot(sig_i[0], color="red" if lbl_i == "MI" else "green")
plt.show()


# %% MODEL
DEPTH_NF = 30
WIDTH_NN = DIM[1]*3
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
    def __init__(self,mode, init_zeros=True):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=(3,5), padding=(1,2))
        self.conv2 = nn.Conv2d(6,6, kernel_size=(3,5), padding=(1,2))
        self.pool1 = nn.AvgPool2d(2,2)
        self.conv3 = nn.Conv2d(6,12, kernel_size=(3,5), padding=(1,2))
        #self.conv4 = nf.nn.Conv2d(12,12, kernel_size=(3,5), padding=(1,2))
        self.pool2 = nn.AvgPool2d(2,2)
        if(mode == "channel"):
            self.fc1   = nn.Linear(804,DIM[0]*DIM[1])
        if(mode=="checkerboard"):
            self.fc1   = nn.Linear(1188,DIM[0]*DIM[1])
        self.tanh = nn.Tanh()
        #self.fc2   = nf.nn.Linear(DIM[0]*DIM[1], DIM[0]*DIM[1])
        if(init_zeros):
            nn.init.zeros_(self.fc1.weight)
            nn.init.zeros_(self.fc1.bias)

    def forward(self, x):
        batch_size,d0,d1 = x.shape
        x = x.unsqueeze(1) # add channel dimension
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pool1(x)
        x = F.relu(self.conv3(x))
        #x = F.relu(self.conv4(x))
        x = self.pool2(x)
        x = x.flatten(start_dim=1)
        x = self.fc1(x)
        x = self.tanh(x) # equal to output_fn = "tanh"
        #x = F.relu(self.fc1(x))
        #x = self.fc2(x)
        x= x.reshape(batch_size, d0*2, d1)
        return x
        
net_type = 'cnn'
flows = []
for f in range(DEPTH_NF):
    if net_type == 'mlp':
        param_map = FlattenedMLP(
            layers=[(DIM[0] * DIM[1]) // 2, WIDTH_NN, WIDTH_NN, DIM[0] * DIM[1]],
            init_zeros=True,
            output_fn="tanh",
        )
    elif net_type == 'cnn':
        if(f%2==0):
            param_map = CustomCNN(mode="channel")
        else:
            param_map = CustomCNN(mode="checkerboard")
        #param_map.forward(torch.zeros(64,DIM[0]//2,DIM[1]))
        #nf.nn.init.zeros_(param_map.fc1.weight)
        #nf.nn.init.zeros_(param_map.fc2.weight)
        #nf.nn.init.zeros_(param_map.fc1.bias)
        #nf.nn.init.zeros_(param_map.fc2.bias)
    else:
        raise NotImplementedError
    # Add flow layer
    if(f%2==0):
        flows.append(nf.flows.AffineCouplingBlock(param_map, split_mode="channel"))
    else:
        flows.append(nf.flows.AffineCouplingBlock(param_map, split_mode="checkerboard"))
    # Swap dimensions
    flows.append(nf.flows.Permute(DIM[0] * DIM[1], mode="swap"))

model = nf.NormalizingFlow(base, flows)
summary(model, (64, DIM[0], DIM[1]))

# %% TRAINING
epochs = 500
show_epoch = epochs / 50

loss_hist = np.array([])
val_loss_hist = np.array([])
device = torch.device("cuda")
model = model.to(device)
val_ds = val_ds.to(device)
print(torch.cuda.memory_summary(device=0, abbreviated=True))
# %%
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-5)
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
    loss_hist = np.append(loss_hist, acc_loss)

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
#%%
# Plot loss
#tmp = loss_hist
#loss_hist = loss_hist/64
print(loss_hist)
# plt.figure(figsize=(10, 10))
#plt.yscale('log')
plt.plot(loss_hist, label="train loss")
plt.plot(val_loss_hist, label="val loss")
#plt.ylim(-10000, 100000)
plt.legend()
plt.show()

# plt.clf()
# %%
