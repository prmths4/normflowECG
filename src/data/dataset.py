#%%
import os
import torch
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from torchvision.transforms import v2
from torch.utils.data import Dataset, DataLoader, random_split

class ChannelNormalize:
    def __init__(self, mean, std):
        self.mean = torch.as_tensor(mean).view(-1, 1)
        self.std = torch.as_tensor(std).view(-1, 1)

    def __call__(self, x):
        return (x - self.mean.to(x.device)) / self.std.to(x.device)


class GaussianNoise:
    def __init__(self, var):
        self.var = var

    def __call__(self, x):
        return x + (self.var**0.5) * torch.randn_like(x)

class ECGCond(Dataset):
    def __init__(self, data_folder,statements, transform=None):
        self.dir = data_folder
        self.signals = os.listdir(data_folder+'inflation')
        self.transform = transform
    def __len__(self):
        return len(self.signals)
    def __getitem__(self, idx):
        inf_name = self.signals[idx]
        base_name = inf_name.split('_')[0]+'_0000'
        path = os.path.join(self.dir,'baseline',base_name)
        signal_norm = np.loadtxt(path,delimiter=',', skiprows=1).T
        path = os.path.join(self.dir,'inflation',inf_name)
        signal_mi = np.loadtxt(path,delimiter=',', skiprows=1).T
        out_norm = torch.FloatTensor(signal_norm)
        out_mi = torch.FloatTensor(signal_mi)
        if(self.transform):
            out_mi = self.transform(out_mi)
            out_norm = self.transform(out_norm)

        return out_mi,out_norm
 
class ECGUncCond(Dataset):
    def __init__(self, data_folder, statements, transform=None):
        self.statements = pd.read_csv(statements, sep=",")
        self.dir = data_folder
        subfolder = data_folder.split('/')[-2]
        self.signals_mi = self.statements[(self.statements['statement']=='MI') & (self.statements['subfolder']==subfolder)].reset_index()['ecg_id']
        self.signals_norm = self.statements[(self.statements['statement']=='NORM') & (self.statements['subfolder']==subfolder)].reset_index()['ecg_id']
        self.signals_norm = self.signals_norm.sample(frac=1)
        self.transform = transform

    def __len__(self):
        return len(self.signals_mi)-1

    def __getitem__(self, idx):
        path_mi = os.path.join(self.dir, f'{self.signals_mi[idx]:0>6}_medians')
        path_norm = os.path.join(self.dir, f'{self.signals_norm[idx]:0>6}_medians')

        signal = np.loadtxt(path_mi, delimiter=",", skiprows=1).T
        condition = np.loadtxt(path_norm, delimiter=',', skiprows=1).T
        
        out = torch.FloatTensor(signal)
        condition = torch.FloatTensor(condition)

        if self.transform:
            out = self.transform(out)
            condition = self.transform(condition)

        return out, condition 
    
class SelfCondDataset(Dataset):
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
        
        out = torch.FloatTensor(signal)
        ct  = GaussianNoise(0)
        conditioner = ct(out)

        if self.transform:
            out = self.transform(out)

        return out, conditioner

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

def get_mean_std(train_ds, data_folder):
    try:
        mean = pickle.load(open(os.path.join(data_folder , "precomputed_mean", "rb")))
        std = pickle.load(open(os.path.join(data_folder , "precomputed_std", "rb")))
        print("Loaded precomputed values")
    except FileNotFoundError:
        print("Computing mean and std")

        first = True
        for data, _ in train_ds:
            if first:
                acc = data
                first = False
            else:
                acc = torch.cat((acc, data), dim=1)
        print(acc.shape)
        mean = acc.mean(dim=1)
        std = acc.std(dim=1)
        pickle.dump(mean, open(os.path.join(data_folder, "precomputed_mean"), "wb"))
        pickle.dump(std, open(os.path.join(data_folder, "precomputed_std"), "wb"))
    print(f"std:{std}, mean: {mean}")
    return mean, std



def getDataLoaders(
    data_folder,
    statements,
    ds_type = 'normal',
    split=[0.8, 0.2],
    train_transforms=[],
    val_transforms=[],
    noise_var=0,
    batch_size=128,
    normalization=False,
):
    match(ds_type):
        case 'normal':
            dataset_class = ECGDataset
        case 'self_conditional':
            dataset_class = SelfCondDataset
        case 'conditional':
            dataset_class = ECGCond
        case 'uncorrelated_conditional':
            dataset_class = ECGUncCond

        case _:
            raise NotImplementedError
        
    ds = dataset_class(data_folder, statements)
    train_ds, val_ds = random_split(ds, split)
    if normalization:
        mean, std = get_mean_std(ds, data_folder)
        val_transforms.append(ChannelNormalize(mean, std))
        train_transforms.append(ChannelNormalize(mean, std))
    train_transforms.append(GaussianNoise(noise_var))
    if(len(val_transforms)>0):
        val_ds.transforms = v2.Compose(val_transforms)
    train_ds.transforms = v2.Compose(train_transforms)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size, shuffle=True)
    return train_dl, val_dl

# %% DataLoader
# v = []
# for x,_ in val_ds:
#    v.append(x.unsqueeze(0))
# val_ds = torch.cat(v, dim=0)
if __name__ == "__main__":
    DATA = "/home/user/data/centered_mb_all_100hz/"
    train_dl, val_dl = getDataLoaders(DATA + "training/", DATA + "statements.csv", ds_type='uncorrelated_conditional')

    sig, lbl = next(iter(train_dl))
    for idx in range(10):
        sig_i = sig[idx]
        lbl_i = lbl[idx]
        plt.plot(sig_i[0], color="red" if lbl_i == "MI" else "green")
    plt.show()

# %%
