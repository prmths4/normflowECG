# %%
import random
import torch
import numpy as np
#from matplotlib import pyplot as plt
from src.utils.plot import *
from src.data.dataset import getDataLoaders
from src.models.autoencoder import ECGAutoEncoder
from src.train import autoenc_train_loop as train_loop

SEED = 42
CLASS = 'normal'
SF = 100
DATA = f'/home/user/data/centered_mb_{CLASS}_{SF}hz/'
CMB = DATA+'training/'
ST = DATA+'statements.csv'
NOISE_VAR = 0.1
BATCH_SIZE = 128
INTERACTIVE = True

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
train_dl, val_dl = getDataLoaders(CMB, ST, noise_var=NOISE_VAR, batch_size=BATCH_SIZE)
dim = next(iter(train_dl))[0][0].shape
sig, lbl = next(iter(train_dl))


plot_ecg_12leads(sig[:10], interactive=INTERACTIVE)

model = ECGAutoEncoder()
device = torch.device('cuda')

loss_hist, val_loss_hist = train_loop(
    model=model,
    lr= 1e-4,
    weight_decay=1e-5,
    device=device,
    epochs=200,
    train_dl=train_dl,
    val_dl=val_dl,
    n_show=10,
    INTERACTIVE=INTERACTIVE)

torch.save(model.encoder.state_dict(),'/home/user/src/models/pretrained_encoder.pt')
torch.save(model.decoder.state_dict(),'/home/user/src/models/pretrained_decoder.pt')
# %%
plot_loss(loss_hist, val_loss_hist, title='encoder trainig', ylim=(0,0.002))

# %%
model.eval()
x,_ = next(iter(val_dl))
x_hat = model.forward(x.to(device))[0].cpu().detach().numpy()
x = x[0].cpu()
plot_ecg_12leads([x,x_hat],colors=['grey','green'],interactive=INTERACTIVE)
# %%
