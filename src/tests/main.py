# %%
import ecg_plot
import copy
import time
import torch
import random
import numpy as np
from torchinfo import summary
from matplotlib import pyplot as plt
from src.data.dataset import getDataLoaders
from src.train import conditioned_train_loop, st_train_loop
from src.models.flows import TestNormFlow, CondNormFlow
from src.models.autoencoder import ECGEncoder
from src.models.dummy_conditioner import DummyConditioner
from src.utils.plot import plot_ecg_12leads, plot_loss
from src.utils.logger import Logger

import os
os.environ['CONFIG_FILE'] = '/home/user/config/dummy_cond'
from src.utils.config import (
    SEED,
    CMB,
    ST,
    NOISE_VAR,
    BATCH_SIZE,
    INTERACTIVE,
    DEVICE,
    LR,
    WD,
    EPOCHS,
    COND_TYPE,
    N_MAIN,
    MAIN_PMAP,
    MAIN_TYPE,
    FIN_PMAP,
    FIN_TYPE,
    PERM_TYPE,
    N_FIN,
    SPLIT_MODE,
    FLOW_PRE,
    TRAINABLE_DIST,
    COND_PRE,
    COND_TRAINABLE,
    SAMP_TEMP,
)
# %% setup logger and config

# config_override('/home/user/config/dummy_cond.ini')
# logger = Logger(
#    CONFIG,
#    [
#        "besttrainloss",
#        "finaltrainloss",
#        "bestvallos",
#        "finalvallos",
#        "trainigtime",
#    ],
# )
# experiment_number = logger.experiment_number

# %% DATASET
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
# CMB = '/home/user/data/centered_mb_mi_100hz/training'
# ST = '/home/user/data/centered_mb_mi_100hz/statements.csv'
# NOISE_VAR=0.03
train_dl, val_dl = getDataLoaders(
    CMB, ST, noise_var=NOISE_VAR, batch_size=BATCH_SIZE, ds_type="test_conditional"
)
dim = next(iter(train_dl))[0][0].shape
sig, lbl = next(iter(train_dl))

if INTERACTIVE:
    for idx in range(10):
        sig_i = sig[idx]
        lbl_i = lbl[idx]
        plt.plot(sig_i[0])  # , color="red" if lbl_i == "MI" else "green")
    plt.show()
# %% MODELS
if COND_TYPE == "ECGEncoder":
    conditioner = ECGEncoder()
elif COND_TYPE == "DummyConditioner":
    conditioner = DummyConditioner()
if COND_PRE:
    conditioner.load_state_dict(torch.load(COND_PRE, weights_only=True))
if not COND_TRAINABLE:
    conditioner.eval()  # to prevent training the encoder

model = CondNormFlow(
    dim,
    N_MAIN,
    MAIN_TYPE,
    MAIN_PMAP,
    N_FIN,
    FIN_TYPE,
    FIN_PMAP,
    PERM_TYPE,
    trainable=TRAINABLE_DIST,
    split_mode=SPLIT_MODE,
)
if FLOW_PRE:
    model.load_state_dict(torch.load(FLOW_PRE, weights_only=True))
# summary(model,(64, dim[0],dim[1]),, depth=5)


# %% TRAIN WITH SELF CONDITIONING
"""
SC_EPOCHS = 100
n_show = 4
print(f"beginning {SC_EPOCHS} epochs of conditioning training with lr={LR}, wd={WD}")
training_time = time.time()
loss_hist, val_loss_hist = conditioned_train_loop(model, conditioner, lr=LR, weight_decay= WD, device=DEVICE, epochs=SC_EPOCHS, train_dl=train_dl, val_dl=val_dl, n_show=n_show, INTERACTIVE=INTERACTIVE)
training_time = time.time()-training_time

plot_loss(
    loss_hist,
    val_loss_hist,
    interactive=INTERACTIVE,
    #path = f"{OUT_PATH}{experiment_number}_loss.png"
)"""

# %% TRAIN WITHOUT CONDITIONING

n_show = 10
print(
    f"beginning {EPOCHS} epochs of training without conditioning with lr={LR}, wd={WD}"
)
training_time = time.time()
loss_hist, val_loss_hist = conditioned_train_loop(
    model,
    conditioner,
    lr=LR,
    weight_decay=WD,
    device=DEVICE,
    epochs=EPOCHS,
    train_dl=train_dl,
    val_dl=val_dl,
    n_show=n_show,
    INTERACTIVE=INTERACTIVE,
)
training_time = time.time() - training_time

plot_loss(
    loss_hist,
    val_loss_hist,
    interactive=INTERACTIVE,
    # path = f"{OUT_PATH}{experiment_number}_loss.png"
)
# %% Sample
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
model.eval()

x, _ = model.sample(3, context=torch.zeros((3, 2, 40), device=DEVICE))
for x_i in x:
    ecg_plot.plot(
        x_i.detach().to("cpu").numpy(),
        sample_rate=100,
        columns=3,
        title=f"Sampled signal t={model.q0.temperature}",
    )
    plt.gcf().set_size_inches(4, 6)

model.q0.temperature = SAMP_TEMP

x, _ = model.sample(3, context=torch.zeros((3, 2, 40), device=DEVICE))
for x_i in x:
    ecg_plot.plot(
        x_i.detach().to("cpu").numpy(),
        sample_rate=100,
        columns=3,
        title=f"Sampled signal t={model.q0.temperature}",
    )
    plt.gcf().set_size_inches(4, 6)
# %% Real
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
model.eval()
x, _ = next(iter(train_dl))
# x,_= model.sample(3,context=torch.zeros((3,2,40),device=DEVICE))
for x_i in x[:3]:
    ecg_plot.plot(x_i.detach().to("cpu").numpy(), sample_rate=100, columns=3)
    plt.gcf().set_size_inches(4, 6)

# %% FINETUNE
"""
train_dl, val_dl = getDataLoaders('/home/user/data/centered_mb_staff/train/', ST, noise_var=NOISE_VAR, batch_size=BATCH_SIZE, ds_type='conditional')
print(f'train size: {len(train_dl)}, val size: {len(val_dl)}')
F_EPOCHS = 300
n_show=4
print(f"beginning {F_EPOCHS} epochs of conditioned training with lr={LR}, wd={WD}")
loss_hist, val_loss_hist = conditioned_train_loop(model, conditioner, lr=LR, weight_decay= WD, device=DEVICE, epochs=F_EPOCHS, train_dl=train_dl, val_dl=val_dl, n_show=n_show, INTERACTIVE=INTERACTIVE)
"""
# %%
"""
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
model.eval()
real,context = next(iter(train_dl))#np.random.randn(2, 40) * 0.5  # simulate 10s at 500 Hz (values in mV)
c1 = conditioner(context[:3].to(DEVICE))
c2 = torch.zeros_like(c1)

gauss_sample,log_q = model.q0(3, context = c2)
z = copy.deepcopy(gauss_sample)
for flow in model.flows:
    z, _ = flow(z,context=c1)

sampled1 = z.cpu().detach()
#sampled = model.inverse(gauss_sample,c1).cpu().detach()
plot_ecg_12leads(real[:3],row2=sampled1, title=('real', 'sampled'),path='.')
plot_ecg_12leads(context[:3],row2=sampled1, title=('context', 'sampled'),path='.')
# %%
#sampled, _ = model.sample(2, context=c[:2])

z = copy.deepcopy(gauss_sample)
for flow in model.flows:
    z, _ = flow(z,context=c2)

sampled2 = z.cpu().detach()
plot_ecg_12leads(sampled1,row2=sampled2, title=(['with conditioning','without conditioning']))
"""
# %%
