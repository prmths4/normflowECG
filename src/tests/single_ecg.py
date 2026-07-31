# %% imports
import os
import sys
import torch
import random
import numpy as np
import configparser
import pandas as pd
from scipy import signal
from torchinfo import summary
from matplotlib import pyplot as plt

sys.path.insert(0, os.path.abspath("src"))
from src.utils.logger import Logger
from src.train.train import train_loop
from src.data.dataset import getDataLoaders
from src.utils.plot import plot_ecg_12leads, plot_loss
from src.models.flows import TestNormFlow, TestMultiscaleFlow, TestGlow
os.environ["CONFIG_FILE"] = "/home/user/config/default.ini"
from src.utils.config import SEED,CMB,ST,NOISE_VAR,BATCH_SIZE,INTERACTIVE,N_MAIN,MAIN_TYPE,MAIN_PMAP,N_FIN,FIN_TYPE,FIN_PMAP,PERM_TYPE,TRAINABLE_DIST,LR, WD, DEVICE, EPOCHS,CONFIG, SF, OUT_PATH
FILTER_SIGNAL = False

logger = Logger(
    CONFIG,
    [
        "besttrainloss",
        "finaltrainloss",
        "bestvallos",
        "finalvallos",
        "trainigtime",
    ],
)
experiment_number = logger.experiment_number
# %% DATASET
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
train_dl, val_dl = getDataLoaders(CMB, ST, noise_var=NOISE_VAR, batch_size=BATCH_SIZE)
dim = next(iter(train_dl))[0][0].shape
sig, lbl = next(iter(train_dl))

if INTERACTIVE:
    for idx in range(10):
        sig_i = sig[idx]
        lbl_i = lbl[idx]
        plt.plot(sig_i[0], color="red" if lbl_i == "MI" else "green")
    plt.show()

# %% MODEL
# model = TestMultiscaleFlow(dim, 3, N_MAIN, MAIN_TYPE, MAIN_PMAP, PERM_TYPE, trainable=False)
# model = TestGlow(dim,n_lvl=3, n_main=N_MAIN)

model = TestNormFlow(
    dim,
    N_MAIN,
    MAIN_TYPE,
    MAIN_PMAP,
    N_FIN,
    FIN_TYPE,
    FIN_PMAP,
    PERM_TYPE,
    trainable=TRAINABLE_DIST,
)
summary(model, (64, dim[0], dim[1]))

# %% TRAINING
n_show = 100
loss_hist, val_loss_hist, training_time = train_loop(
    model, LR, WD, DEVICE, EPOCHS, train_dl, val_dl, n_show, INTERACTIVE
)

# %% Write Log
best_train_loss = min(loss_hist)
best_val_loss = min(val_loss_hist)
final_train_loss = loss_hist[-1]
final_val_loss = val_loss_hist[-1]
# training_time = -1
# hyperparam = [experiment_number, SF,CLASS,NOISE_VAR,TRAINABLE_DIST,N_MAIN,MAIN_TYPE, MAIN_PMAP,N_FIN,FIN_TYPE,FIN_PMAP,PERM_TYPE,BATCH_SIZE,LR,WD,EPOCHS,DEVICE,NOTES, best_train_loss, final_train_loss, best_val_loss, final_val_loss,training_time]
logged_values = [
    best_train_loss,
    final_train_loss,
    best_val_loss,
    final_val_loss,
    training_time,
]
logger.log(logged_values)

# %% Plot loss
title = f"Experiment {experiment_number}:\n{N_MAIN} {MAIN_TYPE} {MAIN_PMAP},\n {N_FIN} {FIN_TYPE} {FIN_PMAP}"
plot_loss(
    loss_hist,
    val_loss_hist,
    title,
    interactive=INTERACTIVE,
    path=f"{OUT_PATH}{experiment_number}_loss.png",
)
# plt.ylim(-10000, 10000)
# %% plot sampled ECGs
n_samp = 5
sampled, _ = model.sample(n_samp).cpu.detach()
plot_ecg_12leads(
    sampled, interactive=INTERACTIVE, path=f"{OUT_PATH}{experiment_number}_samples.png"
)


if FILTER_SIGNAL:
    b, a = signal.butter(4, [0.5, 50], btype="band", fs=SF)
    filtered = [
        signal.filtfilt(b, a, x[1, :].cpu().detach().numpy(), axis=0) for x in sampled
    ]
    plot_ecg_12leads(
        filtered,
        interactive=INTERACTIVE,
        path=f"{OUT_PATH}{experiment_number}_filtered.png",
    )
