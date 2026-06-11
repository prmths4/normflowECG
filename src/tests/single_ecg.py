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

defaultconfig = "/home/user/config/default.ini"
customconfig = "/home/user/src/tests/test500.ini"
config = configparser.ConfigParser()
if len(sys.argv) > 1 and "ipykernel" not in sys.argv[0]:
    config.read([defaultconfig, sys.argv[1]])
    INTERACTIVE = False
else:
    config.read([defaultconfig, customconfig])
    config["out"]["SkipDuplicates"] = "False"
    INTERACTIVE = True


SF = config.getint("data", "SampleFrequency")
CLASS = config.get("data", "ECGClass")
DATA = config.get(
    "data", "DataFolder", fallback=f"/home/user/data/centered_mb_{CLASS}_{SF}hz/"
)
CMB = config.get("data", "TrainSubfolder", fallback=DATA + "training/")
ST = config.get("data", "StatementsFile", fallback=DATA + "statements.csv")
BATCH_SIZE = config.getint("train", "BatchSize")
NOISE_VAR = config.getfloat("preprocessing", "NoiseVariance")
TRAINABLE_DIST = config.getboolean("flow", "TrainableBaseDistribution")
N_MAIN = config.getint("flow", "NMainBlocks")
MAIN_TYPE = config.get("flow", "MainBlockType")
MAIN_PMAP = config.get("flow", "MainParamMap")
FIN_PMAP = config.get("flow", "FinalParamMap")
FIN_TYPE = config.get("flow", "FinalBlockType")
PERM_TYPE = config.get("flow", "PermutationType")
N_FIN = config.getint("flow", "NFinalBlocks")
LR = config.getfloat("train", "LearningRate")
WD = config.getfloat("train", "WeightDecay")
EPOCHS = config.getint("train", "Epochs")
DEVICE = torch.device(config.get("train", "Device"))
# NOTES = config.get("out", "ExperimentNotes")
LOG_FILE = config.get("out", "LogFile")
OUT_PATH = config.get("out", "OutputDirectory")
SEED = config.getint("train", "Seed")
SKIP_DUP = config.getboolean("out", "SkipDuplicates")
FILTER_SIGNAL = False

logger = Logger(
    config,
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
