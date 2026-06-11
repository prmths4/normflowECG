# %%
import time
import torch
import random
import numpy as np
from torchinfo import summary
from matplotlib import pyplot as plt

from src.data.dataset import getDataLoaders
from src.train.train import conditioned_train_loop
from src.models.flows import TestNormFlow
from src.models.autoencoder import ECGEncoder
from src.utils.config import * #import config variables (upper case)
from src.utils.plot import plot_ecg_12leads, plot_loss
from src.utils.logger import Logger
# %% setup logger and config
'''
#config_override('/home/user/config/default.ini')
logger = Logger(
    c.CONFIG,
    [
        "besttrainloss",
        "finaltrainloss",
        "bestvallos",
        "finalvallos",
        "trainigtime",
    ],
)
experiment_number = logger.experiment_number
'''
# %% DATASET
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
train_dl, val_dl = getDataLoaders(CMB, ST, noise_var=NOISE_VAR, batch_size=BATCH_SIZE, ds_type='test_conditional')
dim = next(iter(train_dl))[0][0].shape
sig, lbl = next(iter(train_dl))

if INTERACTIVE:
    for idx in range(10):
        sig_i = sig[idx]
        lbl_i = lbl[idx]
        plt.plot(sig_i[0], color="red" if lbl_i == "MI" else "green")
    plt.show()
# %% MODELS
conditioner = ECGEncoder()
conditioner.load_state_dict(torch.load('/home/user/src/models/pretrained_encoder.pt', weights_only=True))
#encoder.eval() #to prevent training the encoder
model = CondNormFlow(
    dim,
    N_MAIN, 
    'ConditionalAffineCouplingBlock',
    'WideConvCond',
    0,
    '',
    '',
    PERM_TYPE,
    trainable=TRAINABLE_DIST
)
#summary(model,(64, dim[0],dim[1]))

# %% TRAIN
n_show = 100
training_time = time.time()
loss_hist, val_loss_hist = conditioned_train_loop(model, conditioner, lr=LR, weight_decay= WD, device=DEVICE, epochs=EPOCHS, train_dl=train_dl, val_dl=val_dl, n_show=n_show, INTERACTIVE=INTERACTIVE)
training_time = time.time()-training_time

# %% PLOT
plot_loss(
    loss_hist,
    val_loss_hist,
    interactive=INTERACTIVE,
    #path = f"{OUT_PATH}{experiment_number}_loss.png"
)

n_samp = 5
#context = 
sampled, _ = model.sample(n_samp).cpu.detach()
plot_ecg_12leads