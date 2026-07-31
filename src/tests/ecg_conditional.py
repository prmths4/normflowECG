# %%
import os
import copy
import time
import torch
import random
import ecg_plot
import numpy as np
from torchinfo import summary
from matplotlib import pyplot as plt

from src.data.dataset import getDataLoaders
from src.train import conditioned_train_loop
from src.models.flows import TestNormFlow, CondNormFlow
from src.models.autoencoder import ECGEncoder
from src.models.dummy_conditioner import DummyConditioner

os.environ["CONFIG_FILE"] = "/home/user/config/self_cond_test/default.ini"
from src.utils.config import * #import config variables (upper case)
from src.utils.plot import plot_ecg_12leads, plot_loss,ecg_confidence_band,plot_st_elevation
from src.utils.logger import Logger
# %% setup logger and config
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
train_dl, val_dl = getDataLoaders(CMB, ST, noise_var=NOISE_VAR, batch_size=BATCH_SIZE, ds_type='self_conditional')
dim = next(iter(train_dl))[0][0].shape
sig, lbl = next(iter(train_dl))

if INTERACTIVE:
    for idx in range(10):
        sig_i = sig[idx]
        lbl_i = lbl[idx]
        plt.plot(sig_i[0], color="red" if lbl_i == "MI" else "green")
    plt.show()
# %% MODELS
if COND_TYPE =='ECGEncoder':
    conditioner = ECGEncoder()
    conditioner.load_state_dict(torch.load('/home/user/src/models/pretrained_encoder.pt', weights_only=True))
if COND_TYPE =='DummyConditioner':
    conditioner = DummyConditioner()
#encoder.eval() #to prevent training the encoder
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
#summary(model,(64, dim[0],dim[1]),, depth=5)

# %% TRAIN
n_show = 10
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

best_train_loss = min(loss_hist)
final_train_loss = loss_hist[-1]

best_val_loss = min(val_loss_hist)
final_val_loss = val_loss_hist[-1]

logged_values = [
    best_train_loss,
    final_train_loss,
    best_val_loss,
    final_val_loss,
    training_time,

]
logger.log(
    logged_values
)
# %%
train_dl, val_dl = getDataLoaders(
    CMB, ST, noise_var=0, batch_size=3, ds_type="self_conditional"
)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
model.eval()
_,context = next(iter(train_dl))#np.random.randn(2, 40) * 0.5  # simulate 10s at 500 Hz (values in mV)
c1 = conditioner(context[:3].to(DEVICE))
c2 = torch.zeros_like(c1)
model.q0.temperatere = 0.5
gauss_sample,log_q = model.q0(3, context = c2)
z = copy.deepcopy(gauss_sample)
for flow in model.flows:
    z, _ = flow(z,context=c1)

sampled1 = z.cpu().detach()
#sampled = model.inverse(gauss_sample,c1).cpu().detach()
#plot_ecg_12leads(context[:3],title=('context'))
#plot_ecg_12leads(sampled1,title=('sampled'))
#sampled, _ = model.sample(2, context=c[:2])

z = copy.deepcopy(gauss_sample)
for flow in model.flows:
    z, _ = flow(z,context=c2)

sampled2 = z.cpu().detach()
#plot_ecg_12leads(sampled2, title=('without conditioning'))

for n,x_i in enumerate(context[:3]):
    ecg_plot.plot(x_i.detach().to("cpu").numpy(), sample_rate=100, columns=3,title=f'real {n}')
    plt.gcf().set_size_inches(4, 6)
    plt.savefig(f'{OUT_PATH}out_context_{n}.pdf')
for n,x_i in enumerate(sampled1[:3]):
    ecg_plot.plot(x_i.detach().to("cpu").numpy(), sample_rate=100, columns=3,title=f'sampled {n}')
    plt.gcf().set_size_inches(4, 6)
    plt.savefig(f'{OUT_PATH}out_samp_{n}.pdf')
for n,x_i in enumerate(sampled2[:3]):
    ecg_plot.plot(x_i.detach().to("cpu").numpy(), sample_rate=100, columns=3,title=f'without c {n}')
    plt.gcf().set_size_inches(4, 6)
    plt.savefig(f'{OUT_PATH}out_wc_{n}.pdf')
# %%
train_dl, val_dl = getDataLoaders(
    CMB, ST, noise_var=0, batch_size=1, ds_type="self_conditional"
)
model.q0.temperature = SAMP_TEMP

g_mi = np.concatenate([batch[0] for batch in train_dl], axis=0)
g_norm = np.concatenate([batch[1] for batch in train_dl], axis=0)
g_gen = model.sample(10_000, context=torch.zeros((10_000, 2, 40), device=DEVICE))
g_gen = g_gen[0].detach().cpu().numpy()
# g_norm =model.sample(10_000, context = torch.zeros((10_000,2,40),device = DEVICE))[0].detach().cpu().numpy()

len_st_e = 8
start_st_e = 12
# %%
ecg_confidence_band(
    g_mi,
    g_gen,
    figsize=(15,7),
    bars=[start_st_e, start_st_e + len_st_e],
    interactive=INTERACTIVE,
    path=f"{OUT_PATH}{experiment_number}_confidence_band_temp{SAMP_TEMP}.pdf",
)

# %% ST-elevation
ste_mi = g_mi.T[start_st_e : start_st_e + len_st_e, :, :].mean(axis=0)
ste_norm = g_norm.T[start_st_e : start_st_e + len_st_e, :, :].mean(axis=0)
ste_gen = g_gen.T[start_st_e : start_st_e + len_st_e].mean(axis=0)

print(ste_mi.mean(axis=0))
print(ste_norm.mean(axis=0))
print(ste_gen.shape)
plot_st_elevation(
    [ste_norm, ste_mi, ste_gen], path=f"{OUT_PATH}{experiment_number}_st_elevation.pdf"
)
