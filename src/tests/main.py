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
from src.utils.plot import (
    plot_ecg_12leads,
    plot_loss,
    ecg_confidence_band,
    plot_st_elevation,
)
from src.utils.logger import Logger
import os

os.environ["CONFIG_FILE"] = "/home/user/config/finetune_tests/stochastic_full.ini"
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
    SAVE,
    F_EPOCHS,
    F_BATCH_SIZE,
    F_LR,
    F_WD,
    F_SAVE,
    OUT_PATH,
    CONFIG,
    SAMPLING,
    FT_DS
)

print(SAMPLING)
print(FT_DS)
# %% setup logger and config
logger = Logger(
    CONFIG,
    [
        "besttrainloss",
        "finaltrainloss",
        "bestvallos",
        "finalvallos",
        "trainigtime",
        "bestftloss",
        "finalftloss",
    ],
)
experiment_number = logger.experiment_number
# %% DATASET
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
# CMB = '/home/user/data/centered_mb_mi_100hz/training'
# ST = '/home/user/data/centered_mb_mi_100hz/statements.csv'
# NOISE_VAR=0.03
train_dl, val_dl = getDataLoaders(
    CMB,
    ST,
    noise_var=NOISE_VAR,
    batch_size=BATCH_SIZE,
    ds_type="uncorrelated_conditional",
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

# %% TRAIN
if FLOW_PRE.lower() not in ["n", "no", "false", "none"]:
    model.load_state_dict(torch.load(FLOW_PRE, weights_only=True))
    model = model.to(DEVICE)
    best_train_loss = 0
    best_val_loss =0
    final_train_loss =0
    final_val_loss =0
    training_time=0


else:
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
        path=f"{OUT_PATH}{experiment_number}_loss.pdf",
    )
    if SAVE:
        torch.save(model.state_dict(),f'{OUT_PATH}{experiment_number}_flow.pt')
        torch.save(conditioner.state_dict(),f'{OUT_PATH}{experiment_number}_cond.pt')
    best_train_loss = min(loss_hist)
    best_val_loss = min(val_loss_hist)
    final_train_loss = loss_hist[-1]
    final_val_loss = val_loss_hist[-1]


# %% Confidence band
train_dl, val_dl = getDataLoaders(
    CMB, ST, noise_var=0, batch_size=1, ds_type="uncorrelated_conditional"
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

# model.q0.temperature = 1.0 # reset temperature for second training phase
# %% Sample
"""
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
SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
model.eval()
x, _ = next(iter(train_dl))
# x,_= model.sample(3,context=torch.zeros((3,2,40),device=DEVICE))
for x_i in x[:3]:
    ecg_plot.plot(x_i.detach().to("cpu").numpy(), sample_rate=100, columns=3,title='real')
    plt.gcf().set_size_inches(4, 6)
"""
# %% FINETUNE

train_dl, _ = getDataLoaders(
    FT_DS+'train/', #centered_mb_staff_LAD/train/",
    None,
    noise_var=NOISE_VAR,
    batch_size=F_BATCH_SIZE,
    ds_type="conditional",
    split=[0.99,0.01]
)
val_dl, _ = getDataLoaders(
    FT_DS+'test/',
    None,
    noise_var=NOISE_VAR,
    batch_size=F_BATCH_SIZE,
    ds_type='conditional',
    split=[0.9,0.1],
)
print(f"train size: {len(train_dl)}, val size: {len(val_dl)}")
n_show = 4
print(f"beginning {F_EPOCHS} epochs of conditioned training with lr={F_LR}, wd={F_WD}")
loss_hist, val_loss_hist = st_train_loop(
    model,
    conditioner,
    lr=F_LR,
    weight_decay=F_WD,
    device=DEVICE,
    epochs=F_EPOCHS,
    train_dl=train_dl,
    val_dl=val_dl,
    n_show=n_show,
    INTERACTIVE=INTERACTIVE,
    sampling_mode=SAMPLING
)
if F_SAVE:
    torch.save(model.state_dict(),f'{OUT_PATH}ft_{experiment_number}.pt')
plot_loss(
    loss_hist,
    val_loss_hist,
    interactive=INTERACTIVE,
    path=f"{OUT_PATH}{experiment_number}_ft_loss.pdf",
)

best_ft_loss = min(loss_hist) if len(loss_hist)>0 else 0
final_ft_loss = loss_hist[-1] if len(loss_hist)>0 else 0

logged_values = [
    best_train_loss,
    final_train_loss,
    best_val_loss,
    final_val_loss,
    training_time,
    best_ft_loss,
    final_ft_loss
]
logger.log(logged_values)

# %%

SEED = 0
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
model.eval()
conditioner.eval()
test_dl, _ = getDataLoaders(
    FT_DS+"test/", #centered_mb_staff_LAD/test/",
    None,
    split=[0.9,0.1],
    noise_var=NOISE_VAR,
    batch_size=F_BATCH_SIZE,
    ds_type="conditional",
)
real, context = next(
    iter(test_dl)
)  # np.random.randn(2, 40) * 0.5  # simulate 10s at 500 Hz (values in mV)
c1 = conditioner(context[:3].to(DEVICE))
c2 = torch.zeros_like(c1)

gauss_sample, log_q = model.q0(3, context=c2)
z = copy.deepcopy(gauss_sample)
for flow in model.flows:
    z, _ = flow(z, context=c1)

sampled1 = z.cpu().detach()

for n,x_i in enumerate(real[:3]):
    ecg_plot.plot(x_i.detach().to("cpu").numpy(), sample_rate=100, columns=3,title=f'real{n}')
    plt.gcf().set_size_inches(4, 6)
    plt.savefig(f'{OUT_PATH}out_ft_real_{n}.pdf')
for n,x_i in enumerate(sampled1[:3]):
    ecg_plot.plot(x_i.detach().to("cpu").numpy(), sample_rate=100, columns=3,title=f'sampled{n}')
    plt.gcf().set_size_inches(4, 6)
    plt.savefig(f'{OUT_PATH}out_ft_generated_{n}.pdf')


# %%
# sampled = model.inverse(gauss_sample,c1).cpu().detach()
plot_ecg_12leads(real[:3], row2=sampled1, title=("real", "sampled"), path=".")
plot_ecg_12leads(context[:3], row2=sampled1, title=("context", "sampled"), path=".")
# %%
# sampled, _ = model.sample(2, context=c[:2])

z = copy.deepcopy(gauss_sample)
for flow in model.flows:
    z, _ = flow(z, context=c2)

sampled2 = z.cpu().detach()
plot_ecg_12leads(
    sampled1, row2=sampled2, title=(["with conditioning", "without conditioning"])
)

# %% TEST FINETUNED MODEL
path = "/home/user/data/centered_mb_normal_100hz/"
ptbxl_norm, _ = getDataLoaders(
    path + "training/",
    path + "statements.csv",
    ds_type="normal",
    split=[0.5, 0.5],
    batch_size=1,
)
test_dl, _ = getDataLoaders(
    FT_DS+'test/', #_LAD/test/",
    None,
    split=[0.9,0.1],
    noise_var=NOISE_VAR,
    batch_size=1,
    ds_type="conditional",
)
ptbxl_norm = iter(ptbxl_norm)

loss = torch.nn.MSELoss()
staff_losses = []
ptbxl_losses = []
n=0
for y, x in test_dl:
    n+=1
    y = y.to(DEVICE)
    x = x.to(DEVICE)
    ptbxl_x, _ = next(ptbxl_norm)
    ptbxl_x = ptbxl_x.to(DEVICE)#[: len(y)].to(DEVICE)
    model.q0.temperature = SAMP_TEMP
    z1, _ = model.q0(len(y), context=x)
    z2 = copy.deepcopy(z1)

    # generation on the right condition
    c1 = conditioner(x)
    #for flow in model.flows:
    #    z1, _ = flow(z1, context=c1)
    y_hat1 = model.forward(z1, c1)
    staff_loss = loss(y, y_hat1).item()
    if not np.isnan(staff_loss):
        staff_losses.append(staff_loss)

    # generation on random beat conditioin
    c2 = conditioner(ptbxl_x)
    y_hat2 = model.forward(z2,c2)
    ptbxl_loss = loss(y, y_hat2).item()
    if not np.isnan(ptbxl_loss):
        ptbxl_losses.append(ptbxl_loss)
    #print(
    #    f"with correct conditionning:{staff_loss}\nwith random conditioning:{ptbxl_loss}\ndiff (higher the better):{ptbxl_loss - staff_loss}"
    #)
print(f'ptbxl skipped {n-len(ptbxl_losses)}')
print(f'staff skipped {n-len(staff_losses)}')
#plt.boxplot([ptbxl_losses, staff_losses], tick_labels=['ptbxl','staff'])
# %%
plt.figure(figsize=(3.5,6))
color_A = 'green'
color_B = 'purple'
bp = plt.boxplot(
            [ptbxl_losses, staff_losses],
            tick_labels=['ptbxl', 'staff'],
            patch_artist = True,
            boxprops     = dict(facecolor=color_A, alpha=0.7, linewidth=0.8, edgecolor=color_A),
            medianprops  = dict(color='white', linewidth=1.8),
            whiskerprops = dict(color=color_A, linewidth=1.0),
            capprops     = dict(color=color_A, linewidth=1.4),
            flierprops   = dict(marker='o', markerfacecolor=color_A, markersize=2.5,
                                alpha=0.4, markeredgewidth=0, linestyle='none'),
        )
bp['boxes'][1].set_facecolor(color_B)
bp['boxes'][1].set_edgecolor(color_B)
for whisker in bp['whiskers'][2:4]:  # whiskers 2-3 belong to box B
    whisker.set_color(color_B)

for cap in bp['caps'][2:4]:  # caps 2-3 belong to box B
    cap.set_color(color_B)

bp['fliers'][1].set_markerfacecolor(color_B)  # flier 1 belongs to box B
#bp['boxes'][1].set_whiskercolor(color_B)

plt.savefig(f'{OUT_PATH}{experiment_number}_MSE_comparison.pdf')

# %%
