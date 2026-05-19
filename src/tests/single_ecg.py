# %% imports
import sys
import torch
import random
import numpy as np
import configparser
import pandas as pd
from scipy import signal
from torchinfo import summary
from matplotlib import pyplot as plt
from src.data.dataset import getDataLoaders
from src.models.flows import TestNormFlow
from src.train.train import train_loop

INTERACTIVE=True
config = configparser.ConfigParser()
if len(sys.argv)>1:
    config.read(sys.argv[1])
    INTERACTIVE=False


SF = config.getint('data','SampleFrequency',fallback=100)
CLASS = config.get('data', 'ECGClass', fallback='normal')
DATA = config.get('data','DataFolder',fallback=f"/home/user/data/centered_mb_{CLASS}_{SF}hz/")
CMB = config.get('data','TrainSubfolder', fallback=DATA+"training/")
ST = config.get('data','StatementsFile',fallback=DATA+"statements.csv")
BATCH_SIZE = config.getint('train','BatchSize',fallback=256)
NOISE_VAR = config.getfloat('preprocessing','NoiseVariance',fallback= 0.01)
TRAINABLE_DIST = config.getboolean('flow','TrainableBaseDistribution',fallback=False)
N_MAIN = config.getint('flow','NMainBlocks',fallback=12)
MAIN_TYPE = config.get('flow','MainBlockType', fallback='AffineCouplingBlock')
MAIN_PMAP = config.get('flow', 'MainParamMap', fallback='SimpleMLP')
FIN_PMAP = config.get('flow','FinalParamMap', fallback='FullyConnectedConvBlock' )
FIN_TYPE = config.get('flow','FinalBlockType', fallback='AffineCouplingBlock')
PERM_TYPE = config.get('flow', 'PermutationType', fallback='Permute')
N_FIN = config.getint('flow','NEndBlocks',fallback= 0)
LR = config.getfloat('train','LearningRate',fallback=2e-4)
WD = config.getfloat('train','WeightDecay',fallback=1e-5)
EPOCHS = config.getint('train','Epochs',fallback=300)
DEVICE = torch.device(config.get('train','Device',fallback= 'cuda'))
NOTES = config.get('out','ExperimentNotes', fallback='')
LOG_FILE = config.get('out','LogFile', fallback='log.csv')
OUT_PATH = config.get('out','OutputDirectory', fallback='/home/user/src/tests/single_ecg_out/')
SEED = config.getint('train','Seed',fallback=42)

experiment_number = 0
try:
    log = pd.read_csv(open(OUT_PATH+LOG_FILE,'r'))
    experiment_number = log['ExperimentNumber'].max()+1
except (Exception,pd.errors.EmptyDataError):
#    print(e)
    experiment_number=0


# %% DATASET
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
train_dl, val_dl = getDataLoaders(CMB,ST,noise_var=NOISE_VAR,batch_size=BATCH_SIZE)
dim = next(iter(train_dl))[0][0].shape
sig, lbl = next(iter(train_dl))

if(INTERACTIVE):
    for idx in range(10):
        sig_i = sig[idx]
        lbl_i = lbl[idx]
        plt.plot(sig_i[0], color="red" if lbl_i == "MI" else "green")
    plt.show()

# %% MODEL
model = TestNormFlow(dim, N_MAIN, MAIN_TYPE, MAIN_PMAP, N_FIN,FIN_TYPE, FIN_PMAP, PERM_TYPE, trainable=TRAINABLE_DIST)
summary(model, (64, dim[0], dim[1]))

# %% TRAINING
n_show = 100
loss_hist, val_loss_hist = train_loop(model, LR, WD, DEVICE, EPOCHS, train_dl, val_dl, n_show, INTERACTIVE)

# %% Write Log
best_train_loss = min(loss_hist)
best_val_loss = min(val_loss_hist)
final_train_loss = loss_hist[-1]
final_val_loss = loss_hist[-1]
training_time=-1
hyperparam = [experiment_number, SF,CLASS,NOISE_VAR,TRAINABLE_DIST,N_MAIN,MAIN_TYPE, MAIN_PMAP,N_FIN,FIN_TYPE,FIN_PMAP,PERM_TYPE,BATCH_SIZE,LR,WD,EPOCHS,DEVICE,NOTES, best_train_loss, final_train_loss, best_val_loss, final_val_loss,training_time]

try:
    with open(OUT_PATH+LOG_FILE, 'r') as logfile:
        log = pd.read_csv(logfile)
except (FileNotFoundError,pd.errors.EmptyDataError):
    log = pd.DataFrame(columns=['ExperimentNumber','SampleFrequency','ECGClass', 'NoiseVariance', 'TrainableBaseDistribution', 'NMainBlocks','MainBlockType', 'MainParamMap', 'NFinalBlock','FinalBlockType', 'FinalParamMap', 'PermutationType', 'BatchSize', 'LearningRate', 'WeightDecay', 'Epochs', 'Device', 'Notes', 'BestTrainLoss','FinalTrainLoss','BestValLoss','FinalTrainLoss','TrainingTime'])
finally: 
    log.loc[len(log)] = hyperparam
    with open(OUT_PATH+LOG_FILE,'w') as logfile:
        log.to_csv(logfile, index=False)
#%% Plot loss
plt.title(f"net depth {N_MAIN}\nbatch size:{BATCH_SIZE}\n gaussian noise var {NOISE_VAR}")
plt.plot(loss_hist, label="train loss")
plt.plot(val_loss_hist, label="val loss")
#plt.ylim(-10000, 10000)
plt.legend()
if(INTERACTIVE):
    plt.show()
else:
    plt.savefig(f"{OUT_PATH}{experiment_number}_loss.png")
    plt.clf()
# %% plot sampled ECGs
n_samp = 5
sampled, _ = model.sample(n_samp)
plt.plot(sampled[:,0,:].cpu().detach().numpy().T)

if INTERACTIVE:
    plt.show()
else:
    plt.savefig(f"{OUT_PATH}{experiment_number}_samples.png")
    plt.clf()

if(INTERACTIVE):
    b,a = signal.butter(4,[0.5,50], btype='band',fs=SF)
    filtered = [signal.filtfilt(b,a, x[1,:].cpu().detach().numpy(),axis=0) for x in sampled]
    plt.plot(np.array(filtered).T)
    plt.show()
