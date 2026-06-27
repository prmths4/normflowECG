import os
import sys
import torch
import configparser

CONFIG = configparser.ConfigParser()

if len(sys.argv) > 1 and "ipykernel" not in sys.argv[0]:
    config_file =sys.argv[1]
    INTERACTIVE = False
else:
    config_file = os.environ.get('CONFIG_FILE')
    config_file = config_file if config_file is not None else ''
    INTERACTIVE = True

CONFIG.read(config_file)

#----------------------- DATA ------------------------------------
SF = CONFIG.getint("data", "SampleFrequency", fallback=100)
CLASS = CONFIG.get("data", "ECGClass", fallback='mi')
DATA = CONFIG.get(
    "data", "DataFolder", fallback=f"/home/user/data/centered_mb_{CLASS}_{SF}hz/"
)
CMB = CONFIG.get("data", "TrainSubfolder", fallback=DATA + "training/")
ST = CONFIG.get("data", "StatementsFile", fallback=DATA + "statements.csv")

#-------------------- PREPROCESSING ---------------------------------
NOISE_VAR = CONFIG.getfloat("preprocessing", "NoiseVariance", fallback=.0)

#----------------------- FLOW ------------------------------------
TRAINABLE_DIST = CONFIG.getboolean("flow", "TrainableBaseDistribution", fallback=False)
N_MAIN = CONFIG.getint("flow", "NMainBlocks", fallback=5)
MAIN_TYPE = CONFIG.get("flow", "MainBlockType", fallback='ConditionalAffineCouplingBlock')
MAIN_PMAP = CONFIG.get("flow", "MainParamMap", fallback='FCCCond')
FIN_PMAP = CONFIG.get("flow", "FinalParamMap", fallback='WideConvCond')
FIN_TYPE = CONFIG.get("flow", "FinalBlockType", fallback='ConditionalAffineCouplingBlock')
PERM_TYPE = CONFIG.get("flow", "PermutationType", fallback='InvertibleAffine')
N_FIN = CONFIG.getint("flow", "NFinalBlocks", fallback=5)
FLOW_PRE = CONFIG.get('flow', 'Pretrained', fallback=False)
SPLIT_MODE = CONFIG.get('flow', 'SplitMode', fallback='alternating')
SAMP_TEMP = CONFIG.getfloat('flow', 'SamplingTemperature', fallback=1.)

#-------------------- CONDITIONER --------------------------------
COND_TYPE = CONFIG.get('conditioner', 'Type', fallback='DummyConditioner')
COND_PRE = CONFIG.getboolean('conditioner', 'Pretrained', fallback=False)
COND_TRAINABLE = CONFIG.getboolean('conditioner', 'Trainable', fallback=True)

#----------------------- TRAIN -----------------------------------
LR = CONFIG.getfloat("train", "LearningRate", fallback=1e-4)
WD = CONFIG.getfloat("train", "WeightDecay", fallback=1e-5)
EPOCHS = CONFIG.getint("train", "Epochs", fallback=150)
DEVICE = torch.device(CONFIG.get("train", "Device", fallback='cuda'))
BATCH_SIZE = CONFIG.getint("train", "BatchSize", fallback=256)
SEED = CONFIG.getint("train", "Seed", fallback=42)

#----------------------- FINETUNE -----------------------------------
F_LR = CONFIG.getfloat("finetune", "LearningRate", fallback=1e-4)
F_WD = CONFIG.getfloat("finetune", "WeightDecay", fallback=1e-5)
F_EPOCHS = CONFIG.getint("finetune", "Epochs", fallback=0)
F_BATCH_SIZE = CONFIG.getint("finetune", "BatchSize", fallback=256)

#------------------------ OUT -------------------------------------
LOG_FILE = CONFIG.get("out", "LogFile", fallback='log.csv')
OUT_PATH = CONFIG.get("out", "OutputDirectory", fallback='/home/user/out/test')
SKIP_DUP = CONFIG.getboolean("out", "SkipDuplicates", fallback=not INTERACTIVE)