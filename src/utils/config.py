import os
import sys
import torch
import configparser

CONFIG = configparser.ConfigParser()

def get_and_update(section, key, fallback=None, type=str):
    if not CONFIG.has_section(section):
        CONFIG.add_section(section)
    if not CONFIG.has_option(section,key):
        CONFIG.set(section,key,fallback)
    match type:
        case 'boolean':
            return CONFIG.getboolean(section,key)
        case 'int':
            return CONFIG.getint(section,key)
        case 'float':
            return CONFIG.getfloat(section,key)
        case _:
            return CONFIG.get(section,key)


if len(sys.argv) > 1 and "kernel" not in sys.argv[0]:
    config_file =sys.argv[1]
    INTERACTIVE = False
else:
    config_file = os.environ.get('CONFIG_FILE')
    config_file = config_file if config_file is not None else ''
    INTERACTIVE = True

CONFIG.read(config_file)

#----------------------- DATA ------------------------------------
SF = get_and_update("data", "SampleFrequency", fallback='100', type='int')
CLASS = get_and_update("data", "ECGClass", fallback='mi')
DATA = get_and_update(
    "data", "DataFolder", fallback=f"/home/user/data/centered_mb_{CLASS}_{SF}hz/"
)
CMB = get_and_update("data", "TrainSubfolder", fallback=DATA + "training/")
ST = get_and_update("data", "StatementsFile", fallback=DATA + "statements.csv")

#-------------------- PREPROCESSING ---------------------------------
NOISE_VAR = get_and_update("preprocessing", "NoiseVariance", fallback='0.0', type='float')

#----------------------- FLOW ------------------------------------
TRAINABLE_DIST = get_and_update("flow", "TrainableBaseDistribution", fallback='False', type='boolean')
N_MAIN = get_and_update("flow", "NMainBlocks", fallback='5',type='int')
MAIN_TYPE = get_and_update("flow", "MainBlockType", fallback='ConditionalAffineCouplingBlock')
MAIN_PMAP = get_and_update("flow", "MainParamMap", fallback='FCCCond')
FIN_PMAP = get_and_update("flow", "FinalParamMap", fallback='WideConvCond')
FIN_TYPE = get_and_update("flow", "FinalBlockType", fallback='ConditionalAffineCouplingBlock')
PERM_TYPE = get_and_update("flow", "PermutationType", fallback='InvertibleAffine')
N_FIN = get_and_update("flow", "NFinalBlocks", fallback='5', type='int')
FLOW_PRE = get_and_update('flow', 'Pretrained', fallback='False')
SPLIT_MODE = get_and_update('flow', 'SplitMode', fallback='alternating')
SAMP_TEMP = get_and_update('flow', 'SamplingTemperature', fallback='1.0', type='float')

#-------------------- CONDITIONER --------------------------------
COND_TYPE = get_and_update('conditioner', 'Type', fallback='DummyConditioner')
COND_PRE = get_and_update('conditioner', 'Pretrained', fallback='False')
COND_TRAINABLE = get_and_update('conditioner', 'Trainable', fallback='True', type='boolean')

#----------------------- TRAIN -----------------------------------
LR = get_and_update("train", "LearningRate", fallback='1e-4', type='float')
WD = get_and_update("train", "WeightDecay", fallback='1e-5', type='float')
EPOCHS = get_and_update("train", "Epochs", fallback='150', type='int')
DEVICE = torch.device(get_and_update("train", "Device", fallback='cuda'))
BATCH_SIZE = get_and_update("train", "BatchSize", fallback='256', type='int')
SEED = get_and_update("train", "Seed", fallback='42', type='int')
SAVE = get_and_update('train', 'Save', fallback='False',type='boolean' )

#----------------------- FINETUNE -----------------------------------
F_LR = get_and_update("finetune", "LearningRate", fallback='1e-4',type='float')
F_WD = get_and_update("finetune", "WeightDecay", fallback='1e-5', type='float')
F_EPOCHS = get_and_update("finetune", "Epochs", fallback='0', type = 'int')
F_BATCH_SIZE = get_and_update("finetune", "BatchSize", fallback='256', type='int')
F_SAVE = get_and_update('finetune', 'Save', fallback='False', type='boolean')
FT_DS = get_and_update('finetune', 'Dataset', fallback="/home/user/data/centered_mb_staff/")
SAMPLING = get_and_update('finetune', 'SamplingMode', fallback='stochastic')
#------------------------ OUT -------------------------------------
LOG_FILE = get_and_update("out", "LogFile", fallback='log.csv')
OUT_PATH = get_and_update("out", "OutputDirectory", fallback='/home/user/out/test/')
SKIP_DUP = get_and_update("out", "SkipDuplicates", fallback=str(not INTERACTIVE), type='boolean')