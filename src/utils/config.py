import sys
import torch
import configparser

INTERACTIVE = \
    CONFIG = \
    SF = \
    CLASS = \
    DATA = \
	CMB = \
	ST = \
	BATCH_SIZE = \
	NOISE_VAR = \
	TRAINABLE_DIST = \
	N_MAIN = \
	MAIN_TYPE = \
	MAIN_PMAP = \
	FIN_PMAP = \
	FIN_TYPE = \
	PERM_TYPE = \
	N_FIN = \
	LR = \
	WD = \
	EPOCHS = \
	DEVICE = \
	LOG_FILE = \
	OUT_PATH = \
	SEED = \
	SKIP_DUP = \
	0


def config_override(config_file):
    global \
        INTERACTIVE, \
        CONFIG, \
        SF, \
        CLASS, \
        DATA, \
        CMB, \
        ST, \
        BATCH_SIZE, \
        NOISE_VAR, \
        TRAINABLE_DIST, \
        N_MAIN, \
        MAIN_TYPE, \
        MAIN_PMAP, \
        FIN_PMAP, \
        FIN_TYPE, \
        PERM_TYPE, \
        N_FIN, \
        LR, \
        WD, \
        EPOCHS, \
        DEVICE, \
        LOG_FILE, \
        OUT_PATH, \
        SEED, \
        SKIP_DUP
    defaultconfig = "/home/user/config/default.ini"
    CONFIG = configparser.ConfigParser()
    CONFIG.read([defaultconfig, config_file])

    SF = CONFIG.getint("data", "SampleFrequency")
    CLASS = CONFIG.get("data", "ECGClass")
    DATA = CONFIG.get(
        "data", "DataFolder", fallback=f"/home/user/data/centered_mb_{CLASS}_{SF}hz/"
    )
    CMB = CONFIG.get("data", "TrainSubfolder", fallback=DATA + "training/")
    ST = CONFIG.get("data", "StatementsFile", fallback=DATA + "statements.csv")
    BATCH_SIZE = CONFIG.getint("train", "BatchSize")
    NOISE_VAR = CONFIG.getfloat("preprocessing", "NoiseVariance")
    TRAINABLE_DIST = CONFIG.getboolean("flow", "TrainableBaseDistribution")
    N_MAIN = CONFIG.getint("flow", "NMainBlocks")
    MAIN_TYPE = CONFIG.get("flow", "MainBlockType")
    MAIN_PMAP = CONFIG.get("flow", "MainParamMap")
    FIN_PMAP = CONFIG.get("flow", "FinalParamMap")
    FIN_TYPE = CONFIG.get("flow", "FinalBlockType")
    PERM_TYPE = CONFIG.get("flow", "PermutationType")
    N_FIN = CONFIG.getint("flow", "NFinalBlocks")
    LR = CONFIG.getfloat("train", "LearningRate")
    WD = CONFIG.getfloat("train", "WeightDecay")
    EPOCHS = CONFIG.getint("train", "Epochs")
    DEVICE = torch.device(CONFIG.get("train", "Device"))
    # NOTES = config.get("out", "ExperimentNotes")
    LOG_FILE = CONFIG.get("out", "LogFile")
    OUT_PATH = CONFIG.get("out", "OutputDirectory")
    SEED = CONFIG.getint("train", "Seed")
    SKIP_DUP = CONFIG.getboolean("out", "SkipDuplicates")


if len(sys.argv) > 1 and "ipykernel" not in sys.argv[0]:
    config_override(sys.argv[1])
    INTERACTIVE = False
else:
    config_override("")
    CONFIG["out"]["SkipDuplicates"] = "False"
    INTERACTIVE = True
