# %%
import os
import wfdb
from wfdb import processing
import math
from scipy import signal
import numpy as np
from tqdm import tqdm
import pandas as pd
import ast
import ecg_plot


# CONST
TYPE = 'all' #'mi', 'all'
SPLIT = 0.8  # 80% train 20% test
PRE_MS = 50 # milliseconds before peak
POST_MS = 350 # milliseconds after
SF = 500
SF_OUT = 100# output sample frequency
PRE_P = (PRE_MS*SF)//1000  # num samples before peak
POST_P = (POST_MS*SF)//1000  # num samples after peak
DIM = PRE_P + POST_P
MI_CODE = 4329847
NORM_CODE = 4065279
ROOT = "/home/user/data/"
DATA = f"{ROOT}ptbxlplus/"
OUT = f"{ROOT}centered_mb_{TYPE}_{SF_OUT}hz/"

# %%
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT+'test', exist_ok=True)
os.makedirs(OUT+'training', exist_ok=True)


# %%
statements = pd.read_csv(DATA + "labels/ptbxl_statements.csv", sep=",")

#%%
st_mi = statements[
    [
        sum([code == MI_CODE for (code, _) in s]) > 0
        for s in statements["scp_codes_ext_snomed"].map(ast.literal_eval)
    ]
]
st_norm = statements[
    [
        sum([code == NORM_CODE for (code, _) in s]) > 0
        for s in statements["scp_codes_ext_snomed"].map(ast.literal_eval)
    ]
]
st_mi = st_mi[['ecg_id']]
st_mi['statement'] = ["MI"]*len(st_mi)
st_norm = st_norm[['ecg_id']]
st_norm['statement'] = ["NORM"]*len(st_norm)
if(TYPE=='normal'):
    st_final = st_norm
if(TYPE=='all'):
    st_final = pd.concat([st_mi,st_norm],ignore_index=True)
if(TYPE=='mi'):
    st_final = st_mi

st_final.sample(frac=1, random_state=42).head()
"""
mi_or_norm = statements[
    [
        sum([code == NORM_CODE or code == MI_CODE for (code, _) in s]) > 0
        for s in statements["scp_codes_ext_snomed"].map(ast.literal_eval)
    ]
]
"""

# %%
st_final = st_final.sample(frac=1, random_state=42)
st_final = st_final.reset_index()[['ecg_id', 'statement']]
ids= st_final['ecg_id']
st_final['subfolder'] = np.where(st_final.index < len(ids)*SPLIT, 'training','test')
print(st_final)
skipped = 0
for n, ecg_id in tqdm(enumerate(ids)):
    #subfolder = "training/" if n < len(ids) * SPLIT else "test/"
    subfolder = st_final[st_final['ecg_id']==ecg_id]['subfolder'].values[0]

    rec = wfdb.io.rdrecord(
        f"{DATA}median_beats/unig/{(ecg_id // 1000) * 1000:05d}/{ecg_id:06d}_medians"
    )
    # filter signal
    b, a = signal.butter(4, [0.5, 40], btype='band', fs=SF)
    filtered = signal.filtfilt(b, a, rec.p_signal, axis=0)
    # find peaks
    distance = [
        math.sqrt(sum([filtered[i, l] ** 2 for l in range(rec.n_sig)]))
        for i in range(rec.sig_len)
    ]
    peak = np.argmax(distance)
    # check and cut signal
    if(rec.n_sig != 12 or peak-PRE_P<0 or peak+POST_P>len(rec.p_signal[:,0])):
        skipped += 1
        st_final = st_final[st_final['ecg_id']!=ecg_id]
        continue
    sig = filtered[peak - PRE_P : peak + POST_P, :] / 1000
    # resample to SF_OUT and save
    sig = np.array([wfdb.processing.resample_sig(s,SF,SF_OUT)[0] for s in sig.T]).T
    #assert(sig.shape == (40,12))
    np.savetxt(
        OUT + subfolder +'/'+ rec.record_name,
        sig,
        delimiter=",",
        header=",".join(rec.sig_name),
    )

st_final.to_csv(OUT + "statements.csv", index=False)
print(f'skipped {skipped} ecgs')
# %%
