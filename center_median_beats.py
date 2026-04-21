# %%
import wfdb
import math
import numpy as np
from tqdm import tqdm
import pandas as pd
import ast
import ecg_plot


# CONST
ROOT = "ptbxlplus/"
OUT = "centered_mb/"
SPLIT = 0.8  # 80% train 20% test
PRE_P = 70  # num samples before peak
POST_P = 200  # num samples after peak
DIM = PRE_P + POST_P
MI_CODE = 4329847
NORM_CODE = 4065279


# %%
statements = pd.read_csv(ROOT + "labels/ptbxl_statements.csv", sep=",")
#print(statements.head())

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
mi_or_norm = pd.concat([st_mi,st_norm],ignore_index=True)
mi_or_norm.to_csv(OUT + "statements.csv", index=False)
mi_or_norm.sample(frac=1, random_state=42).head()
"""
mi_or_norm = statements[
    [
        sum([code == NORM_CODE or code == MI_CODE for (code, _) in s]) > 0
        for s in statements["scp_codes_ext_snomed"].map(ast.literal_eval)
    ]
]
"""

# %%
ids = mi_or_norm["ecg_id"].sample(frac=1, random_state=42)
skipped = 0
for n, ecg_id in tqdm(enumerate(ids)):
    subfolder = "training/" if n < len(ids) * SPLIT else "test/"
    rec = wfdb.io.rdrecord(
        f"{ROOT}median_beats/unig/{(ecg_id // 1000) * 1000:05d}/{ecg_id:06d}_medians"
    )
    distance = [
        math.sqrt(sum([rec.p_signal[i, l] ** 2 for l in range(rec.n_sig)]))
        for i in range(rec.sig_len)
    ]
    peak = np.argmax(distance)
    signal = rec.p_signal[peak - PRE_P : peak + POST_P, :] / 1000
    if signal.shape != (270,12):
        skipped+=1
        continue
    np.savetxt(
        OUT + subfolder + rec.record_name,
        signal,
        delimiter=",",
        header=",".join(rec.sig_name),
    )
print(f'skipped {skipped} ecgs')
# %%
