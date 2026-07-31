# %%
import os
import wfdb 
import wfdb.processing
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal
from  src.utils.plot import plot_ecg_12leads
import neurokit2

DIR = '/home/user/data/staff-iii/data/'
DEF_LEAD_NAMES = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']
TARGET_FS = 100
PRE_MS = 50
POST_MS = 350
NO_PREV_MI = False #True
ONLY_LAD = False #True
OUT_DIR = '/home/user/data/centered_mb_staff/'

def compute_augmented(signal, sig_name):
    I = signal[:,0]
    II = signal[:,1]
    out = []
    for lead in DEF_LEAD_NAMES:
        match(lead):
            case 'aVR':
                out.append( -(I + II) / 2)
            case 'aVL':
                out.append(I - II / 2)
            case 'aVF':
                out.append(II - I / 2)
            case 'III':
                idx = sig_name.index(lead)
                s = signal[:,idx]
                if np.isnan(s).any():
                    out.append(II-I)
                else:
                    out.append(s)
            case _:
                idx = sig_name.index(lead)
                out.append(signal[:,idx])
    return np.array(out)

def generate_mb(sig,pre_ms,post_ms,fs,window_size=None):
    lead = sig[0]
    pre = (pre_ms*fs)//1000
    post = (post_ms*fs)//1000
    #peaks = wfdb.processing.xqrs_detect(l,fs=rec.fs)
    _,res = neurokit2.ecg_peaks(lead,sampling_rate=fs)
    peaks = res['ECG_R_Peaks']
    #print(peaks)
    assert(len(peaks)>0)
    while(peaks[0]<pre):
        peaks = peaks[1:]
        #print('skip first')
    while(len(lead)-peaks[-1]<post):
        peaks = peaks[:-1]
        #print('skip last')
    beats = np.stack([sig[:,i-pre:i+post] for i in peaks],axis = 0)
    
    ws = beats.shape[0] if window_size is None else window_size
    mb = np.lib.stride_tricks.sliding_window_view(beats, window_shape=ws, axis=0)
    mb = mb.mean(axis=3)
    
    return mb

def process_patient(patient,beat_type,out_dir=None):
    assert(beat_type in ['Baseline', 'Inflation'])
    file_name = f'{patient[beat_type]:0>4}'
    rec = wfdb.rdrecord(DIR+file_name)
    fs = rec.fs

    # Filter signal
    b,a = signal.butter(4, [0.5, 40], btype='band', fs=fs)
    sig = signal.filtfilt(b,a,rec.p_signal,axis=0)
    # Reorder leads and use 0-vectors for the missing ones
    sig = compute_augmented(sig,rec.sig_name)
    if beat_type == 'Inflation':
        start = int(patient['BI1_D'][0]) * fs
        pad = 240*fs
        max_l = start+300*fs
        end = start + int(patient['BI1_D'][1]) *fs 
        sig = sig[:,start+pad:min(end,max_l)] #[s[start+pad:min(end,max_l)] for s in sig]
        #print(len(sig[0]))
    # Generate median beats
    median_beats = generate_mb(sig,PRE_MS,POST_MS,fs, window_size=None if beat_type == "Baseline" else 5)
    # Resample
    median_beats = [[wfdb.processing.resample_sig(lead,fs,TARGET_FS)[0] 
                    for lead in mb]for mb in median_beats]
    # Save
    if out_dir is not None:
        for n,mb in enumerate(median_beats):
            np.savetxt(
                f'{out_dir}{beat_type.lower()}/{patient.name:0>4}_{n:0>4}',
                np.array(mb).T,
                delimiter=',',
                header=','.join(DEF_LEAD_NAMES)
            )
    return median_beats


# %% read record locations
annotation_file = '/home/user/data/staff-iii/STAFF-III-Database-Annotations.ods'
p = pd.read_excel(annotation_file,header=9, index_col=0)
p.rename(columns={'Unnamed: 1': 'Age', 'Unnamed: 2': 'Sex', 'Unnamed: 28': 'Prior MI location'}, inplace=True)
#p.head(10)
# ignore patients that are either non existent or with incorrect recordings
patients_to_ignore = [1,4,5,6,89,28,67,78,103,108] + [96,81,48]

p.drop(index=patients_to_ignore,inplace=True)
print(p.head(10))
# if the baseline room is not present use the baseline from cathlab file instead
p['Baseline'] = p['BR'].fillna(p['BC1'])
#split balloon inflation time data
#p[['D0','D1','D2']] = p['BI1:D0;D1;D2'].str.split(';',n=2,expand=True)

p['BI1_D'] = p['BI1:D0;D1;D2'].str.split(';',n=2,expand=False)
p['BI2_D'] = p['BI2:D0;D1;D2'].str.split(';',n=2,expand=False)
p['BI3_D'] = p['BI3:D0;D1;D2'].str.split(';',n=2,expand=False)
p['BI4_D'] = p['BI4:D0;D1;D2'].str.split(';',n=2,expand=False)
min_len = 270

def check_len (y):
    return isinstance(y,list) and int(y[1]) > min_len
p = p[p['BI1_D'].map(check_len) #|
      #p['BI2_D'].map(check_len )|
      #p['BI3_D'].map(check_len ) |
      #p['BI4_D'].map(check_len ) 
      ]
#p = p[['Baseline','BI1','D0','D1','D2']]
p.rename(columns={'BI1':'Inflation'}, inplace=True)
print(len(p))
if(NO_PREV_MI):
    p = p[(p['Prior MI location']=='no')] # & (p['BI1:Occluded artery'].str.contains('LAD'))]
    print(len(p))
if(ONLY_LAD):
    p = p[p['BI1:Occluded artery'].str.contains('LAD')]
    print(len(p))
# %% 
# for x in p: if x in training process_ecg(x,baseline,'DIR/train') else process_ecg(x,baseline,'DIR/test)
os.makedirs(OUT_DIR+'train/'+'baseline/',exist_ok=True)
os.makedirs(OUT_DIR+'train/'+'inflation/', exist_ok=True)
os.makedirs(OUT_DIR+'test/'+'baseline/', exist_ok=True)
os.makedirs(OUT_DIR+'test/'+'inflation/', exist_ok=True)
np.random.seed(42)
p['subdir'] = np.random.random_sample(len(p))
tot = 0
for idx,x in p.iterrows():
    print(f'{idx}-> len {x["BI1_D"][1]}')
    subdir = 'train/' if x['subdir']<0.8 else 'test/'
    base = process_patient(x,'Baseline',out_dir=OUT_DIR+subdir) 
    inflation = process_patient(x,'Inflation',out_dir=OUT_DIR+subdir)
    print(np.array(base).shape,np.array(inflation).shape)
    tot+=len(inflation)
    #plot_ecg_12leads(base,row2=inflation, title=['base','inflation'])
print(tot)
# %%
