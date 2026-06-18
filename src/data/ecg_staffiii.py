# %%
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

def standardize_leads(signal, sig_name):
    out = []
    for lead in DEF_LEAD_NAMES:
        if lead in sig_name:
            idx = sig_name.index(lead)
            out.append(signal[:,idx])
        else:
            out.append(np.zeros(len(signal[:,0])))
    return out

def generate_mb(sig,pre_ms,post_ms,fs):
    mb = []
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
    
    for lead in sig:
        if(len(peaks)>0):
            #print([len(lead[i-pre:i+post]) for i in peaks])
            beats = np.stack([lead[i-pre:i+post] for i in peaks], axis=0)
            median_beat = beats.mean(axis=0)
            mb.append(median_beat)
        else:
            mb.append(np.zeros(pre+post))
    return mb

def process_patient(patient,beat_type,out_dir=None):
    assert(beat_type in ['Baseline', 'Inflation'])
    file_name = f'{patient[beat_type]:0>4}'
    rec = wfdb.rdrecord(DIR+file_name)
    fs = rec.fs

    # Filter signal
    b,a = signal.butter(4, [0.5, 45], btype='band', fs=fs)
    sig = signal.filtfilt(b,a,rec.p_signal,axis=0)
    # Reorder leads and use 0-vectors for the missing ones
    sig = standardize_leads(sig,rec.sig_name)
    if beat_type == 'Inflation':
        start = int(patient['BI1_D'][0]) * fs
        pad = 240*fs
        max_l = start+300*fs
        end = start + int(patient['BI1_D'][1]) *fs 
        sig = [s[start+pad:min(end,max_l)] for s in sig]
        #print(len(sig[0]))
    # Generate median beats
    median_beats = generate_mb(sig,PRE_MS,POST_MS,fs)
    # Resample
    mb = [wfdb.processing.resample_sig(mb,fs,TARGET_FS)[0] for mb in median_beats]
    # Save
    if out_dir is not None:
        np.savetxt(
            out_dir+str(patient.name)+beat_type.lower(),
            mb,
            delimiter=',',
            header=','.join(DEF_LEAD_NAMES)
        )
    return mb


# %% read record locations
annotation_file = '/home/user/data/staff-iii/STAFF-III-Database-Annotations.ods'
p = pd.read_excel(annotation_file,header=9, index_col=0)
p.rename(columns={'Unnamed: 1': 'Age', 'Unnamed: 2': 'Sex', 'Unnamed: 28': 'Prior MI location'}, inplace=True)
#p.head(10)
# ignore patients that are either non existent or with incorrect recordings
patients_to_ignore = [1,4,5,6,89,28,67,78,103,108]
p.drop(index=patients_to_ignore,inplace=True)
print(p.head(10))
# if the baseline cathlab 1 is not present use the baseline room file instead
p['Baseline'] = p['BC1'].fillna(p['BR'])
#split balloon inflation time data
#p[['D0','D1','D2']] = p['BI1:D0;D1;D2'].str.split(';',n=2,expand=True)

p['BI1_D'] = p['BI1:D0;D1;D2'].str.split(';',n=2,expand=False)
p['BI2_D'] = p['BI2:D0;D1;D2'].str.split(';',n=2,expand=False)
p['BI3_D'] = p['BI3:D0;D1;D2'].str.split(';',n=2,expand=False)
p['BI4_D'] = p['BI4:D0;D1;D2'].str.split(';',n=2,expand=False)
min_len = 270

def check_len (y):
    return isinstance(y,list) and int(y[1]) > min_len
p = p[p['BI1_D'].map(check_len)]# |
      #p['BI2_D'].map(check_len ) |
      #p['BI3_D'].map(check_len ) |
      #p['BI4_D'].map(check_len ) 
      #]
#p = p[['Baseline','BI1','D0','D1','D2']]
p.rename(columns={'BI1':'Inflation'}, inplace=True)

# %% 
# for x in p: if x in training process_ecg(x,baseline,'DIR/train') else process_ecg(x,baseline,'DIR/test)
OUT_DIR = '/home/user/data/centered_mb_staff/'
np.random.seed(42)
p['subdir'] = np.random.random_sample(len(p))
for idx,x in p.iterrows():
    print(f'{idx}-> len {x["BI1_D"][1]}')
    subdir = 'train/' if x['subdir']<0.8 else 'test/'
    base = process_patient(x,'Baseline',out_dir=OUT_DIR+subdir) 
    inflation = process_patient(x,'Inflation')
    plot_ecg_12leads([base,inflation])
# %%
