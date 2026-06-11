# %%
from matplotlib import pyplot as plt
from cycler import cycler
import numpy as np
default_lead_names = ['I','II','III','aVR','aVL','aVF','V1','V2','V3','V4','V5','V6']

def plot_loss(train, val=None, title='', ylim=None, interactive=True, path = None):
    plt.plot(train, label="train loss")
    plt.title= title
    if val is not None:
        plt.plot(val, label="val loss")
    if ylim is not None:
        plt.ylim(*ylim)
    plt.legend()

    if path is not None:
        plt.savefig(path)
    if interactive:
        plt.show()
    plt.clf()


def plot_ecg_12leads(ecgs, colors= None, lead_names=default_lead_names, interactive=True,  path=None):
    ecgs = np.asarray(ecgs)
    print(ecgs.shape)
    if len(ecgs.shape) == 2:
        ecgs = np.expand_dims(ecgs, axis=0)
    elif len(ecgs.shape) != 3:
        raise ValueError(f'input must be either 2d or 3d ({len(ecgs.shape)}d found)')
    if ecgs.shape[1] == 12:
        ecgs = ecgs.transpose(1,2,0)
    elif ecgs.shape[2] == 12:
        ecgs = ecgs.transpose(2,1,0)
    else:
        raise ValueError("each ecg must be shape (12, N) or (N, 12)")

    width = 5
    height = 2
    spacing = 0.1

    _, axes = plt.subplots(12, 1, figsize=(width, 12 * (height+spacing)), sharex=True)
    axes = axes.flatten()


    #print(ecgs.shape)

    for i, ax in enumerate(axes):
        lead = ecgs[i]
        #print(lead.shape)
        if(colors is not None):
            custom_cycle = cycler(color=colors)
            ax.set_prop_cycle(custom_cycle)
        ax.plot( lead, linewidth=0.8)
        ax.set_ylabel(lead_names[i])
    
        if i != 11:
            ax.set_xticks([])
    
        #ymax = np.max(lead)
        #ymin = np.min(lead)
        #ypad = 1.5
        #ax.set_ylim(ymin - ypad, ymax + ypad)
            

    plt.tight_layout()

    if path is not None:
        plt.savefig(path)
    if interactive:
        plt.show()
    plt.clf()



if __name__ == '__main__':
    ecg1 = np.random.randn(12, 500) * 0.5  # simulate 10s at 500 Hz (values in mV)
    ecg2 = np.random.randn(12, 500) * 0.1  # simulate 10s at 500 Hz (values in mV)
    plot_ecg_12leads(ecg1)
    print(np.asarray([ecg1,ecg2]).shape)
    plot_ecg_12leads([ecg1,ecg2],colors=['r','g'])
    plot_ecg_12leads(np.append(np.expand_dims(ecg1.T,axis=0),
                               np.expand_dims(ecg2.T,axis=0), axis=0))
    
# %%

# %%
