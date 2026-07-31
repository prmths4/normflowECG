# %%
from matplotlib import pyplot as plt
from matplotlib import patches as mpatches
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

def check_and_reshape_ecgs(ecgs):
    ecgs = np.asarray(ecgs)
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
    
    return ecgs

def plot_ecg_12leads(ecgs, row2=None, title=None, colors= None, lead_names=default_lead_names, interactive=True,  path=None):
    ecgs = check_and_reshape_ecgs(ecgs)
    width = 5
    height = 2
    spacing = 0.1
    title1, title2 = (title,'') if row2 is None else (title[0],title[1])
    columns = 1 if row2 is None else 2
    _, axes = plt.subplots(12,columns , figsize=(width*columns, 12 * (height+spacing)), sharex=True)
    axes = axes.flatten()

    axes[0].set_title(title1)
    for i in range(12):
        ax = axes[i*columns]
        lead = ecgs[i]
        #print(lead.shape)
        if(colors is not None):
            custom_cycle = cycler(color=colors)
            ax.set_prop_cycle(custom_cycle)
        ax.plot( lead, linewidth=0.8)
        ax.set_ylabel(lead_names[i])
    
        if i != 11:
            ax.set_xticks([])
    
    if row2 is not None:
        axes[1].set_title(title2)
        row2 = check_and_reshape_ecgs(row2)
        for i in range(12):
            ax = axes[i*columns+1]
            lead = row2[i]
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

def plot_st_elevation(data, figsize=(12, 6), interactive=True, path=None):
    COLORS = ['green','red','purple']
    LABELS = ['normal','mi','generated']
    BOX_W = 0.11
    STEP = 0.7
    n_classes= len(data)
    centres = np.arange(12) * STEP
 
    # x-position of each box: 3 per lead, centred on each lead's centre
    offsets   = (np.arange(n_classes) - 1) * (BOX_W + 0.04)
    positions = (centres[:, None] + offsets).ravel()   # shape (36,)
 
    fig, ax = plt.subplots(figsize=figsize)
 
    for c, (color, label) in enumerate(zip(COLORS, LABELS)):
        print(data[c].shape)
        ax.boxplot(
            [data[c][l] for l in range(12)],
            positions    = positions[c::n_classes],
            widths       = BOX_W,
            patch_artist = True,
            boxprops     = dict(facecolor=color, alpha=0.85, linewidth=0.8, edgecolor=color),
            medianprops  = dict(color='white', linewidth=1.8),
            whiskerprops = dict(color=color, linewidth=1.0),
            capprops     = dict(color=color, linewidth=1.4),
            flierprops   = dict(marker='o', markerfacecolor=color, markersize=2.5,
                                alpha=0.4, markeredgewidth=0, linestyle='none'),
        )
 
    ax.set_xticks(centres)
    ax.set_xticklabels(default_lead_names, fontsize=10, fontweight='bold')
    ax.set_xlim(centres[0] - STEP * 0.5, centres[-1] + STEP * 0.5)
    ax.axhline(0, color='black', linewidth=0.8, alpha=0.4)
    ax.set_ylabel('ST elevation (mV)')
    ax.set_ylim(-0.5,0.5)
    ax.set_title('ST elevation distribution per ECG lead', fontweight='bold')
    ax.legend(handles=[mpatches.Patch(facecolor=c, label=l) for c, l in zip(COLORS, LABELS)],
              loc='upper right', fontsize=10, framealpha=0.9, edgecolor='none')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', alpha=0.25, linewidth=0.5)
    plt.tight_layout()
    
    if path is not None:
        plt.savefig(path)
    if interactive:
        plt.show()
    plt.clf()

def ecg_confidence_band(real, generated, figsize = (12,5.5),bars=(10,30) ,color1='red', color2='blue', interactive=True,path=None):
    ALPHA = 0.4
    fig , axes = plt.subplots(2, 6, figsize=figsize)
    axes = axes.flatten()
    t = range(40)
    for lead,name in enumerate(default_lead_names):
        ax = axes[lead]
        ax.set_title(name)
        ax.axvline(bars[0], color='green', linestyle='--')
        ax.axvline(bars[1], color='green', linestyle='--')
        g1_low, g1_high = np.percentile(real[:,lead,:], [2.5, 97.5], axis=0)
        ax.fill_between(t,g1_low, g1_high, color=color1, alpha=ALPHA)
        g2_low, g2_high = np.percentile(generated[:,lead,:], [2.5, 97.5], axis=0)
        ax.fill_between(t,g2_low, g2_high, color=color2, alpha=ALPHA)
    legend_handles = [
    mpatches.Patch(color=color1, alpha=ALPHA, label='real'),
    mpatches.Patch(color=color2, alpha=ALPHA, label='generated'),
    plt.Line2D([0], [0], color='green', linestyle='--', linewidth=1.6,
               dashes=(5, 3), label='st segment'),]
    fig.legend(
        handles=legend_handles,
        loc='upper center',
        ncol=3,
        fontsize=13,
    )

    if path is not None:
        plt.savefig(path)
    if interactive:
        plt.show()
    plt.clf()


if __name__ == '__main__':
    """
    ecg1 = np.random.randn(12, 500) * 0.5  # simulate 10s at 500 Hz (values in mV)
    ecg2 = np.random.randn(12, 500) * 0.1  # simulate 10s at 500 Hz (values in mV)
    plot_ecg_12leads(ecg1)
    print(np.asarray([ecg1,ecg2]).shape)
    plot_ecg_12leads([ecg1,ecg2],colors=['r','g'])
    plot_ecg_12leads(np.append(np.expand_dims(ecg1.T,axis=0),
                               np.expand_dims(ecg2.T,axis=0), axis=0))
    plot_ecg_12leads(ecg1,row2=ecg2)

    st_e = np.random.randn(3,12,10000)
    
    st_e[0,:,:] += 1
    st_e[1,:,:] -= 2
    st_e[2,:,:] *= 0.2

    plot_st_elevation(st_e)
    
    """
    g1 = np.random.randn(1000,12,40)
    g1[:,:,20:30] *= 2
    g1[:,:,0:10] *=0.5
    g1[:,3,:] 
    g2 = np.random.randn(1000,12,40)
    g2[:,:,10:35] *= 1.7
    g2[:,:,10:35] -= 0.5
    g2[:,:,0:10]*=0.28
    ecg_confidence_band(g1,g2)
    

# %%
