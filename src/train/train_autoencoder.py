import time
import torch
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as plt
from src.utils.plot import plot_ecg_12leads

def autoenc_train_loop(model,lr,weight_decay, device, epochs, train_dl, val_dl, n_show, INTERACTIVE):
    model = model.to(device)
    show_epoch = epochs//n_show
    print(torch.cuda.memory_summary(device=0, abbreviated = True))
    loss_hist = np.array([])
    val_loss_hist = np.array([])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_f = torch.nn.MSELoss()
    #loss_f = torch.nn.L1Loss()
    for epoch in (pbar := tqdm(range(epochs))):
        optimizer.zero_grad()
        acc_loss = 0
        samples = 0
        
        for x,_ in train_dl:
            samples += x.shape[0]
            x = x.to(device)

            x_hat = model(x)
            loss = loss_f(x, x_hat)

            loss.backward()
            optimizer.step()
            acc_loss += loss.detach().to('cpu').data.numpy()
        loss_hist = np.append(loss_hist, acc_loss/samples)

        model.eval()
        acc_val_loss = 0
        samples = 0
        for bnum, (batch,_) in enumerate(val_dl):
            samples += batch.shape[0]
            batch = batch.to(device)
            x_hat = model(x)
            acc_val_loss += loss_f(x, x_hat).detach().cpu().data.numpy()

        val_loss_hist = np.append(val_loss_hist, acc_val_loss/samples)

        if show_epoch > 0 and (epoch + 1)%show_epoch==0 and INTERACTIVE:
            with torch.no_grad(): # is it necessary?
                plot_ecg_12leads(x_hat[:5].cpu())
                #plt.plot(x_hat[:5,0,:].cpu().numpy().T)
                #plt.show()
        model.train()
    return loss_hist, val_loss_hist
            