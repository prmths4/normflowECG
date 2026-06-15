import time
import torch
import numpy as np
from tqdm import tqdm
from matplotlib import pyplot as plt
from src.utils.plot import plot_ecg_12leads

def train_loop(model, lr, weight_decay, device, epochs, train_dl, val_dl, n_show, INTERACTIVE):
    start_time = time.time()
    show_epoch = epochs//n_show
    model = model.to(device)
    print(torch.cuda.memory_summary(device=0, abbreviated=True))
    loss_hist = np.array([])
    val_loss_hist = np.array([])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    #optimizer = torch.optim.SGD(model.parameters(), lr=6e-4, weight_decay=1e-6)
    for epoch in (pbar := tqdm(range(epochs))):
        optimizer.zero_grad()
        acc_loss = 0
        samples = 0

        for b_num, (batch,_) in enumerate(train_dl):
            samples += batch.shape[0]
            batch = batch.to(device)
            # Compute loss
            loss = model.forward_kld(batch)
            pbar.set_description(f"loss at {b_num}:{loss.detach().to('cpu').data.numpy()}")

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Invalid loss value at epoch {epoch + 1} batch {b_num}")
                continue

            loss.backward()
            optimizer.step()
            acc_loss += loss.detach().to("cpu").data.numpy()
            
        # Append loss
        loss_hist = np.append(loss_hist, acc_loss/samples)

        # evaluation and plot
        model.eval()
        acc_val_loss = 0
        samples = 0
        for bnum,(batch,_) in enumerate(val_dl):
            samples += batch.shape[0]
            batch = batch.to(device)
            acc_val_loss += model.forward_kld(batch).detach().to("cpu").data.numpy()

        val_loss_hist = np.append(val_loss_hist, acc_val_loss/samples)
        # Plot samples from learned distribution
        if show_epoch > 0 and (epoch + 1) % show_epoch == 0 and INTERACTIVE:
            with torch.no_grad():
                n_samp = 3
                sampled, _ = model.sample(n_samp)
                plot_ecg_12leads(sampled)
        
        model.train()
    return loss_hist, val_loss_hist, time.time()-start_time

def conditioned_train_loop(model, conditioner, lr, weight_decay, device, epochs, train_dl, val_dl, n_show, INTERACTIVE):
    start_time = time.time()
    show_epoch = epochs//n_show
    model = model.to(device)
    conditioner = conditioner.to(device)
    print(torch.cuda.memory_summary(device=0, abbreviated=True))
    loss_hist = np.array([])
    val_loss_hist = np.array([])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    #optimizer = torch.optim.SGD(model.parameters(), lr=6e-4, weight_decay=1e-6)
    for epoch in (pbar := tqdm(range(epochs))):
        optimizer.zero_grad()
        acc_loss = 0
        samples = 0

        for b_num, (x,c) in enumerate(train_dl):
            samples += x.shape[0]
            c = c.to(device)
            c = conditioner.forward(c)
            x = x.to(device)
            # Compute loss
            loss = model.forward_kld(x, context = c)
            pbar.set_description(f"loss at {b_num}:{loss.detach().to('cpu').data.numpy()}")

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Invalid loss value at epoch {epoch + 1} batch {b_num}")
                continue

            loss.backward()
            optimizer.step()
            acc_loss += loss.detach().to("cpu").data.numpy()
            
        # Append loss
        loss_hist = np.append(loss_hist, acc_loss/samples)

        # evaluation and plot
        model.eval()
        acc_val_loss = 0
        samples = 0
        for bnum,(x,cond) in enumerate(val_dl):
            samples += x.shape[0]
            c = cond.to(device)
            c = conditioner.forward(c)
            x = x.to(device)
            acc_val_loss += model.forward_kld(x,context=c).detach().to("cpu").data.numpy()

        val_loss_hist = np.append(val_loss_hist, acc_val_loss/samples)
        # Plot samples from learned distribution
        if show_epoch > 0 and (epoch + 1) % show_epoch == 0 and INTERACTIVE:
            with torch.no_grad():
                n_samp = 3
                sampled, _ = model.sample(n_samp, context=c[:3])
                plot_ecg_12leads(x[:3].detach().to('cpu'), row2=sampled.detach().cpu(), title=('condition', 'sampled'))
        
        model.train()
    return loss_hist, val_loss_hist 