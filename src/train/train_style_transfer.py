import torch
import numpy as np
from tqdm import tqdm
from src.utils.plot import plot_ecg_12leads

def st_train_loop(model, conditioner, lr, weight_decay, device, epochs, train_dl, val_dl, n_show, INTERACTIVE,sampling_mode='zero'):
    show_epoch = epochs//n_show
    model = model.to(device)
    conditioner = conditioner.to(device)
    print(torch.cuda.memory_summary(device=0, abbreviated=True))
    loss_hist = np.array([])
    val_loss_hist = np.array([])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = torch.nn.MSELoss()
    #optimizer = torch.optim.SGD(model.parameters(), lr=6e-4, weight_decay=1e-6)
    for epoch in (pbar := tqdm(range(epochs))):
        acc_loss = 0
        samples = 0

        for b_num, (y,c) in enumerate(train_dl):
            optimizer.zero_grad()
            samples += y.shape[0]
            c = c.to(device)
            c = conditioner.forward(c)
            y = y.to(device)
            # Generate samples

            if sampling_mode == 'zero':
                z = torch.zeros_like(y)
                y_hat = model.forward(z, context=c)
            elif sampling_mode == 'stochastic':
                #model.q0.temperature= 0.5
                y_hat, _ = model.sample(y.shape[0], context = c)
                #model.q0.temperature=1.
            elif sampling_mode == 'reduced stochastic':
                model.q0.temperature =0.5
                y_hat, _= model.sample(y.shape[0], context = c)
                model.q0.temperature = 1.
            else:
                raise NotImplementedError

            # Compute loss
            loss = criterion(y,y_hat)
            pbar.set_description(f"loss at {b_num}:{loss.detach().to('cpu').data.numpy()}")

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"Warning: Invalid loss value at epoch {epoch + 1} batch {b_num}")
                continue

            loss.backward()
            optimizer.step()
            acc_loss += loss.detach().to("cpu").data * y.shape[0]
            
        # Append loss
        loss_hist = np.append(loss_hist, acc_loss/samples)

        # evaluation and plot
        model.eval()
        conditioner.eval()
        with torch.no_grad():
            acc_val_loss = 0
            samples = 0
            for bnum,(y,cond) in enumerate(val_dl):
                c = cond.to(device)
                c = conditioner.forward(c)
                y = y.to(device)
                y_hat,_ = model.sample(y.shape[0], context=c)
                loss = criterion(y,y_hat)
                if not loss.isnan():
                    samples += y.shape[0]
                    acc_val_loss += loss.detach().to('cpu').data.numpy() * y.shape[0]

            val_loss_hist = np.append(val_loss_hist, acc_val_loss/samples)
            # Plot samples from learned distribution
            if show_epoch > 0 and (epoch + 1) % show_epoch == 0 and INTERACTIVE:
                n_samp = 3
                sampled, _ = model.sample(n_samp, context=c[:3])
                if(c.var() != 0):
                    plot_ecg_12leads(y[:3].detach().to('cpu'), row2=sampled.detach().cpu(), title=('condition', 'sampled'))
                else:
                    plot_ecg_12leads(sampled.detach().to('cpu'))
                        
        
        model.train()
        conditioner.train()
    return loss_hist, val_loss_hist 