import matplotlib.pyplot as plt
import numpy as np
import torch
import trackio
from torch import optim
from torch.nn import functional as F
from tqdm import tqdm

from dataset import build_sae_dataloader
from model import SAE, ToyModel

plt.rcParams.update(
    {
        "figure.figsize": (3.0, 2.5),
        "figure.dpi": 150,
        "font.size": 14,
        "axes.titlesize": 16,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "lines.linewidth": 1.0,
        "lines.markersize": 3,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "figure.constrained_layout.use": True,
        # "text.usetex": True,
        "font.family": "serif",
    }
)


def explained_variance(h: torch.Tensor, h_hat: torch.Tensor):
    return 1 - torch.sqrt(torch.var(h - h_hat, dim=0).sum() / torch.var(h, dim=0).sum())


EPOCHS = 20
N_FEATS = 100
HIDDEN_DIM = 10
C = 1.0
ALPHA = 1.0
BATCH_SIZE = 256
SAE_FEATS = N_FEATS
L_0 = 1e-4

toy_model = ToyModel(n_feats=N_FEATS, hidden_dim=HIDDEN_DIM)
toy_model.load_state_dict(torch.load("toy-model.pth"))


device = (
    torch.accelerator.current_accelerator()
    if torch.accelerator.is_available()
    else "cpu"
)
print(f"Using {device}")

hidden_dim_range = [1, 2, 5, 10, 20, 50, 100, 200]
evs = []
for hidden_dim in hidden_dim_range:
    local_evs = []
    for _ in range(5):
        train_loader = build_sae_dataloader(
            feats=N_FEATS,
            c=C,
            alpha=ALPHA,
            W=toy_model.W,
            size=10000,
            batch_size=BATCH_SIZE,
            shuffle=True,
        )
        val_loader = build_sae_dataloader(
            feats=N_FEATS,
            c=C,
            alpha=ALPHA,
            W=toy_model.W,
            size=1000,
            batch_size=BATCH_SIZE,
            shuffle=False,
        )
        sae = SAE(SAE_FEATS, HIDDEN_DIM)
        sae.to(device)

        optimizer = optim.AdamW(sae.parameters(), lr=1e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        # trackio.init(
        #     project="llm-hw6-sae",
        # )

        for epoch in tqdm(range(EPOCHS), desc="Training SAE"):
            epoch_train_loss = 0
            for batch in train_loader:
                optimizer.zero_grad()

                x = batch.to(device)
                z, h_hat = sae(x)

                loss = F.mse_loss(x, h_hat) + L_0 * torch.norm(z, p=1)
                epoch_train_loss += loss.item()
                loss.backward()
                optimizer.step()

                with torch.no_grad():
                    sae.W_dec.data = F.normalize(sae.W_dec.data, dim=1)

            # trackio.log({"train_loss": epoch_train_loss / len(train_loader)}, step=epoch + 1)

            epoch_val_loss = 0
            for batch in val_loader:
                x = batch.to(device)
                z, h_hat = sae(x)
                loss = F.mse_loss(x, h_hat) + L_0 * torch.norm(z)
                epoch_val_loss += loss.item()

            # trackio.log({"val_loss": epoch_val_loss / len(val_loader)}, step=epoch + 1)

            scheduler.step()

        # trackio.finish()

        torch.save(sae.state_dict(), "sae.pth")

        hs, h_hats = [], []
        for batch in val_loader:
            x = batch.to(device)
            z, h_hat = sae(x)
            hs.append(x)
            h_hats.append(h_hat)
        hs = torch.cat(hs, dim=0)
        h_hats = torch.cat(h_hats, dim=0)

        ev = explained_variance(hs, h_hats).detach().cpu().numpy()
        local_evs.append(ev)
    evs.append(np.mean(local_evs))

plt.plot(hidden_dim_range, evs, marker="o")
plt.xscale("log")
plt.xlabel("hidden_dim")
plt.ylabel("Explained Variance")
plt.savefig("report/imgs/ev_hidden_dim_log.pdf")

plt.clf()
plt.plot(hidden_dim_range, evs, marker="o")
plt.xlabel("hidden_dim")
plt.ylabel("Explained Variance")
plt.savefig("report/imgs/ev_hidden_dim.pdf")
