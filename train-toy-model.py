import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
import trackio
from sklearn.decomposition import PCA
from torch import optim
from tqdm import tqdm

from dataset import build_ae_dataloader
from model import ToyModel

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


def effective_rank(cos_sim_mat):
    eigvals = torch.linalg.eigvalsh(cos_sim_mat)
    eigvals = eigvals / torch.sum(eigvals)
    return torch.exp(-torch.sum(eigvals * torch.log(eigvals + 1e-6)))


EPOCHS = 20
N_FEATS = 100
HIDDEN_DIM = 10
C = 1.0
ALPHA = 1.0
BATCH_SIZE = 256
SAE_FEATS = N_FEATS

pca = PCA()

device = (
    torch.accelerator.current_accelerator()
    if torch.accelerator.is_available()
    else "cpu"
)

print(f"Using {device}")

train_loader = build_ae_dataloader(
    feats=N_FEATS,
    c=C,
    alpha=ALPHA,
    size=10000,
    batch_size=BATCH_SIZE,
    shuffle=True,
)
val_loader = build_ae_dataloader(
    feats=N_FEATS,
    c=C,
    alpha=ALPHA,
    size=1000,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

model = ToyModel(n_feats=N_FEATS, hidden_dim=HIDDEN_DIM)
model.to(device)
model.train()

optimizer = optim.AdamW(model.parameters(), lr=3e-3)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

feat_importances = torch.ones(N_FEATS, device=device)
# feat_idx = torch.arange(1, N_FEATS + 1, dtype=torch.float32, device=device)
# feat_importances = C * (feat_idx**-alpha)

for epoch in tqdm(range(EPOCHS), desc="Training"):
    epoch_train_loss = 0
    for batch in train_loader:
        optimizer.zero_grad()

        x = batch.to(device)
        out = model(x)

        loss = torch.nn.functional.mse_loss(
            feat_importances * out,
            feat_importances * x,
        )
        epoch_train_loss += loss.item()
        loss.backward()

        optimizer.step()

    # trackio.log(
    #     {"train_loss": epoch_train_loss / len(train_loader)},
    #     step=epoch + 1,
    # )

    epoch_val_loss = 0
    with torch.no_grad():
        for batch in val_loader:
            x = batch.to(device)
            out = model(x)
            val_loss = torch.nn.functional.mse_loss(
                feat_importances * out,
                feat_importances * x,
            )
            epoch_val_loss += val_loss.item()

    # trackio.log(
    #     {"val_loss": epoch_val_loss / len(val_loader)},
    #     step=epoch + 1,
    # )

    scheduler.step()

# trackio.finish()

torch.save(model.state_dict(), "toy-model.pth")
