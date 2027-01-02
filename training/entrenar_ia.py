# Google Colab: primera U-Net experimental para predicción de topes fríos GOES-19 C13
# Ejecutar en Colab con GPU. No es un pronóstico de tormentas severas.
# !pip install -q s3fs h5netcdf xarray scipy

import os, re, datetime as dt
import numpy as np
import s3fs, xarray as xr
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# Separación cronológica: los días de validación y prueba son posteriores
# y no participan en el ajuste de pesos.
DIAS_TRAIN = ["2025-10-20", "2025-11-08", "2025-12-05"]
DIAS_VAL   = ["2025-12-20"]
DIAS_TEST  = ["2026-01-15"]

# GOES ABI fixed-grid coordinates aproximadas para Paraguay.
# Se seleccionan por coordenada, no se asume el orden de los ejes.
X_MIN, X_MAX = 0.0319, 0.0590
Y_MIN, Y_MAX = -0.0810, -0.0564
TARGET_K = 221.0       # <= -52 °C
HORIZON_MIN = 30
SCAN_TOLERANCE_MIN = 8
BATCH = 8
EPOCHS = 20
OUT = "pswc_unet.pt"

fs = s3fs.S3FileSystem(anon=True)
device = "cuda" if torch.cuda.is_available() else "cpu"


def scan_time(path):
    match = re.search(r"_s(\d{13})", path)
    if not match:
        return None
    value = match.group(1)
    year, doy = int(value[:4]), int(value[4:7])
    hour, minute, second = int(value[7:9]), int(value[9:11]), int(value[11:13])
    return dt.datetime(year, 1, 1) + dt.timedelta(days=doy - 1, hours=hour, minutes=minute, seconds=second)


def files_near(t):
    paths = []
    for delta in (-1, 0, 1):
        h = t + dt.timedelta(hours=delta)
        pattern = f"noaa-goes19/ABI-L2-CMIPF/{h:%Y/%j/%H}/*.nc"
        paths.extend(p for p in fs.glob(pattern) if "C13_" in p)
    timed = [(scan_time(p), p) for p in paths]
    timed = [(stamp, p) for stamp, p in timed if stamp is not None]
    if not timed:
        return None
    stamp, path = min(timed, key=lambda item: abs((item[0] - t).total_seconds()))
    if abs((stamp - t).total_seconds()) > SCAN_TOLERANCE_MIN * 60:
        return None
    return path


def frame(t):
    path = files_near(t)
    if path is None:
        return None
    with fs.open(path, "rb") as stream:
        with xr.open_dataset(stream, engine="h5netcdf") as ds:
            x = ds["x"].values
            y = ds["y"].values
            xi = np.where((x >= X_MIN) & (x <= X_MAX))[0]
            yi = np.where((y >= Y_MIN) & (y <= Y_MAX))[0]
            if len(xi) == 0 or len(yi) == 0:
                return None
            # Mantener un tamaño moderado y múltiplo de 4 para la U-Net.
            arr = ds["CMI"].isel(
                x=slice(int(xi.min()), int(xi.max()) + 1),
                y=slice(int(yi.min()), int(yi.max()) + 1)
            ).values.astype("float32")
    arr = arr[::2, ::2]
    h, w = arr.shape
    arr = arr[:(h // 4) * 4, :(w // 4) * 4]
    if min(arr.shape) < 16:
        return None
    return np.nan_to_num(arr, nan=300.0, posinf=300.0, neginf=300.0)


def make_pairs(days, label):
    X, Y = [], []
    for day in days:
        base = dt.datetime.fromisoformat(day)
        # Una muestra por cada 30 min; cada objetivo se busca por timestamp real.
        for minute in range(60, 1381, 30):
            t0 = base + dt.timedelta(minutes=minute - 30)
            t1 = base + dt.timedelta(minutes=minute)
            target_t = base + dt.timedelta(minutes=minute + HORIZON_MIN)
            a, b, target = frame(t0), frame(t1), frame(target_t)
            if a is None or b is None or target is None:
                continue
            if a.shape != b.shape or b.shape != target.shape:
                continue
            X.append(np.stack([(a - 260.0) / 40.0, (b - 260.0) / 40.0]))
            Y.append((target <= TARGET_K)[None].astype("float32"))
        print(label, day, "muestras acumuladas:", len(X))
    if not X:
        raise RuntimeError(f"No se generaron muestras para {label}. Revisar fechas/cobertura GOES.")
    return torch.tensor(np.asarray(X), dtype=torch.float32), torch.tensor(np.asarray(Y), dtype=torch.float32)


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True)
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2, self.mid = block(2, 16), block(16, 32), block(32, 64)
        self.up1, self.up2 = nn.ConvTranspose2d(64, 32, 2, 2), nn.ConvTranspose2d(32, 16, 2, 2)
        self.dec1, self.dec2 = block(64, 32), block(32, 16)
        self.pool = nn.MaxPool2d(2)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(self.pool(a))
        c = self.mid(self.pool(b))
        d = self.dec1(torch.cat([self.up1(c), b], dim=1))
        return self.out(self.dec2(torch.cat([self.up2(d), a], dim=1)))


def csi(pred, truth):
    pred, truth = pred.bool(), truth.bool()
    union = (pred | truth).sum().item()
    return float((pred & truth).sum().item() / union) if union else float("nan")


def evaluate(model, X, Y):
    model.eval()
    preds = []
    with torch.no_grad():
        for xb in DataLoader(TensorDataset(X), batch_size=BATCH):
            preds.append((torch.sigmoid(model(xb[0].to(device))).cpu() >= 0.5))
    pred = torch.cat(preds)
    truth = Y >= 0.5
    # Persistencia: el segundo frame de entrada se mantiene sin cambios.
    persistence = X[:, 1:2] * 40.0 + 260.0 <= TARGET_K
    return csi(pred, truth), csi(persistence, truth)


def train():
    Xtr, Ytr = make_pairs(DIAS_TRAIN, "TRAIN")
    Xv, Yv = make_pairs(DIAS_VAL, "VALIDACIÓN")
    Xt, Yt = make_pairs(DIAS_TEST, "TEST")

    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=device))
    loader = DataLoader(TensorDataset(Xtr, Ytr), batch_size=BATCH, shuffle=True)

    best_val = float("inf")
    best_state = None
    for epoch in range(EPOCHS):
        model.train()
        losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in DataLoader(TensorDataset(Xv, Yv), batch_size=BATCH):
                val_losses.append(criterion(model(xb[0].to(device)), yb.to(device)).item())
        mean_val = float(np.mean(val_losses))
        print(f"Época {epoch+1}/{EPOCHS} · train_loss={np.mean(losses):.4f} · val_loss={mean_val:.4f}")
        if mean_val < best_val:
            best_val = mean_val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.to(device)
    ia_csi, persistence_csi = evaluate(model, Xt, Yt)
    print(f"CSI IA TEST: {ia_csi:.4f}")
    print(f"CSI PERSISTENCIA TEST: {persistence_csi:.4f}")
    print("Diferencia CSI:", round(ia_csi - persistence_csi, 4))
    torch.save({
        "state_dict": model.cpu().state_dict(),
        "target_kelvin": TARGET_K,
        "horizon_minutes": HORIZON_MIN,
        "input_channels": 2,
        "train_days": DIAS_TRAIN,
        "validation_days": DIAS_VAL,
        "test_days": DIAS_TEST,
        "validation_loss": best_val,
        "test_csi": ia_csi,
        "persistence_csi": persistence_csi,
        "experimental": True,
    }, OUT)
    print("Modelo guardado:", OUT)
    print("No publicar como pronóstico operativo sin más fechas y validación independiente.")


train()
