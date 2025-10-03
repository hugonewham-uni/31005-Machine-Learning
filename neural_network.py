import math
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# ----------------------------
# Config
# ----------------------------
INPUT_FOLDER = "data"
DATA_CSV = f"{INPUT_FOLDER}/cleaned_stats_with_draft.csv"
TARGET = "ppr_points"
PLAYER_COL = "player_clean"
TEST_YEAR = 2024
MODEL_OUT = "ppr_nn.pt"
PRED_OUT = "backtest_predictions.csv"

device = torch.device("mps" if torch.backends.mps.is_available() else
                      "cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ----------------------------
# Load
# ----------------------------
df = pd.read_csv(DATA_CSV)
print("Loaded rows:", len(df))

# Drop bad rows
df = df.dropna(subset=[TARGET, PLAYER_COL]).reset_index(drop=True)

metadata_cols = [
    "player_name", "player_clean", "team", "pos",
    "home_away", "opp", "day", "game", "week", "date", "age",
    "draft_team", "round", "pick", "draft_year", "college",
    "fantasy_points", "ppr_points"
]

stats_cols = [
    "pass_completions","pass_attempts","pass_yards","pass_TD","interceptions",
    "rush_attempts","rush_yards","rush_TD","rush_ypa",
    "rec_targets","rec_catches","rec_yards","rec_TD","rec_ypc",
    "first_downs","first_downs_rec","snap_pct"
]

stats_cols = [c for c in stats_cols if c in df.columns]

# Parse year
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["year"] = df["date"].dt.year

# ----------------------------
# Feature engineering
# ----------------------------

# Age
if "age" in df.columns:
    df["age_num"] = df["age"].astype(str).str.extract(r"(\d+)").astype(float)
else:
    df["age_num"] = np.nan

# Draft features
df["draft_year"] = pd.to_numeric(df["draft_year"], errors="coerce")
df["round"] = pd.to_numeric(df["round"], errors="coerce")
df["pick"] = pd.to_numeric(df["pick"], errors="coerce")
df["years_pro"] = df["year"] - df["draft_year"]
df["years_pro"] = df["years_pro"].fillna(-1).astype(int)
df["is_rookie"] = (df["years_pro"] == 0).astype(int)

# Team vacancy proxy
if "snaps" in df.columns:
    team_snaps = df.groupby(["team", "year"])["snaps"].transform("sum")
    df["team_vacancy"] = 1 - (df["snaps"] / team_snaps)
else:
    df["team_vacancy"] = 0.0

# ----------------------------
# Season-level aggregates per player
# ----------------------------
agg = df.groupby([PLAYER_COL,"year"])[stats_cols+[TARGET]].mean().reset_index()
agg["ppg"] = agg[TARGET]

# ----------------------------
# Usage proxies / previous season stats
# ----------------------------
usage_cols = []
for c in ["snap_pct","rec_targets","rush_attempts","pass_attempts"]:
    if c in df.columns:
        usage_cols.append(c)

player_season = df.groupby([PLAYER_COL,"year"]).agg({c:"mean" for c in usage_cols}).reset_index()
player_season = player_season.sort_values([PLAYER_COL,"year"])

for c in usage_cols:
    player_season[f"prev_{c}"] = player_season.groupby(PLAYER_COL)[c].shift(1)

# Merge prev-season usage into df
df = df.merge(player_season[[PLAYER_COL,"year"]+[f"prev_{c}" for c in usage_cols]], on=[PLAYER_COL,"year"], how="left")

# ----------------------------
# Team vacancy: top player last year
# ----------------------------
player_pos_season = df.groupby(["team","pos",PLAYER_COL,"year"]).agg({
    "snap_pct":"mean", "rec_targets":"sum", "rush_attempts":"sum"
}).reset_index()
player_pos_season["rank_team_pos"] = player_pos_season.groupby(["team","pos","year"])["snap_pct"].rank(method="first", ascending=False)

top_players = player_pos_season[player_pos_season["rank_team_pos"]==1][["team","pos","year",PLAYER_COL,"snap_pct"]].rename(
    columns={PLAYER_COL:"team_top_player","snap_pct":"team_top_snap"}
)
top_players = top_players.sort_values(["team","pos","year"])
top_players["prev_team_top_player"] = top_players.groupby(["team","pos"])["team_top_player"].shift(1)
top_players["prev_team_top_snap"] = top_players.groupby(["team","pos"])["team_top_snap"].shift(1)
top_players["team_vacancy"] = (top_players["team_top_player"] != top_players["prev_team_top_player"]).astype(int)

df = df.merge(top_players[["team","pos","year","team_vacancy","prev_team_top_player","prev_team_top_snap"]],
              on=["team","pos","year"], how="left")

# ----------------------------
# Features for NN
# ----------------------------
feature_cols = stats_cols + ["age_num","years_pro","round","pick","draft_year","team_vacancy","is_rookie"]
for c in usage_cols:
    feature_cols.append(f"prev_{c}")

# ----------------------------
# Build lagged dataset (prev year stats -> predict next year ppg)
# ----------------------------
rows = []
for pid in agg[PLAYER_COL].unique():
    ph = agg[agg[PLAYER_COL]==pid].sort_values("year")
    for i in range(1,len(ph)):
        prev = ph.iloc[i-1]
        curr = ph.iloc[i]
        row = {PLAYER_COL: pid, "year": curr["year"], "ppg": curr["ppg"]}
        for f in feature_cols:
            if f in prev:
                row[f] = prev[f]
            else:
                row[f] = np.nan
        rows.append(row)

lagged = pd.DataFrame(rows)
print("Lagged dataset:", lagged.shape)

# Drop rows with any missing feature
#lagged = lagged.dropna(subset=feature_cols)
lagged[feature_cols] = lagged[feature_cols].fillna(0)

# ----------------------------
# Train / Val split
# ----------------------------
train = lagged[lagged["year"] < TEST_YEAR].copy()
val   = lagged[lagged["year"] == TEST_YEAR].copy()

X_train = train[feature_cols].values
y_train = train["ppg"].values.astype(np.float32)
X_val   = val[feature_cols].values
y_val   = val["ppg"].values.astype(np.float32)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)

train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                         torch.tensor(y_train, dtype=torch.float32).view(-1,1))
val_ds   = TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                         torch.tensor(y_val, dtype=torch.float32).view(-1,1))

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False)

print("Training with features:", feature_cols)
print("Shape:", X_train.shape)

# ----------------------------
# Model
# ----------------------------
class NNModel(nn.Module):
    def __init__(self, in_dim, hidden=[128,64], dropout=0.2):
        super().__init__()
        layers = []
        last = in_dim
        for h in hidden:
            layers.append(nn.Linear(last, h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            last = h
        layers.append(nn.Linear(last, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

model = NNModel(X_train.shape[1]).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

# ----------------------------
# Training loop w/ early stopping
# ----------------------------
best_val_loss = float("inf")
patience, patience_counter = 5, 0

for epoch in range(50):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()

    model.eval()
    val_losses = []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            val_losses.append(criterion(model(xb), yb).item())
    val_loss = np.mean(val_losses)
    print(f"Epoch {epoch+1}, Val Loss {val_loss:.4f}")

    if val_loss < best_val_loss - 1e-6:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), MODEL_OUT)
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

# Load best
model.load_state_dict(torch.load(MODEL_OUT, map_location=device))

# ----------------------------
# Predictions
# ----------------------------
model.eval()
with torch.no_grad():
    preds = model(torch.tensor(X_val, dtype=torch.float32).to(device)).cpu().numpy().flatten()
val["predicted_ppg"] = preds

# ----------------------------
# Add season + career stats
# ----------------------------
season_stats = df.groupby([PLAYER_COL,"year"])[TARGET].agg(["mean","std"]).reset_index()
season_stats.rename(columns={"mean":"season_mean","std":"season_std"}, inplace=True)

career_stats = df.groupby(PLAYER_COL)[TARGET].agg(["mean","std"]).reset_index()
career_stats.rename(columns={"mean":"career_mean","std":"career_std"}, inplace=True)

val = val.merge(season_stats, on=[PLAYER_COL,"year"], how="left")
val = val.merge(career_stats, on=PLAYER_COL, how="left")

val["z_score"] = (val["predicted_ppg"] - val["career_mean"]) / val["career_std"]

# ----------------------------
# Metrics
# ----------------------------
mse = mean_squared_error(val["ppg"], val["predicted_ppg"])
rmse = math.sqrt(mse)
r2 = r2_score(val["ppg"], val["predicted_ppg"])
print(f"Model MSE: {mse:.4f}, Model RMSE: {rmse:.4f}, R²: {r2:.4f}")

# ----------------------------
# Save output
# ----------------------------
val[[
    PLAYER_COL,"year","ppg","predicted_ppg",
    "season_mean","season_std",
    "career_mean","career_std",
    "z_score"
]].to_csv(PRED_OUT, index=False)

print("Saved predictions to", PRED_OUT)
