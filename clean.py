import pandas as pd

# --- Load CSV ---
INPUT_FOLDER = "data"
df = pd.read_csv(f"{INPUT_FOLDER}/all_stats_clean.csv")

drop_cols = [
    # Original irrelevant / ambiguous columns
    "Unnamed: 0",       # row index / rank, meaningless
    "PassYds",              # duplicate / ambiguous
    "Pick6",            # redundant with Int
    "Sk", "Yds.1", "Sk%", # sack stats, not useful for fantasy
    "Yds.1_rec", "Yds.1_rush", # duplicate / ambiguous
    "Att_rec", "Y/A_rec", # unused / irrelevant
    "depth_chart_order", "status", "injury_status",

    # Duplicated player_clean columns from merges
    "Player_clean_rush", "Player_clean_rec", "Player_clean_snap", "Player_clean_fant",

    # Rank / index columns from multiple merges
    "Rk", "Rk_rush", "Rk_rec", "Rk_snap", "Rk_fant",

    # Team / snap / special team % stats not needed
    "Off%.1", "DefSnp", "Def%", "STSnp", "ST %",
    "PPR.1",
    "full_name_clean",
    "player_clean",    # duplicate of player_clean
    "team",            # duplicate of team
    # Optional: advanced percentages you may not need
    "Inc", "Cmp%", "TD%", "Int%", "Rate", "Y/A", "AY/A", "ANY/A", "Y/C", "Succ%", "Ctch%", "Y/Tgt",
    "Succ%_rush", "Succ%_rec", "snaps"
]

# Drop any columns in the list that exist in df
df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")


# --- Rename columns for clarity ---
rename_cols = {
    "Player": "player_name",
    "Yds.2": "pass_yards",
    "Cmp": "pass_completions",
    "Att": "pass_attempts",
    "TD": "pass_TD",
    "Int": "interceptions",
    "RushYds": "rush_yards",
    "Att_rush": "rush_attempts",
    "TD_rush": "rush_TD",
    "RecYds": "rec_yards",
    "Tgt": "rec_targets",
    "Rec": "rec_catches",
    "TD_rec": "rec_TD",
    "Y/R": "rec_ypc",
    "Y/A_rush": "rush_ypa",
    "1D": "first_downs",
    "1D_rec": "first_downs_rec",
    "OffSnp": "snaps",
    "Off%": "snap_pct",
    "FantPt": "fantasy_points",
    "PPR": "ppr_points"
}

# Only rename columns that exist in the DataFrame
rename_cols_filtered = {k: v for k, v in rename_cols.items() if k in df.columns}
df = df.rename(columns=rename_cols_filtered)

# --- Keep only relevant numeric columns for modeling ---
numeric_features = [
    "pass_yards", "pass_completions", "pass_attempts", "pass_TD", "interceptions",
    "rush_yards", "rush_attempts", "rush_TD",
    "rec_yards", "rec_targets", "rec_catches", "rec_TD",
    "rush_ypa", "rec_ypc", "first_downs", "first_downs_rec", 
    "snaps", "snap_pct", "fantasy_points", "ppr_points"
]

numeric_features = [c for c in numeric_features if c in df.columns]
df[numeric_features] = df[numeric_features].fillna(0)

# --- Load draft info ---
draft_info = pd.read_csv("data/draft_info.csv")

# Normalize player names to match your cleaned stats
draft_info["Player_clean"] = draft_info["Player"].str.lower().str.replace(r"[^a-z ]", "", regex=True)

# Keep only one row per player
draft_info_unique = draft_info.drop_duplicates(subset="Player_clean").drop(columns="Player")

# Merge into stats
df = df.merge(
    draft_info_unique,
    on="Player_clean",
    how="left"
)

# Fill blanks for undrafted players
draft_cols = ["Draft Team", "Round", "Pick", "Draft Year", "College"]
for col in draft_cols:
    if col in df.columns:
        df[col] = df[col].fillna("")

rename_cols = {
    "Draft Team": "draft_team",
    "Round": "round",
    "Pick": "pick",
    "Draft Year": "draft_year",
    "College": "college",
    "Week": "week",
    "Day": "day",
    "Date": "date",
    "Team": "team",
    "Opp": "opp",
    "Result": "result",
    "Home_Away": "home_away",
    "Pos": "pos",
    "G#": "game",
    "Age": "age",
    "Player_clean": "player_clean"
}

# Only rename columns that exist in the DataFrame
rename_cols_filtered = {k: v for k, v in rename_cols.items() if k in df.columns}
df = df.rename(columns=rename_cols_filtered)

print("Cleaned columns:", df.columns.tolist())

# --- Save final CSV ---
df.to_csv(f"{INPUT_FOLDER}/cleaned_stats_with_draft.csv", index=False)