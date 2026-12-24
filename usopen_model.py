#!/usr/bin/env python3
"""
US Open (men's singles) prediction model
========================================
Pipeline
  1. Download Jeff Sackmann's ATP match data (CC BY-NC-SA 4.0, non-commercial use only).
  2. One chronological pass builds PRE-MATCH features for every tour-level match
     (overall Elo, surface Elo, rolling serve/return strength, rank, age, height, hand).
  3. A logistic regression on feature *differences* (antisymmetric, no intercept) turns
     features into win probabilities.  Trained walk-forward: for each US Open year it only
     sees matches played before that tournament started.
  4. Each real US Open bracket is rebuilt from results; exact title odds come from dynamic
     programming over the bracket.  Backtest: 2010-2025 vs. rank-only and Elo-only baselines.
  5. Pre-draw forecast: random draws (with ATP-style seeding) from the latest ratings.

Usage:  python usopen_model.py [--no-download] [--draws 4000]
"""
import argparse
import copy
import glob
import os
import urllib.request
import warnings
from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "results")
BASE_URL = "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/main/atp"

FIRST_YEAR = 1995            # Elo warm-up starts here
TRAIN_START = "2000-01-01"   # regression only trains on matches from here
BACKTEST_YEARS = list(range(2010, 2026))
ROUNDS = ["R128", "R64", "R32", "R16", "QF", "SF", "F"]
ROUND_ORD = {"R128": 0, "R64": 1, "R32": 2, "R16": 3, "RR": 3, "QF": 4, "SF": 5, "BR": 5.5, "F": 6}
SPW0, RPW0 = 0.64, 0.36      # tour-average serve / return points won

FEATURES = ["elo", "surf_elo", "neg_log_rank", "spw", "rpw",
            "age", "age_sq", "height", "lefty", "elo_x_bo5"]
FIDX = {f: i for i, f in enumerate(FEATURES)}
MODELS = {  # which features each model variant may use
    "rank_only": ["neg_log_rank"],
    "elo_only": ["elo", "surf_elo", "elo_x_bo5"],
    "full": FEATURES,
}


# ----------------------------------------------------------------------------- data
def fetch_data():
    os.makedirs(DATA_DIR, exist_ok=True)
    this_year = date.today().year
    for y in range(FIRST_YEAR, this_year + 1):
        path = os.path.join(DATA_DIR, f"atp_matches_{y}.csv")
        if os.path.exists(path) and y < this_year:
            continue
        try:
            urllib.request.urlretrieve(f"{BASE_URL}/atp_matches_{y}.csv", path)
        except Exception as e:  # noqa
            print(f"  could not fetch {y}: {e}")


def load_matches():
    files = sorted(glob.glob(os.path.join(DATA_DIR, "atp_matches_*.csv")))
    df = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
    df["date"] = pd.to_datetime(df.tourney_date.astype(str), format="%Y%m%d")
    df = df[df.tourney_level.isin(["G", "M", "A", "F"])].copy()  # tour level, no Davis Cup
    df["round_ord"] = df["round"].map(ROUND_ORD).fillna(3)
    df["surface"] = df.surface.replace({"Carpet": "Hard"}).fillna("Hard")
    df["walkover"] = df.score.fillna("").str.contains("W/O|DEF|Walkover", case=False)
    df["best_of"] = df.best_of.fillna(3)
    # The file names the event "US Open" through 2019 and "Us Open" afterwards.
    df["is_uso"] = df.tourney_name.str.lower().eq("us open") & df.tourney_level.eq("G")
    return df.sort_values(["date", "round_ord", "match_num"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- brackets
def reconstruct_draw(t):
    """Return the 128 players in bracket order, rebuilt purely from match results."""
    by = {r: t[t["round"] == r] for r in ROUNDS}
    if len(by["R128"]) != 64 or len(by["F"]) != 1:
        return None

    def expand(row, k):
        if k == 0:
            return [row.winner_id, row.loser_id]
        out = []
        for pid in (row.winner_id, row.loser_id):
            m = by[ROUNDS[k - 1]]
            m = m[m.winner_id == pid]
            if len(m) != 1:
                raise ValueError("inconsistent bracket")
            out += expand(m.iloc[0], k - 1)
        return out

    try:
        return expand(by["F"].iloc[0], 6)
    except ValueError:
        return None


def us_open_info(df):
    info = {}
    for tid, t in df[df.is_uso].groupby("tourney_id"):
        order = reconstruct_draw(t)
        if order is None:
            print(f"  skipping {tid}: bracket could not be rebuilt")
            continue
        attrs = {}
        for r in t[t["round"] == "R128"].itertuples():
            attrs[r.winner_id] = dict(name=r.winner_name, rank=r.winner_rank, age=r.winner_age,
                                      ht=r.winner_ht, hand=r.winner_hand)
            attrs[r.loser_id] = dict(name=r.loser_name, rank=r.loser_rank, age=r.loser_age,
                                     ht=r.loser_ht, hand=r.loser_hand)
        info[tid] = dict(order=order, attrs=attrs, year=int(t.date.dt.year.iloc[0]),
                         start=t.date.min(), champ=t[t["round"] == "F"].iloc[0].winner_id)
    return info


# ----------------------------------------------------------------------------- ratings
class Player:
    def __init__(self, elo):
        self.elo = elo
        self.n = 0
        self.surf, self.n_surf = {}, {}
        self.spw, self.rpw, self.n_stat = SPW0, RPW0, 0


def init_elo(rank):
    if rank is None or rank != rank or rank <= 0:
        return 1500.0
    return float(np.clip(1700 - 80 * np.log(rank), 1000, 1800))


def k_factor(n):  # FiveThirtyEight-style decaying K
    return 250.0 / ((n + 5) ** 0.4)


def player_vec(p, surface, rank, age, ht, hand, bo5):
    """Per-player feature vector F(p); model features are F(A) - F(B)."""
    se = p.surf.get(surface, p.elo)
    r = rank if (rank == rank and rank > 0) else 300.0
    age = age if age == age else 26.0
    ht = ht if ht == ht else 185.0
    a = (age - 26.0) / 5.0
    return np.array([p.elo / 100, se / 100, -np.log(r), (p.spw - SPW0) * 10, (p.rpw - RPW0) * 10,
                     a, a * a, (ht - 185.0) / 10, 1.0 if hand == "L" else 0.0, p.elo / 100 * bo5])


def build_features(df, info):
    """Single chronological pass. Features use only information available before each match."""
    players, snaps, X, meta = {}, {}, [], []

    def get(pid, rank):
        if pid not in players:
            players[pid] = Player(init_elo(rank))
        return players[pid]

    for r in df.itertuples(index=False):
        if r.is_uso and r.tourney_id in info and r.tourney_id not in snaps:
            inf = info[r.tourney_id]
            snaps[r.tourney_id] = {pid: copy.deepcopy(players[pid]) if pid in players
                                   else Player(init_elo(inf["attrs"][pid]["rank"]))
                                   for pid in inf["order"]}
        if r.walkover:
            continue
        s, bo5 = r.surface, 1.0 if r.best_of == 5 else 0.0
        pw, pl = get(r.winner_id, r.winner_rank), get(r.loser_id, r.loser_rank)
        fw = player_vec(pw, s, r.winner_rank, r.winner_age, r.winner_ht, r.winner_hand, bo5)
        fl = player_vec(pl, s, r.loser_rank, r.loser_age, r.loser_ht, r.loser_hand, bo5)
        X.append(fw - fl)  # oriented winner-minus-loser
        meta.append((r.date, r.tourney_id, r.is_uso, r.tourney_level, s, r.winner_rank, r.loser_rank))

        # ---- updates (after the features were recorded) ----
        ew, el = pw.elo, pl.elo
        p = 1 / (1 + 10 ** (-(ew - el) / 400))
        pw.elo += k_factor(pw.n) * (1 - p)
        pl.elo -= k_factor(pl.n) * (1 - p)      # loser's expected score is (1 - p)
        sw, sl = pw.surf.get(s, ew), pl.surf.get(s, el)
        ps = 1 / (1 + 10 ** (-(sw - sl) / 400))
        nsw, nsl = pw.n_surf.get(s, 0), pl.n_surf.get(s, 0)
        pw.surf[s] = sw + k_factor(nsw) * (1 - ps)
        pl.surf[s] = sl - k_factor(nsl) * (1 - ps)
        pw.n_surf[s], pl.n_surf[s] = nsw + 1, nsl + 1
        pw.n += 1
        pl.n += 1
        if r.w_svpt == r.w_svpt and r.l_svpt == r.l_svpt and r.w_svpt > 0 and r.l_svpt > 0:
            w_spw = (r.w_1stWon + r.w_2ndWon) / r.w_svpt
            l_spw = (r.l_1stWon + r.l_2ndWon) / r.l_svpt
            for pp, sp, rp in ((pw, w_spw, 1 - l_spw), (pl, l_spw, 1 - w_spw)):
                a = max(1.0 / (pp.n_stat + 1), 0.03)
                pp.spw += a * (sp - pp.spw)
                pp.rpw += a * (rp - pp.rpw)
                pp.n_stat += 1

    meta = pd.DataFrame(meta, columns=["date", "tid", "is_uso", "level", "surface", "rank_w", "rank_l"])
    meta["year"] = meta.date.dt.year
    return np.array(X), meta, players, snaps


# ----------------------------------------------------------------------------- model
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_weights(X, feats):
    """Antisymmetric logistic regression -> weight vector in raw feature space."""
    idx = [FIDX[f] for f in feats]
    Xs = np.vstack([X[:, idx], -X[:, idx]])
    y = np.r_[np.ones(len(X)), np.zeros(len(X))]
    sc = Xs.std(axis=0)
    sc[sc == 0] = 1
    clf = LogisticRegression(C=1.0, fit_intercept=False, max_iter=2000).fit(Xs / sc, y)
    w = np.zeros(len(FEATURES))
    w[idx] = clf.coef_[0] / sc
    return w


def advance_probs(P):
    """P[i,j] = P(i beats j), players in bracket order. Returns P(win k rounds) for k=1..log2(n)."""
    n = P.shape[0]
    reach, out, b = np.ones(n), [], 1
    while b < n:
        G = n // b
        sib = np.arange(G) ^ 1
        Ps = P.reshape(G, b, G, b)[np.arange(G), :, sib, :]      # (G, b, b) vs sibling block
        Rb = reach.reshape(G, b)
        reach = (Rb * np.einsum("gij,gj->gi", Ps, Rb[sib])).reshape(n)
        out.append(reach.copy())
        b *= 2
    return out


def match_metrics(p, rank_w, rank_l):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(n=len(p), acc=(p > 0.5).mean(), logloss=-np.log(p).mean(), brier=((1 - p) ** 2).mean())


# ----------------------------------------------------------------------------- backtest
def backtest(X, meta, info):
    match_rows, title_rows, pooled = [], [], {m: [] for m in MODELS}
    title_cal = []
    pooled_rank_pick, pooled_ranks = [], []
    for year in BACKTEST_YEARS:
        tids = [t for t, i in info.items() if i["year"] == year]
        if not tids:
            continue
        tid = tids[0]
        inf = info[tid]
        train = ((meta.date >= TRAIN_START) & (meta.date < inf["start"])).values
        test = ((meta.tid == tid)).values
        weights = {m: fit_weights(X[train], f) for m, f in MODELS.items()}

        for m, w in weights.items():
            p = sigmoid(X[test] @ w)
            pooled[m].append(p)
            match_rows.append(dict(year=year, model=m, **match_metrics(p, None, None)))
        rw = meta.rank_w[test].fillna(300).values
        rl = meta.rank_l[test].fillna(300).values
        pick = np.where(rw < rl, 1.0, np.where(rw == rl, 0.5, 0.0))
        pooled_rank_pick.append(pick)
        match_rows.append(dict(year=year, model="higher_rank_wins", n=len(pick), acc=pick.mean(),
                               logloss=np.nan, brier=np.nan))

        # ---- title odds from a snapshot taken before the first ball is hit
        snap, order, attrs = None, inf["order"], inf["attrs"]
        snap_players = SNAPS[tid]
        F = np.array([player_vec(snap_players[pid], "Hard", attrs[pid]["rank"], attrs[pid]["age"],
                                 attrs[pid]["ht"], attrs[pid]["hand"], 1.0) for pid in order])
        champ_pos = order.index(inf["champ"])
        row = dict(year=year, champion=attrs[inf["champ"]]["name"])
        for m, w in weights.items():
            s = F @ w
            P = sigmoid(s[:, None] - s[None, :])
            title = advance_probs(P)[-1]
            assert abs(title.sum() - 1) < 1e-9, "title probabilities must sum to 1"
            row[f"{m}_p"] = title[champ_pos]
            row[f"{m}_rank"] = int((title > title[champ_pos]).sum() + 1)
            if m == "full":
                title_cal += [(year, float(t), int(i == champ_pos)) for i, t in enumerate(title)]
                top = np.argsort(-title)[:3]
                row["model_top3"] = ", ".join(f"{attrs[order[i]]['name']} {title[i]:.0%}" for i in top)
        title_rows.append(row)
        print(f"  {year}: trained on {train.sum():,} matches, tested on {test.sum()}")

    per_year = pd.DataFrame(match_rows)
    titles = pd.DataFrame(title_rows)
    # pooled match-level metrics
    meta_test = meta[meta.is_uso & meta.year.isin(BACKTEST_YEARS)]
    pooled_rows = []
    for m in MODELS:
        p = np.concatenate(pooled[m])
        pooled_rows.append(dict(model=m, **match_metrics(p, None, None)))
    pk = np.concatenate(pooled_rank_pick)
    pooled_rows.append(dict(model="higher_rank_wins", n=len(pk), acc=pk.mean(), logloss=np.nan, brier=np.nan))
    return per_year, titles, pd.DataFrame(pooled_rows), np.concatenate(pooled["full"]), \
        pd.DataFrame(title_cal, columns=["year", "p", "champ"])


def title_calibration(tc):
    """Expected vs actual champions, bucketed by pre-tournament title probability."""
    bins = [0, 0.01, 0.03, 0.10, 0.25, 1.0001]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (tc.p >= lo) & (tc.p < hi)
        rows.append(dict(bucket=f"{lo:.0%}-{min(hi, 1):.0%}", player_years=int(m.sum()),
                         expected_titles=tc.p[m].sum(), actual_titles=int(tc.champ[m].sum())))
    return pd.DataFrame(rows)


def reliability(p_winner):
    """Calibration of the favorite's win probability (winner-oriented p)."""
    pf = np.maximum(p_winner, 1 - p_winner)
    fav_won = (p_winner >= 0.5).astype(float)
    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (pf >= lo) & (pf < hi)
        if m.sum():
            rows.append(dict(bin=f"{lo:.0%}-{min(hi, 1):.0%}", n=int(m.sum()),
                             predicted=pf[m].mean(), actual=fav_won[m].mean()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- pre-draw forecast
def random_draw(n_players, rng):
    """Slot -> index into rank-sorted field (0 = top seed). ATP-style seeding for seeds 1-32."""
    n = 128
    slots = [None] * n
    slots[0], slots[127] = 0, 1
    p34 = [32, 95]
    rng.shuffle(p34)
    slots[p34[0]], slots[p34[1]] = 2, 3

    def free_blocks(size):
        return [b for b in range(0, n, size) if all(x is None for x in slots[b:b + size])]

    q = [16, 48, 64, 96]  # the unoccupied half-quarter of each quarter
    rng.shuffle(q)
    for seed, start in zip(range(4, 8), q):
        slots[start + rng.integers(16)] = seed
    for tier, size in ((range(8, 16), 8), (range(16, 32), 4)):
        fb = free_blocks(size)
        rng.shuffle(fb)
        for seed, start in zip(tier, fb):
            slots[start + rng.integers(size)] = seed
    rest = list(range(32, n))
    rng.shuffle(rest)
    it = iter(rest)
    return [s if s is not None else next(it) for s in slots]


def predraw_forecast(df, players, w, n_draws, seed=7):
    last = df.date.max()
    w_ = df[["date", "round_ord", "winner_id", "winner_name", "winner_rank", "winner_age", "winner_ht", "winner_hand"]]
    l_ = df[["date", "round_ord", "loser_id", "loser_name", "loser_rank", "loser_age", "loser_ht", "loser_hand"]]
    cols = ["date", "round_ord", "id", "name", "rank", "age", "ht", "hand"]
    w_.columns, l_.columns = cols, cols
    allp = pd.concat([w_, l_]).sort_values(["date", "round_ord"]).groupby("id").tail(1)
    active = allp[(allp.date >= last - pd.Timedelta(days=365)) & allp["rank"].notna()]
    field = active.sort_values("rank").head(128).reset_index(drop=True)
    F = np.array([player_vec(players[r.id], "Hard", r.rank, r.age, r.ht, r.hand, 1.0) for r in field.itertuples()])
    s = F @ w
    P = sigmoid(s[:, None] - s[None, :])
    rng = np.random.default_rng(seed)
    acc = np.zeros((7, len(field)))
    for _ in range(n_draws):
        slots = np.array(random_draw(len(field), rng))
        res = advance_probs(P[np.ix_(slots, slots)])
        for k in range(7):
            acc[k, slots] += res[k]
    acc /= n_draws
    out = pd.DataFrame(dict(player=field.name, atp_rank=field["rank"].astype(int),
                            elo=[players[i].elo for i in field.id],
                            hard_elo=[players[i].surf.get("Hard", np.nan) for i in field.id],
                            reach_QF=acc[3], reach_SF=acc[4], reach_final=acc[5], title=acc[6]))
    return out.sort_values("title", ascending=False).reset_index(drop=True), last



# ----------------------------------------------------------------------------- head-to-head tool export
def export_h2h(df, players, w, html_path, max_players=300):
    """Dump active players' ratings + past meetings into the <!--DATA--> block of h2h.html."""
    import json
    import re
    cutoff = df.date.max()
    cols = ["date", "round_ord", "id", "name", "rank", "age", "ht", "hand"]
    w_ = df[["date", "round_ord", "winner_id", "winner_name", "winner_rank", "winner_age", "winner_ht", "winner_hand"]]
    l_ = df[["date", "round_ord", "loser_id", "loser_name", "loser_rank", "loser_age", "loser_ht", "loser_hand"]]
    w_.columns, l_.columns = cols, cols
    last = pd.concat([w_, l_]).sort_values(["date", "round_ord"]).groupby("id").tail(1)
    act = last[(last.date >= cutoff - pd.Timedelta(days=548)) & last["rank"].notna()]
    act = act.sort_values("rank").head(max_players)
    out = []
    for r in act.itertuples():
        p = players[r.id]
        age = r.age + (cutoff - r.date).days / 365.25 if r.age == r.age else None
        out.append(dict(id=int(r.id), name=r.name, rank=int(r.rank), age=age,
                        ht=None if r.ht != r.ht else float(r.ht), hand=r.hand if isinstance(r.hand, str) else "R",
                        elo=p.elo, surf={k: v for k, v in p.surf.items()}, spw=p.spw, rpw=p.rpw))
    ids = {p["id"] for p in out}
    rec = {}
    for r in df[~df.walkover].itertuples(index=False):
        a, b = int(r.winner_id), int(r.loser_id)
        if a in ids and b in ids:
            key = f"{min(a, b)}|{max(a, b)}"
            rec.setdefault(key, [0, 0])[0 if a < b else 1] += 1
    payload = dict(features=FEATURES, weights=[float(x) for x in w], spw0=SPW0, rpw0=RPW0,
                   cutoff=f"{cutoff:%Y-%m-%d}", players=out, h2h=rec)
    if os.path.exists(html_path):
        html = open(html_path, encoding="utf-8").read()
        blob = json.dumps(payload, separators=(",", ":"), default=float)
        html = re.sub(r"<!--DATA-->.*?<!--/DATA-->", lambda m: f"<!--DATA-->{blob}<!--/DATA-->", html, flags=re.S)
        open(html_path, "w", encoding="utf-8").write(html)
        print(f"Updated {html_path} with {len(out)} players")
    json.dump(payload, open(os.path.join(OUT_DIR, "h2h_data.json"), "w"), default=float)
    return payload

# ----------------------------------------------------------------------------- main
def main():
    global SNAPS
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--draws", type=int, default=4000)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    if not args.no_download:
        print("Fetching data...")
        fetch_data()
    df = load_matches()
    print(f"Loaded {len(df):,} tour-level matches, {df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d}")

    info = us_open_info(df)
    print(f"Rebuilt {len(info)} US Open brackets")
    X, meta, players, SNAPS = build_features(df, info)

    print("\nWalk-forward backtest (train strictly before each tournament):")
    per_year, titles, pooled, p_full, title_cal = backtest(X, meta, info)

    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== Match-level, pooled over US Opens %d-%d ===" % (BACKTEST_YEARS[0], BACKTEST_YEARS[-1]))
    print(pooled.round(4).to_string(index=False))

    print("\n=== Calibration (full model, favorite's win prob) ===")
    rel = reliability(p_full)
    print(rel.round(3).to_string(index=False))

    tcal = title_calibration(title_cal)
    print("\n=== Title-probability calibration (all player-years, full model) ===")
    print(tcal.round(2).to_string(index=False))
    tcal.to_csv(os.path.join(OUT_DIR, "title_calibration.csv"), index=False)

    print("\n=== Title odds: probability assigned to the eventual champion ===")
    show = titles.copy()
    for c in [c for c in show.columns if c.endswith("_p")]:
        show[c] = show[c].map("{:.1%}".format)
    print(show.to_string(index=False))
    summ = {m: dict(mean_log_score=-np.log(titles[f"{m}_p"]).mean(),
                    top1=(titles[f"{m}_rank"] == 1).mean(), top5=(titles[f"{m}_rank"] <= 5).mean(),
                    avg_champ_rank=titles[f"{m}_rank"].mean(), avg_p=titles[f"{m}_p"].mean())
            for m in MODELS}
    print("\nTitle-odds summary (lower log score is better):")
    print(pd.DataFrame(summ).T.round(3).to_string())

    # ---- final fit on everything, then pre-draw forecast
    w_full = fit_weights(X[(meta.date >= TRAIN_START).values], FEATURES)
    coefs = pd.DataFrame(dict(feature=FEATURES, weight=w_full))
    print("\nFinal model weights (per unit of each feature difference):")
    print(coefs.round(4).to_string(index=False))

    fc, last = predraw_forecast(df, players, w_full, args.draws)
    last_t = df.loc[df.date == last, "tourney_name"].iloc[0]
    print(f"\n=== Pre-draw title odds (ratings through {last_t} {last.year}, hard court, best-of-5, {args.draws} random draws) ===")
    disp = fc.head(20).copy()
    for c in ["reach_QF", "reach_SF", "reach_final", "title"]:
        disp[c] = disp[c].map("{:.1%}".format)
    disp["elo"], disp["hard_elo"] = disp.elo.round(0), disp.hard_elo.round(0)
    print(disp.to_string(index=False))

    export_h2h(df, players, w_full, os.path.join(HERE, "h2h.html"))
    per_year.to_csv(os.path.join(OUT_DIR, "backtest_match_level_by_year.csv"), index=False)
    pooled.to_csv(os.path.join(OUT_DIR, "backtest_match_level_pooled.csv"), index=False)
    titles.to_csv(os.path.join(OUT_DIR, "backtest_title_odds.csv"), index=False)
    rel.to_csv(os.path.join(OUT_DIR, "calibration.csv"), index=False)
    coefs.to_csv(os.path.join(OUT_DIR, "model_weights.csv"), index=False)
    fc.to_csv(os.path.join(OUT_DIR, "predraw_forecast.csv"), index=False)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot([0.5, 1], [0.5, 1], "k--", lw=1)
        ax[0].plot(rel.predicted, rel.actual, "o-")
        for r in rel.itertuples():
            ax[0].annotate(f"n={r.n}", (r.predicted, r.actual), textcoords="offset points", xytext=(4, -12), fontsize=7)
        ax[0].set(xlabel="Predicted favorite win prob", ylabel="Actual favorite win rate",
                  title="US Open match calibration, 2010-2025")
        ax[1].bar(titles.year.astype(str), titles.full_p, label="full model")
        ax[1].plot(titles.year.astype(str), titles.rank_only_p, "o", color="C1", label="rank-only")
        ax[1].set(title="Prob. assigned to eventual champion (pre-tournament)", ylabel="probability")
        ax[1].tick_params(axis="x", rotation=60)
        ax[1].set_ylim(0, 0.58)
        ax[1].legend(loc="upper right", ncol=2)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "backtest.png"), dpi=140)
    except Exception as e:  # noqa
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
