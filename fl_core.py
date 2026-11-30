# =====================================================================
# Adaptive privacy-energy aware federated learning (MAPE-K) -- core code
# Pure PyTorch FL simulation + Opacus RDP accountant.
# =====================================================================
import copy, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, vmap, grad
from opacus.accountants.analysis.rdp import compute_rdp, get_privacy_spent
from sklearn.metrics import f1_score, roc_auc_score

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALPHAS = np.array([1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 128, 256], dtype=float)
SIGMA_GRID = np.geomspace(0.3, 60.0, 160)


# ---------------------------------------------------------------------
# Model: lightweight patch-based Time Series Transformer
# ---------------------------------------------------------------------
class TST(nn.Module):
    """Input (B, T, C). Splits time into patches, embeds, 2-layer encoder."""

    def __init__(self, seq_len, n_ch, n_classes, patch=16, d=64, heads=4, layers=2):
        super().__init__()
        assert seq_len % patch == 0, "seq_len must be divisible by patch"
        self.patch, self.n_tok = patch, seq_len // patch
        self.embed = nn.Linear(patch * n_ch, d)
        self.pos = nn.Parameter(torch.randn(1, self.n_tok, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x):
        B, T, C = x.shape
        x = x.reshape(B, self.n_tok, self.patch * C)
        h = self.encoder(self.embed(x) + self.pos)
        return self.head(self.norm(h.mean(1)))


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def get_vec(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def set_vec(model, vec):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.data.copy_(vec[i:i + n].view_as(p))
        i += n


# ---------------------------------------------------------------------
# Privacy accounting (record-level DP-SGD per client, RDP accountant)
# ---------------------------------------------------------------------
_PER_STEP = {}


def per_step_table(q):
    """RDP of ONE subsampled-Gaussian step for every sigma in SIGMA_GRID. Cached per q."""
    key = round(q, 6)
    if key not in _PER_STEP:
        _PER_STEP[key] = np.stack([np.asarray(compute_rdp(q=q, noise_multiplier=s, steps=1, orders=ALPHAS))
                                   for s in SIGMA_GRID])
    return _PER_STEP[key]


def rdp_of(sigma_idx, q, steps):
    return per_step_table(q)[sigma_idx] * steps


def _eps(rdp, delta):
    """Vectorised RDP -> (eps, delta) conversion (same formula as Opacus). rdp: (..., n_orders)."""
    o = ALPHAS
    e = rdp - (np.log(delta) + np.log(o)) / (o - 1) + np.log((o - 1) / o)
    return np.nanmin(e, axis=-1)


def eps_from(rdp, delta):
    return 0.0 if rdp is None else float(_eps(rdp, delta))


def sigma_for(rdp, q, steps, eps_target, delta):
    """Index into SIGMA_GRID of the smallest sigma with eps(rdp + this round) <= eps_target, or None."""
    base = 0.0 if rdp is None else rdp
    eps_all = _eps(base + per_step_table(q) * steps, delta)   # one value per grid sigma
    ok = np.where(eps_all <= eps_target)[0]
    return int(ok[0]) if len(ok) else None


# ---------------------------------------------------------------------
# Local training (non-private, FedProx, or DP-SGD with per-sample grads)
# ---------------------------------------------------------------------
def local_train(model, X, y, cfg, sigma=None, prox_mu=0.0, flip_labels=False, n_classes=2):
    """Trains `model` in place on (X, y). Returns (steps, q, samples_processed)."""
    model.train()
    n = len(X)
    bs = min(cfg["batch"], n)
    q = bs / n
    steps = max(1, int(cfg["local_epochs"] * n / bs))
    if cfg.get("opt", "sgd") == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    else:
        # momentum acts on the (already DP-noised) gradients: post-processing, privacy unaffected
        opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg.get("momentum", 0.0))
    w0 = [p.detach().clone() for p in model.parameters()] if prox_mu > 0 else None
    params = {k: v for k, v in model.named_parameters()}
    # Class weights from the client's OWN label counts (no data leaves the device), normalised to
    # mean 1. class_weight=True or "sqrt": w_c = sqrt(n / (K n_c)); "full": w_c = n / (K n_c),
    # capped at 20x to keep very rare classes from dominating. Helps rare classes (S, F beats).
    cw = None
    mode = cfg.get("class_weight", False)
    if mode:
        cnt = torch.bincount(y, minlength=n_classes).float() + 1.0
        cw = cnt.sum() / (n_classes * cnt)
        cw = cw.clamp(max=20.0) if mode == "full" else torch.sqrt(cw)
        cw = cw / cw.mean()

    def loss_one(p, xb, yb):
        out = functional_call(model, p, (xb.unsqueeze(0),))
        # reduction='sum' so the class weight scales this one sample's loss
        return F.cross_entropy(out, yb.unsqueeze(0), weight=cw, reduction="sum")

    ps_grad = vmap(grad(loss_one), in_dims=(None, 0, 0))

    for _ in range(steps):
        if sigma is None:
            idx = torch.randint(0, n, (bs,), device=X.device)
        else:  # Poisson sampling, as assumed by the accountant
            mask = torch.rand(n, device=X.device) < q
            idx = mask.nonzero().squeeze(1)
            if len(idx) == 0:
                continue
        xb, yb = X[idx], y[idx]
        if flip_labels:
            yb = (n_classes - 1) - yb
        opt.zero_grad()
        if sigma is None:
            loss = F.cross_entropy(model(xb), yb, weight=cw)
            if prox_mu > 0:
                loss = loss + 0.5 * prox_mu * sum(((p - p0) ** 2).sum() for p, p0 in zip(model.parameters(), w0))
            loss.backward()
        else:
            C = cfg["clip"]
            g = ps_grad({k: v.detach() for k, v in params.items()}, xb, yb)
            norms = torch.sqrt(sum((gi.reshape(len(idx), -1) ** 2).sum(1) for gi in g.values()))
            scale = (C / (norms + 1e-6)).clamp(max=1.0)
            for k, p in params.items():
                gs = (g[k] * scale.view(-1, *[1] * (g[k].dim() - 1))).sum(0)
                gs = gs + torch.randn_like(gs) * sigma * C
                p.grad = gs / (q * n)  # expected batch size
        opt.step()
    return steps, q, steps * bs


# ---------------------------------------------------------------------
# Compression and aggregation
# ---------------------------------------------------------------------
def topk(vec, frac):
    if frac >= 1.0:
        return vec, vec.numel() * 32
    k = max(1, int(frac * vec.numel()))
    _, idx = vec.abs().topk(k)
    out = torch.zeros_like(vec)
    out[idx] = vec[idx]
    return out, min(k * 64, vec.numel() * 32)  # 32-bit value + 32-bit index, never above dense


def quantize8(vec):
    lo, hi = vec.min(), vec.max()
    scale = (hi - lo).clamp(min=1e-12) / 255
    qv = torch.floor((vec - lo) / scale + torch.rand_like(vec))  # stochastic rounding
    return qv.clamp(0, 255) * scale + lo, vec.numel() * 8 + 64


LAST_KEEP = None
LAST_REF_KEEP = None


def aggregate(updates, weights, rule, trim=0.2, ref=None, trim_z=2.5, pairwise=True, sim_floor=0.2):
    U = torch.stack(updates)
    if rule == "mean":
        w = torch.tensor(weights, device=U.device, dtype=U.dtype)
        return (U * (w / w.sum()).unsqueeze(1)).sum(0)
    if rule == "trimmed":
        m = U.shape[0]
        b = int(math.ceil(trim * m))          # trim >= assumed malicious fraction
        if m - 2 * b < 1:
            return U.median(0).values
        S, _ = U.sort(0)
        return S[b:m - b].mean(0)
    if rule == "cosfilter":
        # Two-test robust filter for DP-noised federated learning.
        # (1) Reference test: c_i = cos(u_i, g0), g0 = server update on a small clean root dataset
        #     (as in FLTrust, Cao et al. NDSS'21). Drop low outliers: c_i < med(c) - z * 1.4826 * MAD(c).
        # (2) Similarity test (idea of FoolsGold, Fung et al. RAID'20): honest updates carry independent
        #     DP noise, so they are nearly orthogonal to each other; poisoned updates skip the noise and
        #     resemble each other. Drop updates whose highest cosine with any other update is a high
        #     outlier AND above an absolute floor (so honest clients are never dropped for tiny values).
        # Survivors are norm-bounded to their median norm and averaged with data-size weights.
        cos = (U @ ref) / (U.norm(dim=1) * ref.norm() + 1e-12)
        med = cos.median()
        mad = (cos - med).abs().median() * 1.4826 + 1e-6
        keep = cos >= med - trim_z * mad
        ref_keep = keep.clone()
        if pairwise and U.shape[0] >= 3:
            Un = U / (U.norm(dim=1, keepdim=True) + 1e-12)
            S = Un @ Un.T
            S.fill_diagonal_(-1.0)
            ms = S.max(dim=1).values
            mmed = ms.median()
            mmad = (ms - mmed).abs().median() * 1.4826 + 1e-6
            keep = keep & ~((ms > mmed + trim_z * mmad) & (ms > sim_floor))
        if keep.sum() == 0:
            keep = torch.ones_like(keep)
        global LAST_KEEP, LAST_REF_KEEP
        LAST_KEEP = keep.detach().cpu().numpy()          # for filter diagnostics in run()
        LAST_REF_KEEP = ref_keep.detach().cpu().numpy()
        V = U[keep]
        w = torch.tensor(weights, device=U.device, dtype=U.dtype)[keep]
        norms = V.norm(dim=1, keepdim=True)
        V = V * (norms.median() / (norms + 1e-12)).clamp(max=1.0)
        return (V * (w / w.sum()).unsqueeze(1)).sum(0)
    if rule == "consensus":
        # Sign-consensus filtering + norm bounding (robust to DP-noised honest updates):
        # 1) majority sign per coordinate, 2) drop updates whose cosine with it is <= 0,
        # 3) clip survivors to their median norm, 4) weighted mean.
        ref = torch.sign(torch.sign(U).sum(0))
        cos = (U @ ref) / (U.norm(dim=1) * ref.norm() + 1e-12)
        keep = cos > 0
        if keep.sum() == 0:
            keep = torch.ones_like(keep)
        V = U[keep]
        w = torch.tensor(weights, device=U.device, dtype=U.dtype)[keep]
        norms = V.norm(dim=1, keepdim=True)
        V = V * (norms.median() / (norms + 1e-12)).clamp(max=1.0)
        return (V * (w / w.sum()).unsqueeze(1)).sum(0)
    raise ValueError(rule)


# ---------------------------------------------------------------------
# Simulated device states and energy model (Eq. 1 of the paper)
# ---------------------------------------------------------------------
class Devices:
    def __init__(self, n, rng, cfg):
        self.rng, self.cfg = rng, cfg
        self.battery = rng.uniform(0.3, 1.0, n)            # fraction of capacity
        self.bw = rng.uniform(*cfg["bw_range_mbps"], n)     # Mbit/s, fixed per device

    def energy(self, samples, bits, i):
        e_cmp = self.cfg["j_per_sample"] * samples
        e_tx = self.cfg["p_tx_w"] * (bits / 1e6) / self.bw[i]
        return e_cmp + e_tx

    def drain_and_recharge(self, i, joules):
        self.battery[i] = max(0.0, self.battery[i] - joules / self.cfg["battery_j"])

    def step_recharge(self):
        charging = self.rng.random(len(self.battery)) < self.cfg["p_charge"]
        self.battery[charging] = np.minimum(1.0, self.battery[charging] + 0.5)


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, X, y, n_classes, bs=2048):
    model.eval()
    logits = torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])
    prob = logits.softmax(1).cpu().numpy()
    pred, yt = prob.argmax(1), y.cpu().numpy()
    f1 = f1_score(yt, pred, average="macro")
    try:
        auc = roc_auc_score(yt, prob[:, 1]) if n_classes == 2 else \
            roc_auc_score(yt, prob, multi_class="ovr", average="macro", labels=list(range(n_classes)))
    except ValueError:
        auc = float("nan")
    return float(f1), float(auc)


# ---------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------
METHODS = {
    #               dp: none|fixed|adaptive  comp: none|q8|adaptive  part: all|adaptive  agg
    "FedAvg":        dict(dp="none",     comp="none",     part="all",      agg="mean",    prox=0.0),
    "FedProx":       dict(dp="none",     comp="none",     part="all",      agg="mean",    prox=0.01),
    "DP-FedAvg":     dict(dp="fixed",    comp="none",     part="all",      agg="mean",    prox=0.0),
    "FedPAQ":        dict(dp="none",     comp="q8",       part="all",      agg="mean",    prox=0.0),
    "Ours":          dict(dp="adaptive", comp="adaptive", part="adaptive", agg="cosfilter", prox=0.0),
    # ablations
    "Ours-noAdaptDP":   dict(dp="fixed",    comp="adaptive", part="adaptive", agg="cosfilter", prox=0.0),
    "Ours-noAdaptComp": dict(dp="adaptive", comp="none",     part="adaptive", agg="cosfilter", prox=0.0),
    "Ours-noRobust":    dict(dp="adaptive", comp="adaptive", part="adaptive", agg="mean",    prox=0.0),
    "Ours-noAdaptPart": dict(dp="adaptive", comp="adaptive", part="all",      agg="cosfilter", prox=0.0),
}


def run(method, clients, test, n_classes, seq_len, n_ch, cfg, seed=0,
        eps_total=4.0, mal_frac=0.0, attack="none", root=None, log=print, ckpt=None):
    """clients: list of (X, y) tensors on DEV. test: (X, y). root: small clean server dataset (FLTrust).
    attack: 'none' | 'flip' (label flipping) | 'scale' (sign-flipped x10 update).
    ckpt: file path. If given, the full run state is saved every cfg['ckpt_every'] rounds and the
    run resumes from it after a crash / Colab timeout."""
    M = METHODS[method]
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    N, R, delta = len(clients), cfg["rounds"], cfg["delta"]
    model = TST(seq_len, n_ch, n_classes, patch=cfg["patch"]).to(DEV)
    d = n_params(model)
    dev = Devices(N, rng, cfg)
    n_mal = int(round(mal_frac * N))
    malicious = set(rng.choice(N, n_mal, replace=False).tolist()) if n_mal else set()
    acc = [None] * N                               # accumulated RDP per client
    n_part = np.zeros(N)                           # DP participations so far, per client
    resid = [None] * N                             # error-feedback residual for top-k, per client
    last_part = np.full(N, -1)                     # last round each client took part (starvation guard)

    # fixed-sigma DP: noise for full participation over all R rounds
    fixed_sigma = [None] * N
    if M["dp"] == "fixed":
        for i, (X, _) in enumerate(clients):
            bs = min(cfg["batch"], len(X)); q = bs / len(X)
            st = max(1, int(cfg["local_epochs"] * len(X) / bs))
            fixed_sigma[i] = sigma_for(None, q, st * R, eps_total, delta)

    tot_bits = tot_j = 0.0
    log_rows = []
    fstats = dict(mal_seen=0, mal_kept=0, hon_seen=0, hon_dropped=0, hon_drop_ref=0, hon_drop_sim=0)
    t0 = 0
    if ckpt and os.path.exists(ckpt):                  # ---- resume ----
        S = torch.load(ckpt, map_location=DEV, weights_only=False)
        model.load_state_dict(S["model"])
        acc, n_part, malicious = S["acc"], S["n_part"], S["malicious"]
        resid = S.get("resid", resid)
        last_part = S.get("last_part", last_part)
        dev.battery, dev.bw = S["battery"], S["bw"]
        rng.bit_generator.state = S["rng"]
        torch.set_rng_state(S["torch_rng"])
        if torch.cuda.is_available() and S.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(S["cuda_rng"])
        tot_bits, tot_j, log_rows, t0 = S["tot_bits"], S["tot_j"], S["log_rows"], S["t"]
        fstats = S.get("fstats", fstats)
        log(f"  [{method}] resumed from round {t0}/{R}")

    def save_ckpt(t_next):
        S = dict(model=model.state_dict(), acc=acc, n_part=n_part, malicious=malicious, resid=resid, last_part=last_part,
                 battery=dev.battery, bw=dev.bw, rng=rng.bit_generator.state,
                 torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                 tot_bits=tot_bits, tot_j=tot_j, log_rows=log_rows, t=t_next, fstats=fstats)
        tmp = ckpt + ".tmp"
        torch.save(S, tmp)
        os.replace(tmp, ckpt)                        # atomic: never leaves a half-written file

    for t in range(t0, R):
        w = get_vec(model)
        updates, weights, owners = [], [], []
        for i, (X, y) in enumerate(clients):
            is_mal = i in malicious
            bs = min(cfg["batch"], len(X)); q = bs / len(X)
            spent = eps_from(acc[i], delta)
            # ---- Monitor + Analyze + Plan ----
            # Adaptive local work: a low-battery client trains on a fraction rho of an epoch instead of
            # dropping out (rho = clip(B_i / B_ref, rho_min, 1)), so no subject is starved of rounds.
            # It skips the round only below a hard battery floor. Privacy accounting uses the real step count.
            # Modes (cfg['adaptive_work']):
            #   False   : skip if battery < beta_min
            #   True    : never skip above a 5% floor, local work rho scaled with battery
            #   'guard' : skip if battery < beta_min, BUT a client that has not taken part for
            #             max_gap rounds must join (above the floor) with reduced work -> no starvation.
            rho = 1.0
            if M["part"] == "adaptive" and not is_mal:
                if spent >= eps_total - 1e-6:
                    continue
                mode = cfg.get("adaptive_work", True)
                floor = cfg.get("beta_floor", 0.05)
                red = min(1.0, max(cfg.get("rho_min", 0.25), dev.battery[i] / cfg["b_ref"]))
                if mode == "guard":
                    if dev.battery[i] >= cfg["beta_min"]:
                        rho = 1.0
                    elif t - last_part[i] >= cfg.get("max_gap", 4) and dev.battery[i] >= floor:
                        rho = red
                    else:
                        continue
                elif mode:
                    if dev.battery[i] < floor:
                        continue
                    rho = red
                elif dev.battery[i] < cfg["beta_min"]:
                    continue
            ep = cfg["local_epochs"] * rho
            st = max(1, int(ep * len(X) / bs))
            sigma = None
            if M["dp"] == "fixed" and not is_mal:
                sigma = fixed_sigma[i]
                if sigma is None or eps_from((0 if acc[i] is None else acc[i]) + rdp_of(sigma, q, st), delta) > eps_total + 1e-6:
                    continue
            elif M["dp"] == "adaptive" and not is_mal:
                # Budget schedule: privacy loss grows ~sqrt(#participations), so target a cumulative
                # eps of eps_total*sqrt((k+1)/P), where P is the expected total number of participations
                # (participations so far + expected future ones at the observed participation rate).
                # Rounds a client skips (low energy) are re-spent as less noise in later rounds.
                k = n_part[i]
                rate = (k + 1) / (t + 1)
                P = max(k + 1, k + rate * (R - t))
                target = min(eps_total, eps_total * math.sqrt((k + 1) / P))
                sigma = sigma_for(acc[i], q, st, target, delta)
                if sigma is None:
                    continue
            sig_val = None if sigma is None else float(SIGMA_GRID[sigma])
            if M["comp"] == "adaptive":
                ratio = min(1.0, dev.battery[i] / cfg["b_ref"], dev.bw[i] / cfg["bw_ref"])
                frac = cfg["k_min"] + (cfg["k_max"] - cfg["k_min"]) * ratio
            # ---- Execute: local training ----
            local = copy.deepcopy(model)
            _, _, samples = local_train(local, X, y, dict(cfg, local_epochs=ep), sigma=sig_val, prox_mu=M["prox"],
                                        flip_labels=(is_mal and attack == "flip"), n_classes=n_classes)
            upd = get_vec(local) - w
            if is_mal and attack == "scale":
                upd = -10.0 * upd
            if M["comp"] == "adaptive":
                # Error feedback (Stich et al., 2018): coordinates not sent this round are kept and
                # added to the next update, so no information is permanently discarded.
                # Post-processing of the DP-protected update, so privacy is unaffected.
                v = upd if resid[i] is None else upd + resid[i]
                upd, bits = topk(v, frac)
                resid[i] = v - upd
            elif M["comp"] == "q8":
                upd, bits = quantize8(upd)
            else:
                bits = d * 32
            if sigma is not None:
                r = rdp_of(sigma, q, st)
                acc[i] = r if acc[i] is None else acc[i] + r
                n_part[i] += 1
            j = dev.energy(samples, bits, i)
            dev.drain_and_recharge(i, j)
            tot_bits += bits; tot_j += j
            updates.append(upd); weights.append(len(X)); owners.append(i)
            last_part[i] = t
        ref = None
        if M["agg"] == "cosfilter":
            assert root is not None, "cosine-filter aggregation needs a root dataset"
            srv = copy.deepcopy(model)
            local_train(srv, root[0], root[1], cfg)
            ref = get_vec(srv) - w
        if updates:
            set_vec(model, w + aggregate(updates, weights, M["agg"], cfg["trim"], ref=ref, trim_z=cfg.get("trim_z", 2.5),
                                     pairwise=cfg.get("pairwise_filter", True), sim_floor=cfg.get("sim_floor", 0.2)))
            if M["agg"] == "cosfilter" and LAST_KEEP is not None:     # filter diagnostics
                for o, k, kr in zip(owners, LAST_KEEP, LAST_REF_KEEP):
                    if o in malicious:
                        fstats["mal_seen"] += 1; fstats["mal_kept"] += int(k)
                    else:
                        fstats["hon_seen"] += 1; fstats["hon_dropped"] += int(not k)
                        fstats["hon_drop_ref"] += int(not kr); fstats["hon_drop_sim"] += int(kr and not k)
        dev.step_recharge()
        if (t + 1) % cfg["eval_every"] == 0 or t == R - 1:
            f1, auc = evaluate(model, *test, n_classes)
            log_rows.append(dict(round=t + 1, f1=f1, auc=auc, participants=len(updates)))
            log(f"  [{method}] round {t+1}/{R}  F1={f1:.4f}  AUROC={auc:.4f}  clients={len(updates)}")
        if ckpt and (t + 1) % cfg.get("ckpt_every", 5) == 0 and t + 1 < R:
            save_ckpt(t + 1)

    honest = [i for i in range(N) if i not in malicious]
    eps_used = [eps_from(acc[i], delta) for i in honest] if M["dp"] != "none" else [float("inf")]
    f1, auc = evaluate(model, *test, n_classes)
    return dict(method=method, seed=seed, eps_target=eps_total if M["dp"] != "none" else float("inf"),
                eps_max=float(max(eps_used)), f1=f1, auc=auc,
                mb_total=tot_bits / 8 / 1e6, mb_per_round=tot_bits / 8 / 1e6 / R,
                j_total=tot_j, j_per_round=tot_j / R,
                mal_frac=mal_frac, attack=attack, curve=log_rows, n_params=d, filter=fstats)


# ---------------------------------------------------------------------
# Partitioning helpers
# ---------------------------------------------------------------------
def dirichlet_split(X, y, n_clients, alpha, seed=0, min_size=20):
    rng = np.random.default_rng(seed)
    y_np = y.cpu().numpy()
    while True:
        parts = [[] for _ in range(n_clients)]
        for c in np.unique(y_np):
            idx = rng.permutation(np.where(y_np == c)[0])
            p = rng.dirichlet([alpha] * n_clients)
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p) for p in parts) >= min_size:
            break
    return [(X[torch.tensor(p)], y[torch.tensor(p)]) for p in parts]
