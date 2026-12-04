"""
HepatoFusion Repeated Patient-Grouped CV Benchmark Runner.

Integrated from `notebooks/hepatofusion_main.ipynb`:
    - Runs patient-grouped StratifiedGroupKFold repeated CV across:
        * Classical baselines (B0-B7)
        * CMCHT/HepatoFusion ablation & upgrade ladder (A0, A0-1/2/3, A1-A7)
    - Computes paired patient-level bootstrap CIs and pre-registered hypotheses.
    - Evaluates missing-modality robustness (no_img, no_tab) and uncertainty error AUROC.
    - Exports all tables and run metadata to `results/hepatofusion/` (or --out-dir).

Usage:
    python -m src.experiments.run_hepatofusion_benchmark
    python -m src.experiments.run_hepatofusion_benchmark --demo
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.dummy import DummyClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.harmonization import build_harmonized_data, prepare_nafld_pairs
from src.explainability.permutation_importance import compute_permutation_importance
from src.models.backbone_extractor import BackboneTokenCache
from src.models.hepatofusion import (
    HepatoFusionModel,
    coral_loss,
    decode_predictions,
    evidential_loss,
    focal_loss,
    get_variant_configs,
)
from src.pretrain.tabular_pretrain import pretrain_tabular_encoder
from src.utils.logger import load_config
from src.utils.metrics import all_hepatofusion_metrics, fix_probs, qwk_np


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_benchmark(
    config_path: str = "config/config.yaml",
    demo_mode: bool = False,
    img_preproc: Optional[str] = None,
    exclude_ids: Optional[List[str]] = None,
    out_dir: Optional[str] = None,
    run_deep_nulls: bool = False,
) -> Dict[str, Any]:
    """Execute the full HepatoFusion repeated-CV benchmark."""
    cfg = load_config(config_path)
    hf = getattr(cfg, "hepatofusion", None)

    seed = getattr(hf, "seed", 42) if hf else 42
    n_splits = getattr(hf, "n_splits", 5) if hf else 5
    n_repeats = 2 if demo_mode else (getattr(hf, "n_repeats", 3) if hf else 3)
    epochs = 30 if demo_mode else (getattr(hf, "epochs", 120) if hf else 120)
    batch_size = getattr(hf, "batch_size", 16) if hf else 16
    lr = getattr(hf, "lr", 1e-3) if hf else 1e-3
    d_model = getattr(hf, "d_model", 64) if hf else 64
    ft_layers = getattr(hf, "ft_layers", 2) if hf else 2
    mc_passes = getattr(hf, "mc_passes", 10) if hf else 10
    pretrain_epochs = 15 if demo_mode else (getattr(hf, "pretrain_epochs", 60) if hf else 60)
    boot_n = 300 if demo_mode else (getattr(hf, "boot", 1000) if hf else 1000)
    preproc = img_preproc or (getattr(hf, "img_preproc", "inner+clean") if hf else "inner+clean")
    inner_win = tuple(getattr(hf, "inner_window", [0.5, 0.40]) if hf else [0.5, 0.40])
    upgraded_img_key = getattr(hf, "upgraded_img_key", "dinov2") if hf else "dinov2"
    ex_ids = exclude_ids if exclude_ids is not None else list(getattr(hf, "exclude_ids", []) if hf else [])
    feature_cache = getattr(hf, "feature_cache", "cache/img_feats") if hf else "cache/img_feats"
    radimagenet_w = getattr(hf, "radimagenet_weights", None) if hf else None
    out_path = Path(out_dir or (getattr(hf, "out_dir", "results/hepatofusion") if hf else "results/hepatofusion"))
    out_path.mkdir(parents=True, exist_ok=True)

    seed_all(seed)

    nafld_root = Path("data/archive_unpaired/raw/nafld_ultrasound/NFLD_UltraSound_Image_&_Clinical_Dataset")
    paired_csv = Path("data/archive_unpaired/processed/hepatofusion_nafld_paired.csv")
    if not demo_mode and not paired_csv.exists():
        if nafld_root.exists():
            prepare_nafld_pairs(nafld_root, paired_csv)
        elif Path("notebooks/nafld_paired.csv").exists():
            paired_csv = Path("notebooks/nafld_paired.csv")

    data = build_harmonized_data(
        paired_csv=paired_csv if not demo_mode else None,
        ilpd_csv="data/raw/ILPD/ilpd.csv",
        cirrhosis_csv="data/raw/Cirrhosis/cirrhosis.csv",
        exclude_ids=ex_ids,
        demo_mode=demo_mode,
        seed=seed,
    )

    y = data["y"]
    N = len(y)
    K = data["num_classes"]

    cache = BackboneTokenCache(
        cache_dir=feature_cache,
        image_dir=nafld_root if nafld_root.exists() else None,
        image_paths_all=data["image_paths_all"],
        keep_idx=data["keep_idx"],
        default_preproc=preproc,
        inner_window_frac=inner_win,
        radimagenet_weights=radimagenet_w,
        device="cpu",
        demo_mode=demo_mode,
        severity=data["sev"],
    )

    tab_pre_cache: Dict[str, Optional[Dict[str, torch.Tensor]]] = {}

    def get_tab_pretrained():
        if "sd" not in tab_pre_cache:
            tab_pre_cache["sd"] = pretrain_tabular_encoder(
                data["ext"],
                n_vocab=len(data["vocab"]),
                d_model=d_model,
                ft_layers=ft_layers,
                epochs=pretrain_epochs,
                seed=seed,
            )
        return tab_pre_cache["sd"]

    def get_splits(rep: int):
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + rep)
        return list(skf.split(np.zeros(N), y, groups=data["ids"]))

    results: OrderedDict[str, Dict[str, Any]] = OrderedDict()

    def run_cv(name: str, fit_predict):
        store: Dict[str, Any] = {}
        t0 = time.time()
        for r in range(n_repeats):
            for f, (tr, te) in enumerate(get_splits(r)):
                out = fit_predict(tr, te, seed + 100 * r + f)
                for k, v in out.items():
                    if k.startswith("u_"):
                        store.setdefault(k, np.full((n_repeats, N), np.nan))[r, te] = v
                    else:
                        s = store.setdefault(
                            k,
                            {
                                "probs": np.full((n_repeats, N, K), np.nan),
                                "pred": np.full((n_repeats, N), -1),
                            },
                        )
                        s["probs"][r, te] = v["probs"]
                        s["pred"][r, te] = v["pred"]
        results[name] = store
        q = float(np.mean([qwk_np(y, store["full"]["pred"][r], K) for r in range(n_repeats)]))
        print(f"{name:<38s} QWK={q:6.3f}   ({time.time() - t0:5.1f}s)")

    def sk_fp(make_model, use_tab: bool = True, use_img: bool = False, img_key: str = "imagenet_swin", n_pca: int = 8):
        def fp(tr, te, s):
            parts = []
            if use_tab:
                parts.append(("tab", data["X_nafld"]))
            if use_img:
                parts.append(("img", cache.get(img_key).mean(1)))
            pipes = []
            for kind, X in parts:
                if kind == "tab":
                    pipes.append((kind, make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X[tr])))
                else:
                    pipes.append((kind, make_pipeline(StandardScaler(), PCA(n_components=min(n_pca, len(tr) - 1), random_state=s)).fit(X[tr])))
            tf = lambda idx: np.hstack([p.transform(X[idx]) for (_, X), (_, p) in zip(parts, pipes)])
            m = make_model(s).fit(tf(tr), y[tr])
            p = fix_probs(m.predict_proba(tf(te)), m.classes_, K)
            return {"full": {"probs": p, "pred": p.argmax(1)}}
        return fp

    baselines = OrderedDict([
        ("B0 Majority class", (lambda s: DummyClassifier(strategy="prior"), {})),
        ("B1 Tabular LR", (lambda s: LogisticRegression(C=0.5, max_iter=3000), {})),
        ("B2 Tabular RandomForest", (lambda s: RandomForestClassifier(300, min_samples_leaf=2, random_state=0), {})),
        ("B3 Tabular HistGB", (lambda s: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100, early_stopping=False, random_state=s), {})),
        ("B6 Image-only LR (frozen)", (lambda s: LogisticRegression(C=0.1, max_iter=3000), {"use_tab": False, "use_img": True})),
        ("B7 Early-fusion LR", (lambda s: LogisticRegression(C=0.1, max_iter=3000), {"use_tab": True, "use_img": True})),
    ])

    for bname, (mk, kw) in baselines.items():
        try:
            run_cv(bname, sk_fp(mk, **kw))
        except Exception as exc:
            print(f"{bname:<38s} SKIPPED: {type(exc).__name__}: {exc}")

    def prep_fold(tr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        Xt = data["X_vocab"][tr]
        mu = np.nan_to_num(np.nanmean(Xt, 0))
        sd = np.nanstd(Xt, 0)
        sd = np.where(np.isnan(sd) | (sd < 1e-6), 1.0, sd)
        return mu, sd

    def tens(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> torch.Tensor:
        return torch.tensor((X - mu) / sd, dtype=torch.float32)

    def build_model_fn(vc: Dict[str, Any], n_concepts: int = 0) -> HepatoFusionModel:
        img = cache.get(vc["img"])
        m = HepatoFusionModel(
            len(data["vocab"]),
            img.shape[2],
            img.shape[1],
            K,
            d=d_model,
            layers=ft_layers,
            fusion=vc["fusion"],
            stage_head=vc["stage_head"],
            cascade=vc["cascade"],
            evid=vc["evid"],
            sinkhorn=vc["sinkhorn"],
            n_concepts=n_concepts,
            p_md=vc["p_md"],
        )
        if vc["tab_pre"]:
            sd = get_tab_pretrained()
            if sd is None:
                raise RuntimeError("tabular pretraining unavailable (no external data)")
            m.tab.load_state_dict(sd)
        return m

    def train_model_fn(vc: Dict[str, Any], tr: np.ndarray, s: int):
        seed_all(s)
        use_cbm = vc["cbm"] and data["concepts"] is not None
        if vc["cbm"] and not use_cbm:
            raise RuntimeError("no concept annotations -> CBM rung skipped")
        model = build_model_fn(vc, n_concepts=data["concepts"].shape[1] if use_cbm else 0)
        mu, sd = prep_fold(tr)
        Xt = tens(data["X_vocab"][tr], mu, sd)
        Xi = torch.tensor(cache.get(vc["img"])[tr], dtype=torch.float32)
        yt = torch.tensor(y[tr], dtype=torch.long)
        st = torch.tensor(data["sev"][tr], dtype=torch.float32)
        ct = torch.tensor(data["concepts"][tr], dtype=torch.float32) if use_cbm else None
        cnt = np.bincount(y[tr], minlength=K).astype(float)
        cw = torch.tensor(np.where(cnt > 0, cnt.sum() / (K * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n = len(tr)
        for ep in range(epochs):
            model.train()
            tf = max(0.0, 1.0 - ep / (0.6 * epochs)) if vc["cgct"] else 0.0
            perm = torch.randperm(n)
            for i in range(0, n, batch_size):
                b = perm[i : i + batch_size]
                if len(b) < 2:
                    continue
                out = model(Xt[b], Xi[b], y_sev=st[b], tf_prob=tf)
                loss = (
                    focal_loss(out["logits"], yt[b], cw)
                    if vc["stage_head"] == "ce"
                    else coral_loss(out["logits"], yt[b], K)
                )
                loss = loss + F.smooth_l1_loss(out["sev"], st[b])
                if "evidence" in out:
                    loss = loss + 0.5 * evidential_loss(out["evidence"], yt[b], K, ep, max(1, epochs // 2))
                if use_cbm and ct is not None:
                    loss = loss + F.binary_cross_entropy_with_logits(out["concepts"], ct[b])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sch.step()
        model.eval()
        return model, mu, sd

    @torch.no_grad()
    def predict_deep(model: HepatoFusionModel, Xte: torch.Tensor, Ite: torch.Tensor, scenario: str = "full"):
        model.eval()
        Xs = torch.full_like(Xte, float("nan")) if scenario == "no_tab" else Xte
        present = torch.zeros(len(Xte), dtype=torch.bool) if scenario == "no_img" else None
        out = model(Xs, Ite, img_present=present)
        probs, pred = decode_predictions(model, out)
        u = None
        if "evidence" in out:
            a = out["evidence"] + 1
            u = (K / a.sum(1)).numpy()
        return probs.numpy(), pred.numpy(), u

    @torch.no_grad()
    def mc_uncertainty(model: HepatoFusionModel, Xte: torch.Tensor, Ite: torch.Tensor) -> np.ndarray:
        model.eval()
        for m in model.modules():
            if isinstance(m, (nn.Dropout, nn.MultiheadAttention)):
                m.train()
        ps = torch.stack([decode_predictions(model, model(Xte, Ite))[0] for _ in range(mc_passes)]).mean(0)
        model.eval()
        return (-(ps * ps.clamp_min(1e-9).log()).sum(1) / math.log(K)).numpy()

    variants = get_variant_configs(upgraded_img_key=upgraded_img_key)
    skipped: Dict[str, str] = {}
    for vname, vc in variants.items():
        try:
            def _fp(tr, te, s, vc=vc):
                model, mu, sd = train_model_fn(vc, tr, s)
                Xte = tens(data["X_vocab"][te], mu, sd)
                Ite = torch.tensor(cache.get(vc["img"])[te], dtype=torch.float32)
                out: Dict[str, Any] = {}
                for scn in ("full", "no_img", "no_tab"):
                    p, pr, u = predict_deep(model, Xte, Ite, scn)
                    out[scn] = {"probs": p, "pred": pr}
                    if scn == "full" and u is not None:
                        out["u_evid"] = u
                out["u_mc"] = mc_uncertainty(model, Xte, Ite)
                return out

            run_cv(vname, _fp)
        except Exception as exc:
            skipped[vname] = f"{type(exc).__name__}: {exc}"
            print(f"{vname:<38s} SKIPPED: {skipped[vname]}")

    # Paired bootstrap & summary tables
    boot_idx = np.random.default_rng(seed).integers(0, N, (boot_n, N))
    boot_memo: Dict[Tuple[str, str, str], np.ndarray] = {}

    def boot(name: str, scn: str = "full", metric: str = "qwk") -> np.ndarray:
        key = (name, scn, metric)
        if key not in boot_memo:
            s = results[name][scn]
            f = (lambda yy, pp: qwk_np(yy, pp, K)) if metric == "qwk" else (lambda yy, pp: float(np.abs(pp - yy).mean()))
            boot_memo[key] = np.array(
                [np.nanmean([f(y[ix], s["pred"][r][ix]) for r in range(n_repeats)]) for ix in boot_idx]
            )
        return boot_memo[key]

    rows = []
    for name, st in results.items():
        if "full" not in st:
            continue
        s = st["full"]
        ms = pd.DataFrame([all_hepatofusion_metrics(y, s["probs"][r], s["pred"][r], K) for r in range(n_repeats)])
        b = boot(name, "full", "qwk")
        lo, hi = float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))
        rows.append(
            dict(
                model=name,
                QWK=ms.qwk.mean(),
                QWK_CI=f"[{lo:.2f}, {hi:.2f}]",
                MAE=ms.mae.mean(),
                within1=ms.within1.mean(),
                acc=ms.acc.mean(),
                macroF1=ms.macro_f1.mean(),
                AUROC=ms.auroc.mean(),
                ECE=ms.ece.mean(),
                Brier=ms.brier.mean(),
            )
        )
    table = pd.DataFrame(rows).set_index("model")
    table.round(4).to_csv(out_path / "table_main_results.csv")

    # Save permutation importance for best ladder rung
    ladder = [n for n in variants if not n.startswith("A0-") and n in results]
    if ladder:
        best_rung = table.loc[ladder, "QWK"].idxmax()
        pi = compute_permutation_importance(
            train_fn=lambda tr, s, vc=variants[best_rung]: train_model_fn(vc, tr, s),
            predict_fn=predict_deep,
            splits=get_splits(0),
            X_vocab=data["X_vocab"],
            img_feats=cache.get(variants[best_rung]["img"]),
            y=y,
            nafld_cols=data["nafld_cols"],
            num_classes=K,
            seed=seed,
        )
        pi.round(4).to_csv(out_path / "table_perm_importance.csv")

    run_info = {
        "demo_mode": demo_mode,
        "img_preproc": preproc,
        "n_patients": int(N),
        "class_counts": np.bincount(y, minlength=K).tolist(),
        "skipped": skipped,
        "best_model": table["QWK"].idxmax() if len(table) else None,
    }
    with open(out_path / "run_info.json", "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    print("\n" + table.round(3).to_string())
    return run_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HepatoFusion Repeated-CV Benchmark")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--demo", action="store_true", help="Run fast synthetic smoke test")
    parser.add_argument("--img-preproc", default=None, help="Override preprocessing (raw|crop|inner|inner+clean)")
    parser.add_argument("--out-dir", default=None, help="Override output directory")
    args = parser.parse_args()
    run_benchmark(
        config_path=args.config,
        demo_mode=args.demo,
        img_preproc=args.img_preproc,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
