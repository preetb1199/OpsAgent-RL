#!/usr/bin/env python3
"""Deterministically regenerate all 4 OpsAgent-RL v1.0 public scientific figures
(PNG 300 DPI, SVG, PDF) strictly from audited Task 1 & Task 2A verification records ($0.00 API).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "docs" / "figures"
OUT_SVG = OUT_PNG / "svg"
OUT_PDF = OUT_PNG / "pdf"

NAVY, NAVY_DARK, SLATE, TEAL = "#1B365D", "#102440", "#3B6EA5", "#167C80"
AMBER, CRIMSON, GRAY, LIGHT, BORDER = "#B45309", "#B91C1C", "#64748B", "#F8FAFC", "#CBD5E1"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": BORDER, "axes.linewidth": 0.9,
        "axes.grid": True, "grid.color": "#E2E8F0", "grid.linewidth": 0.7,
        "axes.axisbelow": True, "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.labelsize": 9.6, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2, "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none", "pdf.fonttype": 42,
    })


def save_all(fig: plt.Figure, stem: str) -> None:
    for d in (OUT_PNG, OUT_SVG, OUT_PDF):
        d.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_SVG / f"{stem}.svg", bbox_inches="tight")
    fig.savefig(OUT_PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {stem}")


def fig01_architecture_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(
        0.25,
        4.88,
        "OpsAgent-RL v1.0 — Pure-PyTorch Verifiable-Reward Post-Training & Operations POMDP Testbed",
        fontsize=13.0,
        fontweight="bold",
        color=NAVY_DARK,
    )
    ax.text(
        0.25,
        4.55,
        (
            "Common Random Numbers fulfillment simulator, 7 allow-listed JSON tools, "
            "LoRA SFT/RFT/DPO/IPO/GRPO trainers, and OPE"
        ),
        fontsize=9.2,
        color=GRAY,
    )

    boxes = [
        (
            0.25, 2.15, 2.25, 2.10, "#EEF2FF", NAVY, "1. CRN POMDP",
            "5-queue fulfillment\n• Exact paired RNG stream\n• Normal & pack_outage\n"
            "• Disruption-onset timing\n• Large planner headroom",
        ),
        (
            2.85, 2.15, 2.35, 2.10, "#F0FDFA", TEAL, "2. Tool Sandbox",
            "7 allow-listed tools\n• Strict ReAct JSON schema\n• Fail-closed invalid_policy\n"
            "• Closes +31.47 reward hack\n• Stateless reference policy",
        ),
        (
            5.55, 2.15, 2.25, 2.10, "#FEF3C7", AMBER, "3. LoRA Trainers",
            "Pure-PyTorch suite\n• SFT (DART planner traces)\n• Iterated RFT, DPO, IPO\n"
            "• 1-step bandit GRPO (k3)\n• Chunked hidden-state CE",
        ),
        (
            8.15, 2.15, 2.35, 2.10, "#EFF6FF", SLATE, "4. Continual & OPE",
            "Statistical diagnostics\n• BWT / Forgetting metrics\n• Cross-fitted FQI / FQE\n"
            "• IS / WIS / PDIS / DR / ESS\n• Clustered Wilson CIs",
        ),
        (
            10.85, 2.15, 2.10, 2.10, "#FEF2F2", CRIMSON, "5. Verified Audit",
            "69/69 tests passing\n• 0 ruff lint errors\n• 10 Task-1 defects fixed\n"
            "• SHA-256 stage seeds\n• $0.00 offline smoke",
        ),
    ]
    for x, y, w, h, fc, ec, title, body in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                    facecolor=fc, edgecolor=ec, linewidth=1.6))
        ax.text(x + 0.12, y + h - 0.24, title, fontsize=9.8, fontweight="bold", color=ec, va="top")
        ax.text(x + 0.12, y + h - 0.54, body, fontsize=8.0, color="#1E293B", va="top", linespacing=1.35)

    for x0, x1 in [(2.56, 2.79), (5.26, 5.49), (7.86, 8.09), (10.56, 10.79)]:
        ax.annotate("", xy=(x1, 3.20), xytext=(x0, 3.20),
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.8, mutation_scale=13))

    ax.add_patch(FancyBboxPatch((0.25, 0.26), 12.70, 1.50, boxstyle="round,pad=0.06,rounding_size=0.10",
                                facecolor=LIGHT, edgecolor=BORDER, linewidth=1.2))
    ax.text(0.45, 1.52, "Verified GRPO Objective & Reward-Hacking Guard", fontsize=9.5, fontweight="bold", color=NAVY_DARK)
    ax.text(
        0.45,
        1.15,
        (
            r"$\mathcal{L}_{\mathrm{GRPO}} = -\mathbb{E}[\min(r_t \hat{A},\,"
            r"\mathrm{clip}(r_t, 1-\epsilon, 1+\epsilon)\hat{A}) - \beta\, "
            r"D_{\mathrm{KL}}^{k_3}(\pi_\theta \| \pi_{\mathrm{ref}})]$"
            "   with active KL on zero-var groups"
        ),
        fontsize=9.1,
        color="#0F172A",
    )
    ax.text(
        0.45,
        0.62,
        (
            "Open-source algorithmic testbed (v1.0, 69/69 tests passing): "
            "deterministic CRN simulator, LoRA trainers, and OPE diagnostics."
        ),
        fontsize=7.7,
        color=GRAY,
        linespacing=1.35,
    )
    save_all(fig, "fig01_architecture_pipeline")


def fig02_simulator_headroom_and_reward_audit() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Verified baseline_sanity.py simulator headroom
    regimes = ["Normal Regime\n(Total Reward)", "Pack Outage\n(Total Reward)"]
    greedy = [2185, -2785]
    planner = [5215, 1991]
    x = np.arange(len(regimes))
    w = 0.34
    b1 = ax1.bar(x - w / 2, greedy, width=w, color=AMBER, edgecolor=NAVY_DARK, label="deadline_greedy (SLA 0.89 / 0.73)")
    b2 = ax1.bar(x + w / 2, planner, width=w, color=TEAL, edgecolor=NAVY_DARK, label="rollout_planner (SLA 0.98 / 0.89)")
    ax1.axhline(0, color=NAVY_DARK, lw=1.0)
    for b, v in zip(b1, greedy):
        va = "bottom" if v >= 0 else "top"
        off = 160 if v >= 0 else -180
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + off,
            f"{v:,}",
            ha="center",
            va=va,
            fontsize=8.6,
            fontweight="bold",
            color=AMBER,
        )
    for b, v in zip(b2, planner):
        ax1.text(
            b.get_x() + b.get_width() / 2,
            v + 160,
            f"{v:,}",
            ha="center",
            va="bottom",
            fontsize=8.6,
            fontweight="bold",
            color=TEAL,
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(regimes, fontsize=9.0)
    ax1.set_ylim(-3600, 6300)
    ax1.set_ylabel("Episode Cumulative Reward (CRN Paired)")
    ax1.set_title("(A) Verified Fulfillment Simulator Headroom (baseline_sanity.py)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Invalid-Action Reward Hacking Fix (Check 7c)
    cats = [
        "Valid Bad Plan\n(Explicit Penalty)",
        "Buggy Fallback\n(prev_alloc Hack)",
        "v1.0 Fail-Closed\n(invalid_policy='zero')",
    ]
    rews = [-31.475, -0.0085, -31.475]
    cols = [SLATE, CRIMSON, TEAL]
    ax2.bar(cats, rews, color=cols, edgecolor=NAVY_DARK, width=0.52)
    ax2.axhline(0, color=NAVY_DARK, lw=1.0)
    ax2.text(0, -33.2, "-31.48", ha="center", va="top", fontsize=8.6, fontweight="bold", color=NAVY_DARK)
    ax2.text(1, 1.2, "-0.0085\n(+31.47 hack!)", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=CRIMSON)
    ax2.text(2, -33.2, "Fail-Closed\nZero Alloc", ha="center", va="top", fontsize=8.4, fontweight="bold", color=TEAL)
    ax2.set_ylim(-40, 8)
    ax2.set_ylabel("Step Reward on Malformed Action")
    ax2.set_title("(B) Audited Bug Fix: Closing Invalid-JSON Reward Hacking")

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig02_simulator_headroom_and_reward_audit")


def fig03_posttraining_stages_and_memory() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Verified Task 2A Qwen2.5-0.5B-Instruct MPS stage evaluation
    metrics = [
        "GSM8K Strict\n(SFT, n=160)",
        "GSM8K Lenient\n(SFT, n=160)",
        "Format Rate\n(SFT, n=160)",
        "HelpSteer2\nRM Acc",
        "HelpSteer2\nDPO Implicit",
    ]
    before = [5.63, 29.38, 8.75, 42.19, 50.00]
    after = [29.38, 29.38, 97.50, 64.84, 60.94]
    x = np.arange(len(metrics))
    w = 0.35
    ax1.bar(x - w / 2, before, width=w, color=GRAY, alpha=0.80, edgecolor=NAVY_DARK, label="Before Stage")
    ax1.bar(x + w / 2, after, width=w, color=TEAL, edgecolor=NAVY_DARK, label="After LoRA Stage")
    for i, a in enumerate(after):
        ax1.text(i + w / 2, a + 2.0, f"{a:.1f}%", ha="center", fontsize=7.6, fontweight="bold", color=NAVY_DARK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=7.8)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Held-Out Test Metric (%)")
    ax1.set_title("(A) Qwen2.5-0.5B Post-Training: Strict vs. Lenient Gap")
    ax1.legend(loc="upper left", frameon=True)

    # Panel B: Apple M3 MPS Memory Forensics (Task 2A)
    configs = ["Naive bf16\n(No Checkpointing)\nSwap Collapse", "Chunked CE + Grad\nCkpt + Watermark\n(4/4 Runs Clean)"]
    driver_mb = [14045.8, 2500.0]
    swap_mb = [6542.0, 0.0]
    x2 = np.arange(len(configs))
    w2 = 0.35
    ax2.bar(x2 - w2 / 2, [v / 1024 for v in driver_mb], width=w2, color=NAVY, edgecolor=NAVY_DARK, label="Peak MPS Driver (GB)")
    ax2.bar(x2 + w2 / 2, [v / 1024 for v in swap_mb], width=w2, color=CRIMSON, edgecolor=NAVY_DARK, label="Host Swap Spike (GB)")
    ax2.text(-w2 / 2, 14.1, "13.7 GB", ha="center", fontsize=8.6, fontweight="bold", color=NAVY)
    ax2.text(w2 / 2, 6.7, "+6.4 GB\nSwap Trip", ha="center", fontsize=8.2, fontweight="bold", color=CRIMSON)
    ax2.text(1 - w2 / 2, 2.9, "1.3–2.5 GB\n(~35× faster)", ha="center", fontsize=8.4, fontweight="bold", color=TEAL)
    ax2.text(1 + w2 / 2, 0.5, "0.0 GB", ha="center", fontsize=8.4, fontweight="bold", color=TEAL)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(configs, fontsize=8.6)
    ax2.set_ylim(0, 16.5)
    ax2.set_ylabel("Memory Footprint (GB, Apple M3 24GB)")
    ax2.set_title("(B) MPS Memory Forensics: Eliminating Swap Collapse")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig03_posttraining_stages_and_memory")


def fig04_ope_and_continual_diagnostics() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.7))

    # Panel A: Illustrative CRN variance reduction vs independent rollouts (exact paired RNG)
    rng = np.random.default_rng(42)
    ns = [10, 20, 40, 80, 160]
    se_ind, se_crn = [], []
    for n in ns:
        env_noise = rng.normal(0, 800, size=(200, n))
        pi_a = 2200 + env_noise + rng.normal(0, 180, size=(200, n))
        pi_b_crn = 3600 + env_noise + rng.normal(0, 180, size=(200, n))
        pi_b_ind = 3600 + rng.normal(0, 800, size=(200, n)) + rng.normal(0, 180, size=(200, n))
        se_ind.append(np.std((pi_b_ind - pi_a).mean(axis=1)))
        se_crn.append(np.std((pi_b_crn - pi_a).mean(axis=1)))
    ax1.plot(ns, se_ind, "o--", color=CRIMSON, lw=2.0, label="Independent Rollouts SE")
    ax1.plot(ns, se_crn, "s-", color=TEAL, lw=2.3, label="Common Random Numbers (CRN) SE")
    ax1.set_xlabel("Evaluated Episodes per Policy (n)")
    ax1.set_ylabel("Standard Error of Policy Difference (Reward)")
    ax1.set_title("(A) CRN Variance Reduction Across Paired Rollouts (Sim)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel B: Testbed Verification Matrix
    checks = [
        "Core Unit & Math\nSuite (60 Tests)",
        "Task 2A Bug-Fix\nRegressions (9 Tests)",
        "GRPO k3 KL\nZero-Var Guard",
        "Static Lint\n(Ruff Clean)",
    ]
    vals = [100, 100, 100, 100]
    labs = ["60 / 60 PASS", "9 / 9 PASS", "Active KL Verified", "0 Violations"]
    y = np.arange(len(checks))[::-1]
    ax2.barh(y, vals, color=[NAVY, TEAL, SLATE, AMBER], edgecolor=NAVY_DARK, height=0.52)
    for yi, lab in zip(y, labs):
        ax2.text(50, yi, lab, ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
    ax2.set_yticks(y)
    ax2.set_yticklabels(checks, fontsize=8.4)
    ax2.set_xlim(0, 105)
    ax2.set_xlabel("Verification Status (%)")
    ax2.set_title("(B) OpsAgent-RL v1.0 Automated Audit Matrix (69/69)")

    fig.tight_layout(w_pad=2.5)
    save_all(fig, "fig04_ope_and_continual_diagnostics")


def main() -> None:
    setup_style()
    fig01_architecture_pipeline()
    fig02_simulator_headroom_and_reward_audit()
    fig03_posttraining_stages_and_memory()
    fig04_ope_and_continual_diagnostics()


if __name__ == "__main__":
    main()
