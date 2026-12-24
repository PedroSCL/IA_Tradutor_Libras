"""Figuras do relatório."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from .config import CLASSES, FIGURES

BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})


def percent(value):
    return f"{100 * value:.1f}%".replace(".", ",")


def _save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def protocols(metrics):
    e = metrics["experiments"]
    rows = [("Só a cena, sem mãos", e["cena, sem mãos"])]
    if "lstm_v1" in metrics:
        rows.append(("LSTM da v1", metrics["lstm_v1"]))
    rows += [
        ("Extra Trees, dados brutos", e["extra trees, bruto"]),
        ("Extra Trees, normalizado", e["extra trees, normalizado"]),
        ("Modelo final", e[metrics["final_model"]]),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 0.72 * len(rows) + 1.3))
    for i, (_, r) in enumerate(reversed(rows)):
        a, b = r["session_accuracy"], r["random_accuracy"]
        ax.plot([a, b], [i, i], color="#cfcfcf", lw=2, zorder=1)
        ax.scatter(b, i, s=80, color=BLUE, zorder=3, label="Divisão aleatória" if i == 0 else None)
        ax.scatter(a, i, s=80, color=ORANGE, zorder=3, label="Sessão nunca vista" if i == 0 else None)
        ax.annotate(percent(a), (a, i), (-9, 0), textcoords="offset points", ha="right", va="center")
        ax.annotate(percent(b), (b, i), (9, 0), textcoords="offset points", ha="left", va="center")
    ax.set_yticks(range(len(rows)), [name for name, _ in reversed(rows)])
    ax.set_xlim(0, 1.1)
    ax.set_xticks(np.arange(0, 1.01, 0.25), ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0.2)
    ax.set_title("Acurácia por forma de avaliar", loc="left", fontweight="bold", pad=30)
    _save(fig, "protocolos.png")


def confusion(matrix):
    cmap = LinearSegmentedColormap.from_list("azul", ["#ffffff", "#9cc6f5", BLUE, "#123f73"])
    share = matrix / matrix.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.4, 6.4))
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    for (i, j), n in np.ndenumerate(matrix):
        if n:
            ax.text(j, i, n, ha="center", va="center", color="white" if share[i, j] > 0.45 else INK)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xticks(np.arange(-0.5, len(CLASSES)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(CLASSES)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Sinal previsto")
    ax.set_ylabel("Sinal real")
    ax.set_title("Erros do modelo final em sessões nunca vistas", loc="left", fontweight="bold")
    _save(fig, "matriz_confusao.png")


def threshold(metrics):
    rows = [r for r in metrics["threshold_table"] if r["precision"] is not None]
    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    for key, color, label in (("precision", BLUE, "Acerto entre os aceitos"),
                              ("coverage", ORANGE, "Sinais aceitos")):
        ax.plot(t, [r[key] for r in rows], color=color, lw=2, label=label)
    ax.axvline(metrics["threshold"], color=MUTED, lw=1, ls="--")
    ax.annotate(f"corte usado: {metrics['threshold']:.0%}", (metrics["threshold"], 0.04),
                (6, 0), textcoords="offset points", color=MUTED)
    ax.set_ylim(0, 1.04)
    ax.set_yticks(np.arange(0, 1.01, 0.25), ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xticks(np.arange(0.2, 0.96, 0.1), [f"{v:.0%}" for v in np.arange(0.2, 0.96, 0.1)])
    ax.set_xlabel("Confiança mínima exigida")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(length=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, frameon=False, borderaxespad=0.2)
    ax.set_title("Exigir mais confiança reduz os sinais aceitos", loc="left", fontweight="bold", pad=30)
    _save(fig, "confianca.png")


def all_figures(metrics, matrix):
    protocols(metrics)
    confusion(matrix)
    threshold(metrics)
