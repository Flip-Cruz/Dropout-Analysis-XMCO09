"""Figuras da Seção 4 (PDF) a partir de resultados_lab/. Rodar da pasta do projeto:
   python figuras_artigo.py --pasta resultados_lab --saida ../artigo/figs"""
import argparse, os, sys
import numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analise as AN, experimento as E

mpl.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.5})
VIRG = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
COR = {"leiden": "#2a6fdb", "infomap": "#e07a1f", "espectral": "#2e9e6b", "kmeans": "#8a5cc2",
       "hdbscan": "#b8476b", "trad": "#555555", "ref": "#9a9a9a"}
NOME = {"arvore_decisao": "árvore de decisão", "random_forest": "random forest", "rede_neural": "rede neural",
        "regressao_logistica": "regressão logística", "agrupamento_local": "agrup. local",
        "participacao": "participação", "pagerank": "PageRank"}

def cor_de(m):
    for k in ["leiden", "infomap", "espectral", "kmeans", "hdbscan"]:
        if m.startswith(k): return COR[k]
    return COR["ref"] if m.startswith(("knn", "maioria")) else COR["trad"]

def legivel(m):
    m = m.replace(" | A", "").replace("knn | referencia", "kNN (k=15)").replace("maioria | referencia", "classe majoritária")
    m = m.replace("rep. ", "representante ")
    for k, v in NOME.items(): m = m.replace(k, v)
    return m.replace(" | ", ": ")

def salvar(fig, saida, nome):
    fig.savefig(os.path.join(saida, nome), bbox_inches="tight"); plt.close(fig); print("ok", nome)

def main():
    p = argparse.ArgumentParser(); p.add_argument("--pasta", default="resultados_lab"); p.add_argument("--saida", default="figs")
    a = p.parse_args(); os.makedirs(a.saida, exist_ok=True)
    d, out = AN.analisar(a.pasta)
    res, ag, curva = d["resultados"], d["agrupamentos"], d["curva_W"]

    # 1. curva de W (rodada 1)
    c1 = curva[curva.rep == curva.rep.min()]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
    for ax, crit in zip(axs, E.CRITERIOS):
        for nome in E.METODOS_REDE:
            dd = c1[(c1.metodo == nome) & (c1.criterio == crit)]
            ax.plot(dd.W, dd.frac_arestas_entre_grupos, color=COR[nome], lw=1.2, label=nome)
            for sub, kw in [(dd[dd.admissivel], dict(color=COR[nome])), (dd[~dd.admissivel], dict(facecolor="white", edgecolor=COR[nome]))]:
                ax.scatter(sub.W, sub.frac_arestas_entre_grupos, s=12, zorder=3, lw=0.8, **kw)
            e = dd[dd.escolhido]
            ax.scatter(e.W, e.frac_arestas_entre_grupos, marker="*", s=110, color=COR[nome], edgecolor="black", lw=0.4, zorder=4)
        ax.set_title(f"critério {crit}"); ax.set_xlabel("limiar $W$")
        ax.xaxis.set_major_formatter(VIRG); ax.yaxis.set_major_formatter(VIRG)
    axs[0].set_ylabel("fração de arestas entre grupos")
    hs, ls = axs[0].get_legend_handles_labels()
    fig.legend(hs[:3], ls[:3], frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    salvar(fig, a.saida, "fig_curva_w.pdf")

    # 2. boxplot do ARI
    p2 = out["planejamento2_agrupamentos"].sort_values("ari", ascending=False)
    ordem = p2.particao.tolist()
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    bp = ax.boxplot([ag.loc[ag.particao == q, "ari"].values for q in ordem], orientation="horizontal", widths=0.6, patch_artist=True,
                    medianprops={"color": "black", "lw": 0.8}, flierprops={"markersize": 2}, boxprops={"lw": 0.6},
                    whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
    for b, q in zip(bp["boxes"], ordem): b.set_facecolor(cor_de(q)); b.set_alpha(0.6)
    ax.set_yticks(range(1, len(ordem) + 1)); ax.set_yticklabels(ordem); ax.invert_yaxis()
    ax.axvline(0, color="gray", lw=0.6); ax.set_xlabel("ARI (partição × desfecho real)"); ax.xaxis.set_major_formatter(VIRG)
    salvar(fig, a.saida, "fig_ari.pdf")

    # 3. ROC
    p3 = out["planejamento3_classificacao"]; roc = out["roc_media"]
    pr = p3[p3.familia == "rede"].copy()
    pr["tipo"] = pr.regra.str.replace(r"rep\..*", "representante", regex=True)
    rede = pr.sort_values("auc", ascending=False).drop_duplicates("tipo").metodo.tolist()
    trad = [f"{c} | A" for c in AN.CLASSIFICADORES] + ["knn | referencia"]
    auc = p3.set_index("metodo")["auc"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=True)
    estilos = ["-", "--", ":", "-."]
    for ax, grupo, tit in [(axs[0], rede, "melhor método de rede de cada regra"), (axs[1], trad, "classificadores tradicionais e kNN")]:
        for i, m in enumerate(grupo):
            r = roc[roc.metodo == m]
            cor = cor_de(m) if ax is axs[0] else plt.cm.Greys(0.45 + 0.11 * i)
            ax.plot(r.fpr, r.tpr, color=cor, lw=1.1, ls=estilos[i % 4], label=f"{legivel(m)} (AUC {auc[m]:.3f})".replace(".", ","))
            ax.fill_between(r.fpr, r.tpr_min, r.tpr_max, color=cor, alpha=0.08, lw=0)
        ax.plot([0, 1], [0, 1], color="gray", lw=0.6, ls=":"); ax.set_title(tit); ax.set_xlabel("1 − especificidade")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
        ax.xaxis.set_major_formatter(VIRG); ax.yaxis.set_major_formatter(VIRG)
    axs[0].set_ylabel("sensibilidade (recall)")
    salvar(fig, a.saida, "fig_roc.pdf")

    # 4. acurácia (melhor de cada regra + tradicionais + agrupamentos + referências)
    sel = rede + ["kmeans (k=2) | grupo", "kmeans (cotovelo) | grupo", "hdbscan | grupo"] + trad + ["maioria | referencia"]
    sel = p3.set_index("metodo").loc[sel].sort_values("acuracia", ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(3.4, 3.0))
    bp = ax.boxplot([res.loc[res.metodo == m, "acuracia"].values for m in sel], orientation="horizontal", widths=0.6, patch_artist=True,
                    medianprops={"color": "black", "lw": 0.8}, flierprops={"markersize": 2}, boxprops={"lw": 0.6},
                    whiskerprops={"lw": 0.6}, capprops={"lw": 0.6})
    for b, m in zip(bp["boxes"], sel): b.set_facecolor(cor_de(m)); b.set_alpha(0.6)
    ax.set_yticks(range(1, len(sel) + 1)); ax.set_yticklabels([legivel(m) for m in sel]); ax.invert_yaxis()
    ax.set_xlabel("acurácia no teste"); ax.xaxis.set_major_formatter(VIRG)
    salvar(fig, a.saida, "fig_acuracia.pdf")

    # 5. complemento B − A
    c3 = out["planejamento3_comparacoes"]
    h = c3[(c3.pergunta == "Complemento: B − A") & (c3.metrica == "acuracia")].copy()
    h["agrup"] = h.metodo_1.str.extract(r"B (\w+) ")[0]
    h["var"] = np.where(h.metodo_1.str.endswith("com rotulo"), "com rótulo", "estrutural")
    h["clf"] = h.metodo_2.str.replace(" | A", "", regex=False)
    h = h.sort_values(["clf", "var", "agrup"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.4, 4.2))
    ax.axvspan(-AN.LIMIAR_PRATICO, AN.LIMIAR_PRATICO, color="0.92", zorder=0, lw=0); ax.axvline(0, color="gray", lw=0.6)
    for i, r in h.iterrows():
        ax.plot([r.ic95_inf, r.ic95_sup], [i, i], color=COR[r.agrup], lw=1.1)
        ax.scatter(r.diferenca_media, i, s=12, zorder=3, lw=0.8, color=COR[r.agrup] if r["var"] == "com rótulo" else "white", edgecolor=COR[r.agrup])
    ax.set_yticks(range(len(h))); ax.set_yticklabels([f"{NOME[r.clf]} · {r['var']} · {r.agrup}" for _, r in h.iterrows()], fontsize=5.5)
    ax.invert_yaxis(); ax.set_xlabel("diferença de acurácia (B − A)"); ax.xaxis.set_major_formatter(VIRG)
    salvar(fig, a.saida, "fig_complemento.pdf")

    # 6. versões (sementes em comum)
    va = out["versoes_acuracia"]
    papeis = [q for q in va.papel.unique() if va[va.papel == q].versao.nunique() > 1]
    fig, ax = plt.subplots(figsize=(3.4, 0.27 * len(papeis) + 0.6))
    for i, q in enumerate(papeis):
        dd = va[va.papel == q].sort_values("versao")
        ax.plot(dd.acuracia, [i] * len(dd), color="0.8", lw=0.8, zorder=1)
        for r in dd.itertuples():
            ax.scatter(r.acuracia, i, s=18, color=plt.cm.viridis(int(r.versao[1]) / 4 - 0.25), zorder=2, label=r.versao)
    hs, ls = ax.get_legend_handles_labels(); u = dict(zip(ls, hs))
    ax.legend([u[k] for k in sorted(u)], sorted(u), frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    ax.set_yticks(range(len(papeis))); ax.set_yticklabels(papeis, fontsize=6); ax.invert_yaxis()
    ax.set_xlabel("acurácia média (10 sementes em comum)"); ax.xaxis.set_major_formatter(VIRG)
    salvar(fig, a.saida, "fig_versoes.pdf")

if __name__ == "__main__":
    main()
