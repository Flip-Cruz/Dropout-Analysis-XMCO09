"""

Comparações pareadas (mesma semente = mesmo treino e mesmo teste):
  d_r = resposta(método 1) − resposta(método 2) na rodada r
  IC 95% corrigido: variância = (1/J + n_teste/n_treino) · s²_d; Wilcoxon como confirmação.
  Relevância prática: 0,02 (acurácia, AUC, ARI), fixada antes de rodar.
  Comparações múltiplas: p ajustados por Holm (1979) dentro de cada família (mesma pergunta
  e mesma métrica), nas colunas p_t_holm e p_wilcoxon_holm.
  Veredito: "1 melhor" (IC > 0 e média >= 0,02), "1 melhor (< 0,02)", "2 melhor",
            "2 melhor (< 0,02)", "equivalentes" (IC dentro de ±0,02), "inconclusivo".

Uso:  python analise.py [--pasta resultados]
Saídas em resultados/analise/ (CSV normal e *_ptbr.csv com ; e vírgula decimal)
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from experimento import CENTRALIDADES, CRITERIOS, METODOS_REDE

RAZAO_TESTE_TREINO = 0.20 / 0.80
LIMIAR_PRATICO = 0.02
CLASSIFICADORES = ["arvore_decisao", "random_forest", "rede_neural", "regressao_logistica"]
METRICAS_CLASSIF = ["acuracia", "precisao", "recall", "especificidade", "f1", "f1_macro",
                    "auc", "segundos"]
METRICAS_AGRUP = ["ari", "ari_subgrupo", "n_grupos", "n_subgrupos", "W",
                  "frac_arestas_entre_grupos", "modularidade", "menor_grupo_pct",
                  "maior_grupo_pct", "homofilia", "segundos"]

# Histórico das versões: o que mudou e por quê (registrado antes de rodar cada versão)
HISTORICO = [
    ("v1", "12/11", "decisões de 12/11",
     "Rede com limiar W (maior W conexo), Leiden/Louvain/Fast Greedy, protótipos por "
     "centralidade (força, intermediação, autovetor), k-means, HDBSCAN, kNN, RF; rede só "
     "com o treino e alunos novos ligados a ela"),
    ("v2", "15/11", "foco em métodos de rede (Schaeffer, 2007)",
     "Grafo kNN-15; Leiden, Infomap (no lugar do Walktrap) e espectral; granularidade "
     "escolhida por validação no treino; palpite por ganho de modularidade; passeio aleatório"),
    ("v3", "30/11", "consultoria (18/11): W por método, menos arestas entre grupos, "
     "subgrupos, centralidades não correlacionadas, classificadores",
     "Rede transdutiva com limiar W ajustado por método (menos arestas entre grupos, grupos "
     ">= 5%); subgrupos; PageRank, agrupamento local e participação; k-means 2-30 pelo "
     "cotovelo; classificadores A x B"),
    ("v4", "02/12", "critério de 2 grupos, ARI, classificação "
     "rede x tradicional, ROC, dispersão",
     "Dois critérios de W (5% e 2 grupos) e grade 0,60-0,90; ARI contra o desfecho; HDBSCAN "
     "e k-means (k=2) de volta; passeio aleatório na rede de cada partição; métricas da "
     "matriz de confusão e ROC; A x B vira complemento; Infomap com 5 tentativas"),
]

# Mesmo papel em cada versão (nome do método no CSV de cada uma)
MAPA_VERSOES = [
    ("kNN (referência)", "knn", "knn", "knn | referencia", "knn | referencia"),
    ("Random forest (atributos)", "random_forest", None, "random_forest | A", "random_forest | A"),
    ("Regressão logística (atributos)", None, None, "regressao_logistica | A",
     "regressao_logistica | A"),
    ("Leiden, palpite pelo grupo", "leiden", "leiden + afinidade", "leiden | grupo",
     "leiden (5%) | grupo"),
    ("Infomap, palpite pelo grupo", None, "infomap + afinidade", "infomap | grupo",
     "infomap (5%) | grupo"),
    ("Espectral, palpite pelo grupo", None, "espectral + afinidade", "espectral | grupo",
     "espectral (5%) | grupo"),
    ("Leiden, palpite pelo subgrupo", None, None, "leiden | subgrupo", "leiden (5%) | subgrupo"),
    ("k-means, palpite pelo grupo", "kmeans", "kmeans + afinidade", "kmeans | grupo",
     "kmeans (cotovelo) | grupo"),
    ("HDBSCAN, palpite pelo grupo", "hdbscan", "hdbscan + afinidade", None, "hdbscan | grupo"),
    ("Passeio aleatório", None, "passeio_aleatorio", None, "leiden (5%) | passeio"),
    ("Classe majoritária", None, None, "maioria | referencia", "maioria | referencia"),
]
ARQUIVOS_VERSOES = {"v1": "anteriores/resultados_v1_v2/resultados_10.csv",
                    "v2": "anteriores/resultados_v1_v2/resultados_redes.csv",
                    "v3": "anteriores/resultados_v3/resultados.csv"}


# ---------------------------------------------------------------------------
# Estatística
# ---------------------------------------------------------------------------
def ic_corrigido(d, razao=RAZAO_TESTE_TREINO, nivel=0.95):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    J = len(d)
    m = d.mean() if J else np.nan
    if J < 2:
        return m, np.nan, np.nan, np.nan
    ep = np.sqrt((1 / J + razao) * d.var(ddof=1))
    if ep == 0:
        return m, m, m, (1.0 if m == 0 else 0.0)
    t = stats.t.ppf(0.5 + nivel / 2, J - 1)
    return m, m - t * ep, m + t * ep, 2 * stats.t.sf(abs(m / ep), J - 1)


def veredito(m, lo, hi, limiar=LIMIAR_PRATICO):
    if np.isnan(lo):
        return "poucas rodadas"
    if lo > 0:
        return "1 melhor" if m >= limiar else "1 melhor (< 0,02)"
    if hi < 0:
        return "2 melhor" if m <= -limiar else "2 melhor (< 0,02)"
    if lo > -limiar and hi < limiar:
        return "equivalentes"
    return "inconclusivo"


def dispersao(df, chave, metricas):
    """Média, dp, mín, máx (e IC corrigido da média) de cada métrica por grupo."""
    linhas = []
    for k, g in df.groupby(chave, sort=False):
        linha = dict(zip(chave if isinstance(chave, list) else [chave],
                         k if isinstance(k, tuple) else (k,)))
        linha["rodadas"] = g["semente"].nunique()
        for m in metricas:
            if m not in g or g[m].isna().all():
                continue
            v = g[m].astype(float)
            media, lo, hi, _ = ic_corrigido(v)
            linha.update({m: media, m + "_dp": v.std(ddof=1), m + "_min": v.min(),
                          m + "_max": v.max(), m + "_ic_inf": lo, m + "_ic_sup": hi})
        linhas.append(linha)
    return pd.DataFrame(linhas)


def holm(p):
    """Correção de Holm (1979) para comparações múltiplas: p ajustados, na ordem original."""
    p = np.asarray(p, float)
    ok = ~np.isnan(p)
    ajust = np.full(len(p), np.nan)
    if ok.sum() == 0:
        return ajust
    idx = np.flatnonzero(ok)[np.argsort(p[ok])]
    m = len(idx)
    acum = 0.0
    for posto, i in enumerate(idx):
        acum = max(acum, min(1.0, (m - posto) * p[i]))
        ajust[i] = acum
    return ajust


def corrigir_multiplas(comp):
    """Holm dentro de cada família (mesma pergunta e mesma métrica)."""
    if comp.empty:
        return comp
    comp = comp.copy()
    for (_, _), g in comp.groupby(["pergunta", "metrica"]):
        comp.loc[g.index, "p_t_holm"] = holm(g["p_t_corrigido"])
        comp.loc[g.index, "p_wilcoxon_holm"] = holm(g["p_wilcoxon"])
    return comp


def comparar(tabela, pares, metrica):
    """tabela: semente x método. pares: (pergunta, método 1, método 2)."""
    linhas = []
    for pergunta, m1, m2 in pares:
        if m1 not in tabela or m2 not in tabela:
            continue
        d = (tabela[m1] - tabela[m2]).dropna()
        m, lo, hi, p = ic_corrigido(d)
        try:
            w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            w = np.nan
        linhas.append({"pergunta": pergunta, "metodo_1": m1, "metodo_2": m2, "metrica": metrica,
                       "rodadas": len(d), "diferenca_media": m, "ic95_inf": lo, "ic95_sup": hi,
                       "p_t_corrigido": p, "p_wilcoxon": w,
                       "rodadas_1_vence": int((d > 0).sum()), "veredito": veredito(m, lo, hi)})
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Planejamentos
# ---------------------------------------------------------------------------
def particoes_rede():
    return [f"{m} ({c})" for m in METODOS_REDE for c in CRITERIOS]


def planejamento1(ag):
    rede = ag[ag["criterio"] != "-"].copy()
    tab = dispersao(rede, ["particao", "metodo", "criterio"],
                    ["W", "n_grupos", "n_subgrupos", "frac_arestas_entre_grupos",
                     "menor_grupo_pct", "maior_grupo_pct", "modularidade", "segundos"])
    tab["W_mais_frequente"] = tab["particao"].map(
        rede.groupby("particao")["W"].agg(lambda s: s.mode().iloc[0]))
    tab["pct_W_admissivel"] = tab["particao"].map(rede.groupby("particao")["W_admissivel"].mean())
    return tab


def planejamento2(ag):
    tab = dispersao(ag, ["particao", "metodo", "criterio"], METRICAS_AGRUP + ["ruido_pct"])
    t = ag.pivot_table(index="semente", columns="particao", values="ari")
    pares = []
    for p in particoes_rede():
        for trad in ["kmeans (cotovelo)", "kmeans (k=2)", "hdbscan"]:
            pares.append(("ARI: rede − tradicional", p, trad))
    for m in METODOS_REDE:
        pares.append(("ARI: critério 2 grupos − 5%", f"{m} (2 grupos)", f"{m} (5%)"))
    return tab, corrigir_multiplas(comparar(t, pares, "ari"))


def planejamento3(res):
    tab = dispersao(res, ["metodo", "familia", "particao", "regra"], METRICAS_CLASSIF)
    pares = []
    regras = ["grupo", "subgrupo", "passeio"] + [f"rep. {c}" for c in CENTRALIDADES]
    for p in particoes_rede():
        for r in regras:
            for c in CLASSIFICADORES:
                pares.append(("Rede − classificador tradicional", f"{p} | {r}", f"{c} | A"))
    for m in METODOS_REDE:
        for r in regras:
            pares.append(("Critério 2 grupos − 5%", f"{m} (2 grupos) | {r}", f"{m} (5%) | {r}"))
    for p in particoes_rede():
        for trad in ["kmeans (cotovelo) | grupo", "kmeans (k=2) | grupo", "hdbscan | grupo"]:
            pares.append(("Rede (grupo) − agrupamento tradicional (grupo)", f"{p} | grupo", trad))
    for c in CLASSIFICADORES:
        pares.append(("Classificador − kNN", f"{c} | A", "knn | referencia"))
        for m in METODOS_REDE + ["kmeans"]:
            for v in ["estrutural", "com rotulo"]:
                pares.append(("Complemento: B − A", f"{c} | B {m} {v}", f"{c} | A"))
    comps = [comparar(res.pivot_table(index="semente", columns="metodo", values=met), pares, met)
             for met in ["acuracia", "auc", "f1"]]
    return tab, corrigir_multiplas(pd.concat(comps, ignore_index=True))


def roc_media(roc):
    return (roc.groupby(["metodo", "fpr"])["tpr"]
            .agg(tpr="mean", tpr_dp="std", tpr_min="min", tpr_max="max").reset_index())


def resumo_importancia(imp):
    return (imp.groupby(["particao", "variante", "tipo", "medida"])["queda_acuracia"]
            .agg(queda_media="mean", queda_dp="std", queda_min="min", queda_max="max",
                 rodadas="count").reset_index()
            .sort_values(["particao", "queda_media"], ascending=[True, False]))


# ---------------------------------------------------------------------------
# Versões
# ---------------------------------------------------------------------------
def comparar_versoes(res_v4, base="."):
    """Acurácia do mesmo papel em cada versão, nas sementes em comum."""
    tabelas = {"v4": res_v4.pivot_table(index="semente", columns="metodo", values="acuracia")}
    for v, arq in ARQUIVOS_VERSOES.items():
        caminho = os.path.join(base, arq)
        if os.path.exists(caminho):
            tabelas[v] = pd.read_csv(caminho).pivot_table(index="semente", columns="metodo",
                                                          values="acuracia")
    versoes = ["v1", "v2", "v3", "v4"]
    # só as sementes presentes em todas as versões disponíveis (v1-v3 têm 10 rodadas)
    comuns = set.intersection(*[set(t.index) for t in tabelas.values()])
    tabelas = {v: t.loc[sorted(comuns)] for v, t in tabelas.items()}
    linhas, pares = [], []
    for papel, *nomes in MAPA_VERSOES:
        serie = {}
        for v, nome in zip(versoes, nomes):
            if nome and v in tabelas and nome in tabelas[v]:
                s = tabelas[v][nome].dropna()
                serie[v] = s
                linhas.append({"papel": papel, "versao": v, "metodo": nome, "rodadas": len(s),
                               "acuracia": s.mean(), "acuracia_dp": s.std(ddof=1),
                               "acuracia_min": s.min(), "acuracia_max": s.max()})
        presentes = [v for v in versoes if v in serie]
        for a, b in zip(presentes[:-1], presentes[1:]):
            comum = serie[a].index.intersection(serie[b].index)
            d = serie[b][comum] - serie[a][comum]
            m, lo, hi, p = ic_corrigido(d)
            v = veredito(m, lo, hi)
            v = {"1": b, "2": a}[v[0]] + v[1:] if v[0] in "12" else v
            pares.append({"papel": papel, "de": a, "para": b, "rodadas": len(d),
                          "diferenca_media": m, "ic95_inf": lo, "ic95_sup": hi, "veredito": v})
    return pd.DataFrame(linhas), pd.DataFrame(pares)


# ---------------------------------------------------------------------------
def salvar(df, pasta, nome):
    df.to_csv(os.path.join(pasta, nome + ".csv"), index=False)
    df.to_csv(os.path.join(pasta, nome + "_ptbr.csv"), index=False, sep=";", decimal=",",
              encoding="utf-8-sig")


def carregar(pasta):
    saida = {}
    for nome in ["resultados", "agrupamentos", "curva_W", "roc", "importancia", "cotovelo"]:
        arq = os.path.join(pasta, nome + ".csv")
        saida[nome] = pd.read_csv(arq) if os.path.exists(arq) else pd.DataFrame()
    return saida


def analisar(pasta="resultados", base="."):
    d = carregar(pasta)
    out = {"historico_versoes": pd.DataFrame(HISTORICO, columns=["versao", "data", "motivo",
                                                                 "o_que_mudou"])}
    out["planejamento1_rede"] = planejamento1(d["agrupamentos"])
    out["planejamento2_agrupamentos"], out["planejamento2_comparacoes"] = planejamento2(
        d["agrupamentos"])
    out["planejamento3_classificacao"], out["planejamento3_comparacoes"] = planejamento3(
        d["resultados"])
    out["roc_media"] = roc_media(d["roc"])
    if len(d["importancia"]):
        out["importancia_resumo"] = resumo_importancia(d["importancia"])
    out["versoes_acuracia"], out["versoes_comparacoes"] = comparar_versoes(d["resultados"], base)
    return d, out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pasta", default="resultados")
    a = p.parse_args()
    d, out = analisar(a.pasta)
    saida = os.path.join(a.pasta, "analise")
    os.makedirs(saida, exist_ok=True)
    for nome, df in out.items():
        salvar(df, saida, nome)
    for nome, df in d.items():      # tabelas brutas no formato do Power BI
        if len(df):
            df.to_csv(os.path.join(saida, nome + "_ptbr.csv"), index=False, sep=";",
                      decimal=",", encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    r = d["resultados"]
    print(f"{r['semente'].nunique()} rodadas\n")
    c3 = out["planejamento3_classificacao"]
    print(c3[["metodo", "acuracia", "acuracia_dp", "acuracia_min", "acuracia_max", "auc",
              "recall", "especificidade", "segundos"]].round(3).to_string(index=False))
    print()
    print(out["planejamento2_agrupamentos"][["particao", "ari", "ari_dp", "ari_min", "ari_max",
                                              "n_grupos", "W", "segundos"]].round(3).to_string(index=False))
    comp = out["planejamento3_comparacoes"]
    print("\nVereditos (acurácia):")
    print(comp[comp.metrica == "acuracia"].groupby(["pergunta", "veredito"]).size()
          .unstack(fill_value=0).to_string())
    print("\nVersões:")
    print(out["versoes_comparacoes"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
