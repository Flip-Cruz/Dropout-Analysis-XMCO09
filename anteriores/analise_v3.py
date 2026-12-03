"""
Análise dos resultados do experimento v3 (pasta resultados/)

Comparações pareadas (mesma semente = mesmo treino e mesmo teste nos dois métodos):
  diferença d_r = acurácia(método 1) − acurácia(método 2) em cada rodada r
  IC 95% com a correção de Nadeau & Bengio (2003) para treinos que se sobrepõem:
      variância corrigida = (1/J + n_teste/n_treino) · s²_d
  Wilcoxon pareado como confirmação (não depende de normalidade).
  Relevância prática: diferença de 0,02 de acurácia (fixada antes de rodar).

Veredito de cada comparação:
  "1 melhor"            IC inteiro acima de 0 e média >= 0,02
  "1 melhor (< 0,02)"   IC inteiro acima de 0, mas média < 0,02
  "2 melhor" / "2 melhor (< 0,02)"   simétrico
  "equivalentes"        IC inteiro dentro de (−0,02; +0,02)
  "inconclusivo"        nenhum dos casos acima

Uso:  python analise.py [--pasta resultados]
Saídas em resultados/analise/ (CSV normal e *_ptbr.csv com ; e vírgula decimal, para o Power BI)
"""
import os, sys  # versão arquivada: rode a partir da pasta principal (python anteriores/<script>.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from experimento_v3 import AGRUPAMENTOS, CENTRALIDADES

RAZAO_TESTE_TREINO = 0.20 / 0.80
LIMIAR_PRATICO = 0.02
METRICAS = ["acuracia", "f1_macro", "recall_evadidos", "precisao_evadidos",
            "formados_marcados_pct"]
CLASSIFICADORES = ["arvore_decisao", "random_forest", "rede_neural", "regressao_logistica"]


def ic_corrigido(d, razao=RAZAO_TESTE_TREINO, nivel=0.95):
    d = np.asarray(d, float)
    J = len(d)
    m = d.mean()
    if J < 2:
        return m, np.nan, np.nan, np.nan
    ep = np.sqrt((1 / J + razao) * d.var(ddof=1))
    if ep == 0:
        return m, m, m, (1.0 if m == 0 else 0.0)
    t = stats.t.ppf(0.5 + nivel / 2, J - 1)
    p = 2 * stats.t.sf(abs(m / ep), J - 1)
    return m, m - t * ep, m + t * ep, p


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


def resumo_metodos(res):
    chave = ["metodo", "familia", "agrupamento", "regra", "classificador"]
    linhas = []
    for k, g in res.groupby(chave, sort=False):
        m, lo, hi, _ = ic_corrigido(g["acuracia"])
        linha = dict(zip(chave, k))
        linha.update({"rodadas": len(g), "acuracia_ic_inf": lo, "acuracia_ic_sup": hi})
        for met in METRICAS:
            linha[met] = g[met].mean()
            linha[met + "_dp"] = g[met].std(ddof=1)
        linha["segundos"] = g["segundos"].mean()
        linhas.append(linha)
    return pd.DataFrame(linhas).sort_values("acuracia", ascending=False)


def pares_planejados(metodos):
    """Lista (pergunta, método 1, método 2), definida antes de olhar os números."""
    pares = []
    for c in CLASSIFICADORES:
        for a in AGRUPAMENTOS:
            for v in ["estrutural", "com rotulo"]:
                pares.append(("H4 rede acrescenta informação (B − A)",
                              f"{c} | B {a} {v}", f"{c} | A"))
    for a in ["leiden", "infomap", "espectral"]:
        for nivel in ["grupo", "subgrupo"]:
            pares.append(("H2 comunidade − k-means", f"{a} | {nivel}", f"kmeans | {nivel}"))
    for a in AGRUPAMENTOS:
        pares.append(("Subgrupo − grupo", f"{a} | subgrupo", f"{a} | grupo"))
        for c in CENTRALIDADES:
            pares.append(("H3 representante central − grupo", f"{a} | rep. {c}", f"{a} | grupo"))
    for c in CLASSIFICADORES:
        pares.append(("Classificador A − kNN", f"{c} | A", "knn | referencia"))
    pares.append(("kNN − maioria", "knn | referencia", "maioria | referencia"))
    return [p for p in pares if p[1] in metodos and p[2] in metodos]


def comparacoes(res, metrica="acuracia"):
    tab = res.pivot_table(index="semente", columns="metodo", values=metrica)
    linhas = []
    for pergunta, m1, m2 in pares_planejados(set(tab.columns)):
        d = (tab[m1] - tab[m2]).dropna()
        m, lo, hi, p = ic_corrigido(d)
        try:
            w = stats.wilcoxon(d).pvalue if np.any(d != 0) else 1.0
        except ValueError:
            w = np.nan
        linhas.append({"pergunta": pergunta, "metodo_1": m1, "metodo_2": m2,
                       "metrica": metrica, "rodadas": len(d), "diferenca_media": m,
                       "ic95_inf": lo, "ic95_sup": hi, "p_t_corrigido": p,
                       "p_wilcoxon": w, "rodadas_1_vence": int((d > 0).sum()),
                       "veredito": veredito(m, lo, hi)})
    return pd.DataFrame(linhas)


def resumo_particoes(part):
    num = ["W", "k", "n_grupos", "n_subgrupos", "frac_arestas_entre_grupos",
           "frac_arestas_entre_subgrupos", "modularidade", "grau_medio", "maior_componente",
           "menor_grupo_pct", "taxa_evasao_min_grupo", "taxa_evasao_max_grupo",
           "corr_max_centralidades", "homofilia", "homofilia_acaso", "homofilia_z",
           "assortatividade_desfecho", "segundos_agrupamento", "segundos_centralidades"]
    r = part.groupby("agrupamento", sort=False)[num].mean()
    r["W_mais_frequente"] = part.groupby("agrupamento")["W"].agg(lambda s: s.mode().iloc[0])
    r["pct_W_admissivel"] = part.groupby("agrupamento")["W_admissivel"].mean()
    r["rodadas"] = part.groupby("agrupamento").size()
    return r.reset_index()


def resumo_curva(curva):
    return (curva.groupby(["agrupamento", "W"], sort=False)
            .agg(arestas=("arestas", "mean"), maior_componente=("maior_componente", "mean"),
                 grupos_grandes=("grupos_grandes", "mean"), cobertura=("cobertura", "mean"),
                 frac_arestas_entre_grupos=("frac_arestas_entre_grupos", "mean"),
                 pct_admissivel=("admissivel", "mean"), pct_escolhido=("escolhido", "mean"))
            .reset_index())


def resumo_importancia(imp):
    r = (imp.groupby(["agrupamento", "variante", "tipo", "medida"])["queda_acuracia"]
         .agg(["mean", "std", "count"]).reset_index()
         .rename(columns={"mean": "queda_media", "std": "queda_dp", "count": "rodadas"}))
    return r.sort_values(["agrupamento", "queda_media"], ascending=[True, False])


def salvar(df, pasta, nome):
    df.to_csv(os.path.join(pasta, nome + ".csv"), index=False)
    df.to_csv(os.path.join(pasta, nome + "_ptbr.csv"), index=False, sep=";", decimal=",",
              encoding="utf-8-sig")


def carregar(pasta):
    ler = lambda n: pd.read_csv(os.path.join(pasta, n)) if os.path.exists(
        os.path.join(pasta, n)) else pd.DataFrame()
    return (ler("resultados.csv"), ler("particoes.csv"), ler("curva_W.csv"),
            ler("importancia.csv"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pasta", default="anteriores/resultados_v3")
    a = p.parse_args()
    res, part, curva, imp = carregar(a.pasta)
    saida = os.path.join(a.pasta, "analise")
    os.makedirs(saida, exist_ok=True)

    resumo = resumo_metodos(res)
    comp = pd.concat([comparacoes(res, "acuracia"), comparacoes(res, "f1_macro")])
    salvar(resumo, saida, "resumo_metodos")
    salvar(comp, saida, "comparacoes_pareadas")
    salvar(resumo_particoes(part), saida, "resumo_particoes")
    salvar(resumo_curva(curva), saida, "resumo_curva_W")
    if len(imp):
        salvar(resumo_importancia(imp), saida, "resumo_importancia")
    for nome, df in [("resultados", res), ("particoes", part), ("curva_W", curva),
                     ("importancia", imp)]:
        if len(df):
            df.to_csv(os.path.join(saida, nome + "_ptbr.csv"), index=False, sep=";",
                      decimal=",", encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print(f"{res['semente'].nunique()} rodadas\n")
    print(resumo[["metodo", "acuracia", "acuracia_ic_inf", "acuracia_ic_sup", "f1_macro",
                  "recall_evadidos", "segundos"]].round(3).to_string(index=False))
    c = comp[comp.metrica == "acuracia"]
    print("\nVereditos (acurácia):")
    print(c.groupby(["pergunta", "veredito"]).size().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
