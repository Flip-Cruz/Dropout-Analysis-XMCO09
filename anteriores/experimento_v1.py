"""
Experimento comparativo — artigo final XMCO09

Para cada uma das 100 sementes de seeds.txt:
  1. divide 80/20 dentro de cada classe (Dropout x Graduate)
  2. discretiza (cortes aprendidos só no treino) e calcula a similaridade M3
  3. escolhe W = maior valor da grade 0,00..0,90 (passo 0,05) que deixa a rede de treino conexa
  4. constrói a rede de treino (aresta se S >= W, peso = S)
  5. roda todos os métodos com A MESMA semente e prevê os alunos de teste
  6. grava uma linha por (semente, método) em resultados.csv

Métodos (família):
  comunidade      leiden, louvain, fastgreedy
  centralidade    forca, intermediacao, autovetor  (protótipos dentro das comunidades do Leiden)
  vizinhanca      vizinhanca_rede  (voto ponderado dos vizinhos na rede)
  ml_nao_superv   kmeans, hdbscan
  ml_superv       knn  (k = 15, similaridade M3)
  regua           random_forest

Regra comum de atribuição para TODA partição (comunidades, k-means, HDBSCAN):
  o aluno de teste vai para o grupo com o maior peso médio das arestas S >= W
  que ele teria com os alunos de treino daquele grupo (soma / tamanho do grupo,
  para não favorecer grupos grandes); cada grupo é rotulado pela
  classe majoritária dos seus alunos de treino. Assim, entre esses métodos só muda a partição.
  Aluno de teste sem nenhuma aresta: vai para o grupo do aluno de treino mais parecido
  (e é contado em `isolados_teste`).

Uso:
  python experimento.py                      # 100 sementes, 1 processo
  python experimento.py --n-rep 5            # teste rápido
  python experimento.py --processos 4        # paralelo
  python experimento.py --W-fixo 0.75        # W fixo em vez de recalcular por semente
O script retoma de onde parou: sementes já gravadas em resultados.csv são puladas.
"""
import os, sys  # versão arquivada: rode a partir da pasta principal (python anteriores/<script>.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


import argparse
import os
import random
import time
from multiprocessing import Pool

import igraph as ig
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, silhouette_score

from preparar_dados import (ATRIBUTOS, NOMINAIS, Discretizador, carregar_base,
                            dividir_estratificado, similaridade_m3)

PASSO_W, W_MAX = 0.05, 0.90
K_VIZINHOS = 15
N_PROTOTIPOS = 10
FRAC_MIN_GRUPO = 0.05          # HDBSCAN: menor cluster = 5% do treino
K_KMEANS = range(2, 7)         # k escolhido por silhueta no treino
FAMILIA = {
    "leiden": "comunidade", "louvain": "comunidade", "fastgreedy": "comunidade",
    "forca": "centralidade", "intermediacao": "centralidade", "autovetor": "centralidade",
    "vizinhanca_rede": "vizinhanca", "kmeans": "ml_nao_superv", "hdbscan": "ml_nao_superv",
    "knn": "ml_superv", "random_forest": "regua",
}


# ---------------------------------------------------------------------------
# Rede
# ---------------------------------------------------------------------------
def escolher_W(S):
    """Maior W da grade (passo 0,05) com a rede de treino conexa.

    O limiar de conectividade exato é 1 - (maior aresta da árvore geradora mínima
    da matriz de distâncias 1 - S); depois arredonda para baixo na grade.
    """
    D = np.maximum(1.0 - S.astype(np.float64), 1e-9)   # 0 seria lido como "sem aresta"
    np.fill_diagonal(D, 0.0)
    w_conexo = 1.0 - minimum_spanning_tree(D).data.max()
    W = np.floor(w_conexo / PASSO_W + 1e-9) * PASSO_W
    return round(float(min(W, W_MAX)), 2), float(w_conexo)


def construir_rede(S, W):
    """Rede não direcionada e ponderada: aresta (i, j) se S[i, j] >= W, peso = S[i, j]."""
    i, j = np.triu_indices(S.shape[0], k=1)
    manter = S[i, j] >= W
    g = ig.Graph(n=S.shape[0], edges=np.column_stack([i[manter], j[manter]]).tolist())
    g.es["weight"] = S[i[manter], j[manter]].astype(float).tolist()
    return g


def detectar_comunidades(g, algoritmo, semente):
    random.seed(semente)                 # igraph usa o gerador do módulo random
    if algoritmo == "leiden":
        part = g.community_leiden(objective_function="modularity", weights="weight",
                                  n_iterations=-1)
    elif algoritmo == "louvain":
        part = g.community_multilevel(weights="weight")
    elif algoritmo == "fastgreedy":
        part = g.community_fastgreedy(weights="weight").as_clustering()
    else:
        raise ValueError(algoritmo)
    return np.array(part.membership), part.modularity


# ---------------------------------------------------------------------------
# Atribuição do aluno de teste
# ---------------------------------------------------------------------------
def rotular_grupos(rotulos_grupo, y_treino):
    """Classe majoritária (1 = evadiu) de cada grupo; -1 (ruído) é ignorado."""
    return {c: int(y_treino[rotulos_grupo == c].mean() > 0.5)
            for c in np.unique(rotulos_grupo) if c >= 0}


def atribuir_por_arestas(S_te_tr, W, rotulos_grupo):
    """Grupo de cada aluno de teste = maior peso MÉDIO das arestas S >= W com o grupo.

    Soma de pesos dividida pelo tamanho do grupo: a soma pura favoreceria sempre
    os grupos grandes, só por terem mais membros.
    """
    grupos = np.array(sorted(c for c in np.unique(rotulos_grupo) if c >= 0))
    pertence = (rotulos_grupo[:, None] == grupos[None, :]).astype(np.float32)
    pesos = np.where(S_te_tr >= W, S_te_tr, 0.0).astype(np.float32)
    afinidade = (pesos @ pertence) / pertence.sum(axis=0)
    escolhido = grupos[afinidade.argmax(axis=1)]
    isolado = pesos.sum(axis=1) == 0
    if isolado.any():                    # sem nenhuma aresta: aluno de treino mais parecido
        S_valido = np.where(rotulos_grupo[None, :] >= 0, S_te_tr, -1.0)
        escolhido[isolado] = rotulos_grupo[S_valido[isolado].argmax(axis=1)]
    return escolhido, int(isolado.sum())


def prever_por_particao(S_te_tr, W, rotulos_grupo, y_treino):
    rotulo = rotular_grupos(rotulos_grupo, y_treino)
    if not rotulo:                       # nenhum grupo encontrado (ex.: HDBSCAN só com ruído)
        return np.full(S_te_tr.shape[0], int(y_treino.mean() > 0.5)), S_te_tr.shape[0]
    grupo, n_isolados = atribuir_por_arestas(S_te_tr, W, rotulos_grupo)
    return np.array([rotulo[c] for c in grupo]), n_isolados


def centralidade_na_comunidade(g, membros, medida):
    """Centralidade de cada nó calculada dentro do subgrafo da sua comunidade."""
    sub = g.subgraph(membros)
    if sub.ecount() == 0:
        return np.zeros(len(membros))
    if medida == "forca":
        return np.array(sub.strength(weights="weight"))
    if medida == "intermediacao":
        comprimento = [1.0 - w + 1e-6 for w in sub.es["weight"]]   # mais parecido = mais perto
        return np.array(sub.betweenness(weights=comprimento))
    if medida == "autovetor":
        return np.array(sub.eigenvector_centrality(weights="weight", scale=True))
    raise ValueError(medida)


def prever_por_prototipos(g, comunidades, medida, S_te_tr, y_treino):
    """Os N nós mais centrais de cada comunidade são seus protótipos; o aluno de teste
    vai para a comunidade cujos protótipos têm, em média, maior similaridade com ele."""
    rotulo = rotular_grupos(comunidades, y_treino)
    grupos = sorted(rotulo)
    afinidade = np.zeros((S_te_tr.shape[0], len(grupos)), dtype=np.float32)
    for k, c in enumerate(grupos):
        membros = np.flatnonzero(comunidades == c)
        cent = centralidade_na_comunidade(g, membros.tolist(), medida)
        prototipos = membros[np.argsort(-cent)[:N_PROTOTIPOS]]
        afinidade[:, k] = S_te_tr[:, prototipos].mean(axis=1)
    escolhido = np.array(grupos)[afinidade.argmax(axis=1)]
    return np.array([rotulo[c] for c in escolhido])


# ---------------------------------------------------------------------------
# Métodos de comparação (ML)
# ---------------------------------------------------------------------------
def matriz_kmeans(A, disc):
    """Ordinais em [0, 1] (código / (k - 1)) e nominais em one-hot: espaço próximo do M3."""
    nominal, escala = disc.eh_nominal(), disc.escala()
    partes = []
    for k in range(A.shape[1]):
        if nominal[k]:
            partes.append(np.eye(disc.niveis[ATRIBUTOS[k]])[A[:, k]] / np.sqrt(2))
        else:
            partes.append((A[:, k] / escala[k])[:, None])
    return np.hstack(partes)


def rodar_kmeans(X_tr, semente):
    gerador = np.random.default_rng(semente)
    amostra = gerador.choice(len(X_tr), min(1500, len(X_tr)), replace=False)
    melhor = None
    for k in K_KMEANS:
        km = KMeans(n_clusters=k, n_init=10, random_state=semente).fit(X_tr)
        sil = silhouette_score(X_tr[amostra], km.labels_[amostra])
        if melhor is None or sil > melhor[0]:
            melhor = (sil, km)
    return melhor[1].labels_


def rodar_hdbscan(S_tr):
    D = np.clip(1.0 - S_tr.astype(np.float64), 0.0, None)
    np.fill_diagonal(D, 0.0)
    tamanho = max(5, int(FRAC_MIN_GRUPO * len(D)))
    # min_samples baixo: o padrão (= min_cluster_size) marca quase todos como ruído
    return HDBSCAN(min_cluster_size=tamanho, min_samples=5, metric="precomputed",
                   copy=True).fit(D).labels_


def prever_knn(S_te_tr, y_treino):
    vizinhos = np.argpartition(-S_te_tr, K_VIZINHOS, axis=1)[:, :K_VIZINHOS]
    return (y_treino[vizinhos].mean(axis=1) > 0.5).astype(int)


def prever_vizinhanca_rede(S_te_tr, W, y_treino):
    pesos = np.where(S_te_tr >= W, S_te_tr, 0.0)
    total = pesos.sum(axis=1)
    pred = (pesos @ y_treino) / np.where(total > 0, total, 1) > 0.5
    isolado = total == 0
    pred[isolado] = y_treino[S_te_tr[isolado].argmax(axis=1)] == 1
    return pred.astype(int)


def prever_random_forest(treino, teste, semente):
    juntos = pd.get_dummies(pd.concat([treino[ATRIBUTOS], teste[ATRIBUTOS]]),
                            columns=NOMINAIS)
    X_tr, X_te = juntos.iloc[:len(treino)], juntos.iloc[len(treino):]
    rf = RandomForestClassifier(n_estimators=300, random_state=semente, n_jobs=1)
    return rf.fit(X_tr, treino["evadiu"]).predict(X_te)


# ---------------------------------------------------------------------------
# Uma repetição
# ---------------------------------------------------------------------------
def metricas(y_real, y_pred):
    return {"acuracia": accuracy_score(y_real, y_pred),
            "f1_macro": f1_score(y_real, y_pred, average="macro"),
            "recall_evadidos": recall_score(y_real, y_pred, pos_label=1)}


def uma_repeticao(args):
    rep, semente, caminho_dados, W_fixo = args
    np.random.seed(semente)
    random.seed(semente)
    inicio = time.time()

    base = carregar_base(caminho_dados)
    treino, teste = dividir_estratificado(base, semente)
    y_tr, y_te = treino["evadiu"].to_numpy(), teste["evadiu"].to_numpy()
    disc = Discretizador().ajustar(treino)
    A_tr, A_te = disc.transformar(treino), disc.transformar(teste)
    S_tr = similaridade_m3(A_tr, A_tr, disc)
    S_te_tr = similaridade_m3(A_te, A_tr, disc)

    W, w_conexo = escolher_W(S_tr) if W_fixo is None else (W_fixo, np.nan)
    g = construir_rede(S_tr, W)
    comum = {"rep": rep, "semente": semente, "W": W, "W_conexo": w_conexo,
             "n_arestas": g.ecount(), "conexa": g.is_connected()}
    linhas = []

    def registrar(metodo, y_pred, **extra):
        linhas.append({**comum, "metodo": metodo, "familia": FAMILIA[metodo],
                       **metricas(y_te, y_pred), **extra})

    # comunidades
    particoes = {}
    for alg in ["leiden", "louvain", "fastgreedy"]:
        memb, Q = detectar_comunidades(g, alg, semente)
        particoes[alg] = memb
        y_pred, n_iso = prever_por_particao(S_te_tr, W, memb, y_tr)
        registrar(alg, y_pred, n_grupos=len(np.unique(memb)), modularidade=Q,
                  isolados_teste=n_iso)

    # centralidade (protótipos dentro das comunidades do Leiden)
    for medida in ["forca", "intermediacao", "autovetor"]:
        y_pred = prever_por_prototipos(g, particoes["leiden"], medida, S_te_tr, y_tr)
        registrar(medida, y_pred, n_grupos=len(np.unique(particoes["leiden"])))

    # vizinhança na rede
    registrar("vizinhanca_rede", prever_vizinhanca_rede(S_te_tr, W, y_tr))

    # ML não supervisionado (mesma regra de atribuição das comunidades)
    rot_km = rodar_kmeans(matriz_kmeans(A_tr, disc), semente)
    y_pred, n_iso = prever_por_particao(S_te_tr, W, rot_km, y_tr)
    registrar("kmeans", y_pred, n_grupos=len(np.unique(rot_km)), isolados_teste=n_iso)

    rot_hd = rodar_hdbscan(S_tr)
    y_pred, n_iso = prever_por_particao(S_te_tr, W, rot_hd, y_tr)
    registrar("hdbscan", y_pred, n_grupos=int((np.unique(rot_hd) >= 0).sum()),
              ruido_treino=float((rot_hd < 0).mean()), isolados_teste=n_iso)

    # ML supervisionado e régua
    registrar("knn", prever_knn(S_te_tr, y_tr))
    registrar("random_forest", prever_random_forest(treino, teste, semente))

    for linha in linhas:
        linha["segundos_rep"] = round(time.time() - inicio, 1)
    return linhas


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dados", default="data.csv")
    p.add_argument("--sementes", default="seeds.txt")
    p.add_argument("--saida", default="resultados.csv")
    p.add_argument("--n-rep", type=int, default=100)
    p.add_argument("--processos", type=int, default=1)
    p.add_argument("--W-fixo", type=float, default=None)
    a = p.parse_args()

    sementes = np.loadtxt(a.sementes, comments="#", dtype=int)[:a.n_rep]
    feitas = set()
    if os.path.exists(a.saida):
        feitas = set(pd.read_csv(a.saida)["semente"].unique())
    tarefas = [(r + 1, int(s), a.dados, a.W_fixo)
               for r, s in enumerate(sementes) if int(s) not in feitas]
    print(f"{len(tarefas)} repetições a rodar ({len(feitas)} já gravadas)")

    def gravar(linhas):
        df = pd.DataFrame(linhas)
        df.to_csv(a.saida, mode="a", header=not os.path.exists(a.saida), index=False)
        r = df.iloc[0]
        resumo = df.set_index("metodo")["acuracia"].round(3).to_dict()
        print(f"rep {r['rep']:3d} | semente {r['semente']} | W={r['W']:.2f} | "
              f"arestas={r['n_arestas']} | {r['segundos_rep']}s | acurácia {resumo}")

    if a.processos > 1:
        with Pool(a.processos) as pool:
            for linhas in pool.imap_unordered(uma_repeticao, tarefas):
                gravar(linhas)
    else:
        for t in tarefas:
            gravar(uma_repeticao(t))


if __name__ == "__main__":
    main()
