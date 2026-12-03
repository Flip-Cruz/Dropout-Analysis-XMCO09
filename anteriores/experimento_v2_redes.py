"""
Experimento v2 (15/11/2026) — análise de redes como núcleo

Rede: cada aluno de treino ligado aos seus K = 15 mais parecidos (similaridade M3),
      grafo não direcionado e ponderado (Schaeffer 2007, §8.1).

Agrupamentos (formados só com o treino, sem rótulo):
  comunidades  leiden (modularidade), infomap (fluxo de passeios aleatórios),
               espectral (autovetores do Laplaciano / corte normalizado)
  bases        kmeans (sem grafo), hdbscan (densidade)

Granularidade: para leiden (resolução), espectral (k) e kmeans (k) o parâmetro é
escolhido por VALIDAÇÃO DENTRO DO TREINO (80/20 do treino), pela acurácia na validação.
Infomap e HDBSCAN definem o número de grupos sozinhos. O teste nunca é usado na escolha.

Aluno novo (teste):
  1. é ligado aos seus 15 alunos de treino mais parecidos (mesma regra da rede)
  2. regras de atribuição a um grupo:
     afinidade       ganho de modularidade ΔQ_c = w(i,c) − k_i · K_c / 2m
                     (ligação observada com o grupo menos a esperada ao acaso)
     rep_forca       grupo cujos representantes mais centrais por FORÇA são mais parecidos
     rep_intermed    idem, representantes por INTERMEDIAÇÃO
  3. o palpite é a classe majoritária (no treino) do grupo escolhido

Referências sem agrupamento:
  passeio_aleatorio  PageRank personalizado a partir do aluno novo (reinício 0,15): o passeio
                     anda pela rede de treino; palpite = classe onde ele passa mais tempo
                     (passeios aleatórios, §5.4.6; vizinhança local, §6)
  knn                voto dos 15 mais parecidos (só as ligações diretas); referência supervisionada

Saídas: resultados_redes.csv (uma linha por rodada × agrupamento × regra)
        redes_por_rodada.csv (características da rede de treino de cada rodada)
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
from scipy.sparse import csr_matrix
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from preparar_dados import (ATRIBUTOS, Discretizador, carregar_base,
                            dividir_estratificado, similaridade_m3)

K_GRAFO = 15
N_REPRESENTANTES = 10
GRADE = {
    "leiden": [0.25, 0.5, 1.0, 2.0, 4.0, 8.0],      # resolução γ
    "espectral": [2, 5, 10, 20, 40],                # número de grupos
    "kmeans": [2, 5, 10, 20, 40],                   # número de grupos
}
FRAC_MIN_HDBSCAN = 0.05


# ---------------------------------------------------------------------------
# Rede de k vizinhos
# ---------------------------------------------------------------------------
def grafo_knn(S, k=K_GRAFO):
    """Liga cada aluno aos k mais parecidos; aresta não direcionada, peso = S."""
    n = S.shape[0]
    S2 = S.copy()
    np.fill_diagonal(S2, -1)
    viz = np.argpartition(-S2, k, axis=1)[:, :k]
    i, j = np.repeat(np.arange(n), k), viz.ravel()
    a, b = np.minimum(i, j), np.maximum(i, j)
    pares = np.unique(a.astype(np.int64) * n + b)
    a, b = pares // n, pares % n
    g = ig.Graph(n=n, edges=np.column_stack([a, b]).tolist())
    g.es["weight"] = S[a, b].astype(float).tolist()
    return g


def ligar_novos(S_novo_tr, k=K_GRAFO):
    """Matriz (novos × treino) com a similaridade só nos k vizinhos de cada aluno novo."""
    viz = np.argpartition(-S_novo_tr, k, axis=1)[:, :k]
    P = np.zeros_like(S_novo_tr, dtype=np.float32)
    np.put_along_axis(P, viz, np.take_along_axis(S_novo_tr, viz, axis=1), axis=1)
    return P


# ---------------------------------------------------------------------------
# Agrupamentos
# ---------------------------------------------------------------------------
def agrupar(nome, g, S, X_km, semente, param=None):
    random.seed(semente)
    np.random.seed(semente)
    if nome == "leiden":
        return np.array(g.community_leiden(objective_function="modularity", weights="weight",
                                           resolution=param, n_iterations=-1).membership)
    if nome == "infomap":
        return np.array(g.community_infomap(edge_weights="weight", trials=10).membership)
    if nome == "espectral":
        el = np.array(g.get_edgelist())
        w = np.array(g.es["weight"])
        n = g.vcount()
        A = csr_matrix((np.r_[w, w], (np.r_[el[:, 0], el[:, 1]], np.r_[el[:, 1], el[:, 0]])),
                       shape=(n, n))
        return SpectralClustering(n_clusters=param, affinity="precomputed", random_state=semente,
                                  assign_labels="cluster_qr").fit(A).labels_
    if nome == "kmeans":
        return KMeans(n_clusters=param, n_init=10, random_state=semente).fit(X_km).labels_
    if nome == "hdbscan":
        D = np.clip(1.0 - S.astype(np.float64), 0.0, None)
        np.fill_diagonal(D, 0.0)
        return HDBSCAN(min_cluster_size=max(5, int(FRAC_MIN_HDBSCAN * len(D))), min_samples=5,
                       metric="precomputed", copy=True).fit(D).labels_
    raise ValueError(nome)


def matriz_kmeans(A, disc):
    nominal, escala = disc.eh_nominal(), disc.escala()
    partes = []
    for k in range(A.shape[1]):
        if nominal[k]:
            partes.append(np.eye(disc.niveis[ATRIBUTOS[k]])[A[:, k]] / np.sqrt(2))
        else:
            partes.append((A[:, k] / escala[k])[:, None])
    return np.hstack(partes)


# ---------------------------------------------------------------------------
# Atribuição do aluno novo
# ---------------------------------------------------------------------------
def rotular_grupos(rotulos, y):
    return {c: int(y[rotulos == c].mean() > 0.5) for c in np.unique(rotulos) if c >= 0}


def afinidade_modularidade(P, g, rotulos):
    """ΔQ por grupo: peso das ligações do aluno novo com o grupo − o esperado ao acaso."""
    grupos = np.array(sorted(c for c in np.unique(rotulos) if c >= 0))
    forca = np.array(g.strength(weights="weight"))
    dois_m = forca.sum()
    pert = (rotulos[:, None] == grupos[None, :]).astype(np.float32)
    observado = P @ pert                                  # w(i, c)
    k_novo = P.sum(axis=1, keepdims=True)                 # força do aluno novo
    K_grupo = (forca[:, None] * pert).sum(axis=0)[None, :]
    esperado = k_novo * K_grupo / dois_m
    return grupos, observado, esperado


def prever_afinidade(P, g, rotulos, y):
    rot = rotular_grupos(rotulos, y)
    if not rot:
        return np.full(P.shape[0], int(y.mean() > 0.5)), None
    grupos, obs, esp = afinidade_modularidade(P, g, rotulos)
    escolhido = grupos[(obs - esp).argmax(axis=1)]
    return np.array([rot[c] for c in escolhido]), escolhido


def centralidade(g, membros, medida):
    sub = g.subgraph(membros)
    if sub.ecount() == 0:
        return np.zeros(len(membros))
    if medida == "forca":
        return np.array(sub.strength(weights="weight"))
    comp = [1.0 - w + 1e-6 for w in sub.es["weight"]]
    return np.array(sub.betweenness(weights=comp))


def representantes(g, rotulos, medida):
    reps = {}
    for c in sorted(c for c in np.unique(rotulos) if c >= 0):
        membros = np.flatnonzero(rotulos == c)
        cent = centralidade(g, membros.tolist(), medida)
        reps[c] = membros[np.argsort(-cent)[:N_REPRESENTANTES]]
    return reps


def prever_representante(S_novo_tr, reps, rotulos, y):
    rot = rotular_grupos(rotulos, y)
    grupos = sorted(reps)
    afin = np.column_stack([S_novo_tr[:, reps[c]].mean(axis=1) for c in grupos])
    escolhido = np.array(grupos)[afin.argmax(axis=1)]
    return np.array([rot[c] for c in escolhido])


REINICIO_PPR = 0.15   # probabilidade de reinício do PageRank (valor padrão, fixado a priori)


def matriz_transicao(g):
    el = np.array(g.get_edgelist())
    w = np.array(g.es["weight"])
    n = g.vcount()
    Wm = csr_matrix((np.r_[w, w], (np.r_[el[:, 0], el[:, 1]], np.r_[el[:, 1], el[:, 0]])),
                    shape=(n, n))
    grau = np.asarray(Wm.sum(axis=1)).ravel()
    return csr_matrix(Wm.multiply(1.0 / grau[:, None]))


def passeio_aleatorio(P, g, iteracoes=50):
    """PageRank personalizado a partir de cada aluno novo: o passeio sai pelas 15 ligações
    dele, anda pela rede de treino e volta ao início com probabilidade REINICIO_PPR.
    Devolve a fração do tempo que o passeio passa em cada aluno de treino."""
    T = matriz_transicao(g)
    inicio = P / P.sum(axis=1, keepdims=True)
    r = inicio.copy()
    for _ in range(iteracoes):
        r = REINICIO_PPR * inicio + (1 - REINICIO_PPR) * (T.T @ r.T).T
    return r


def prever_passeio(P, g, y):
    """Palpite = evadido se o passeio passa mais da metade do tempo em alunos evadidos."""
    return ((passeio_aleatorio(P, g) @ y) > 0.5).astype(int)


def prever_knn(S_novo_tr, y, k=K_GRAFO):
    viz = np.argpartition(-S_novo_tr, k, axis=1)[:, :k]
    return (y[viz].mean(axis=1) > 0.5).astype(int)


# ---------------------------------------------------------------------------
# Escolha da granularidade dentro do treino
# ---------------------------------------------------------------------------
def escolher_parametro(nome, treino, semente):
    """Divide o treino 80/20 (outra semente), testa a grade e devolve o melhor parâmetro."""
    sub_tr, val = dividir_estratificado(treino, semente + 1)
    disc = Discretizador().ajustar(sub_tr)
    A_tr, A_val = disc.transformar(sub_tr), disc.transformar(val)
    S_tr = similaridade_m3(A_tr, A_tr, disc)
    S_val = similaridade_m3(A_val, A_tr, disc)
    g = grafo_knn(S_tr)
    P = ligar_novos(S_val)
    y_tr, y_val = sub_tr["evadiu"].to_numpy(), val["evadiu"].to_numpy()
    X_km = matriz_kmeans(A_tr, disc)
    notas = {}
    for p in GRADE[nome]:
        rot = agrupar(nome, g, S_tr, X_km, semente, p)
        pred, _ = prever_afinidade(P, g, rot, y_tr)
        notas[p] = accuracy_score(y_val, pred)
    melhor = max(notas, key=notas.get)
    return melhor, notas[melhor]


# ---------------------------------------------------------------------------
# Uma rodada
# ---------------------------------------------------------------------------
def metricas(y, pred):
    fp = int(((pred == 1) & (y == 0)).sum())
    return {"acuracia": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro"),
            "recall_evadidos": recall_score(y, pred, pos_label=1, zero_division=0),
            "precisao_evadidos": precision_score(y, pred, pos_label=1, zero_division=0),
            "formados_marcados_pct": fp / int((y == 0).sum())}


def preparar_rodada(semente, caminho_dados):
    base = carregar_base(caminho_dados)
    treino, teste = dividir_estratificado(base, semente)
    disc = Discretizador().ajustar(treino)
    A_tr, A_te = disc.transformar(treino), disc.transformar(teste)
    S_tr = similaridade_m3(A_tr, A_tr, disc)
    S_te = similaridade_m3(A_te, A_tr, disc)
    return treino, teste, disc, A_tr, S_tr, S_te


def uma_rodada(args):
    rep, semente, caminho_dados = args
    inicio = time.time()
    treino, teste, disc, A_tr, S_tr, S_te = preparar_rodada(semente, caminho_dados)
    y_tr, y_te = treino["evadiu"].to_numpy(), teste["evadiu"].to_numpy()
    g = grafo_knn(S_tr)
    P = ligar_novos(S_te)
    X_km = matriz_kmeans(A_tr, disc)
    el = np.array(g.get_edgelist())

    rede = {"rep": rep, "semente": semente, "n_nos": g.vcount(), "n_arestas": g.ecount(),
            "grau_medio": 2 * g.ecount() / g.vcount(), "conexa": g.is_connected(),
            "homofilia_desfecho": float((y_tr[el[:, 0]] == y_tr[el[:, 1]]).mean()),
            "assortatividade_desfecho": g.assortativity_nominal(types=y_tr.tolist(),
                                                                 directed=False)}
    linhas = []

    def registrar(agrup, regra, pred, **extra):
        linhas.append({"rep": rep, "semente": semente, "agrupamento": agrup, "regra": regra,
                       "metodo": agrup if regra == "-" else f"{agrup} + {regra}",
                       **metricas(y_te, pred), **extra})

    for nome in ["leiden", "infomap", "espectral", "kmeans", "hdbscan"]:
        familia = "comunidade" if nome in ("leiden", "infomap", "espectral") else "base"
        param, acc_val = (escolher_parametro(nome, treino, semente) if nome in GRADE
                          else (np.nan, np.nan))
        rot = agrupar(nome, g, S_tr, X_km, semente, param)
        validos = rot >= 0
        Q = g.modularity(np.where(validos, rot, rot.max() + 1).tolist(), weights="weight")
        comum = {"familia": familia, "n_grupos": int(len(np.unique(rot[validos]))),
                 "parametro": param, "acc_validacao": acc_val, "modularidade": Q,
                 "ruido_treino": float((~validos).mean())}
        pred, _ = prever_afinidade(P, g, rot, y_tr)
        registrar(nome, "afinidade", pred, **comum)
        if familia == "comunidade":
            for medida, regra in [("forca", "rep_forca"), ("intermediacao", "rep_intermed")]:
                reps = representantes(g, rot, medida)
                registrar(nome, regra, prever_representante(S_te, reps, rot, y_tr), **comum)

    registrar("passeio_aleatorio", "-", prever_passeio(P, g, y_tr), familia="rede_sem_grupos")
    registrar("knn", "-", prever_knn(S_te, y_tr), familia="referencia")
    seg = round(time.time() - inicio, 1)
    for l in linhas:
        l["segundos_rodada"] = seg
    rede["segundos_rodada"] = seg
    return linhas, rede


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dados", default="data.csv")
    p.add_argument("--sementes", default="seeds.txt")
    p.add_argument("--n-rep", type=int, default=10)
    p.add_argument("--processos", type=int, default=1)
    p.add_argument("--saida", default="resultados_redes.csv")
    p.add_argument("--saida-redes", default="redes_por_rodada.csv")
    a = p.parse_args()
    sementes = np.loadtxt(a.sementes, comments="#", dtype=int)[:a.n_rep]
    feitas = set(pd.read_csv(a.saida)["semente"]) if os.path.exists(a.saida) else set()
    tarefas = [(r + 1, int(s), a.dados) for r, s in enumerate(sementes) if int(s) not in feitas]
    print(f"{len(tarefas)} rodadas a rodar ({len(feitas)} já gravadas)")

    def gravar(saida):
        linhas, rede = saida
        df = pd.DataFrame(linhas)
        df.to_csv(a.saida, mode="a", header=not os.path.exists(a.saida), index=False)
        pd.DataFrame([rede]).to_csv(a.saida_redes, mode="a",
                                    header=not os.path.exists(a.saida_redes), index=False)
        res = df.set_index("metodo")["acuracia"].round(3)
        print(f"rodada {rede['rep']:3d} | {rede['segundos_rodada']}s | "
              f"leiden {res['leiden + afinidade']} | infomap {res['infomap + afinidade']} | "
              f"espectral {res['espectral + afinidade']} | knn {res['knn']}")

    if a.processos > 1:
        with Pool(a.processos) as pool:
            for s in pool.imap_unordered(uma_rodada, tarefas):
                gravar(s)
    else:
        for t in tarefas:
            gravar(uma_rodada(t))


if __name__ == "__main__":
    main()
