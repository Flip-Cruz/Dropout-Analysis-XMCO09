"""
Experimento v4 (02/12/2026): projeto de experimento em três planejamentos

Fatorial completo no formato de Jain (1991): três planejamentos, todos com as mesmas
sementes de seeds.txt, a mesma divisão 80/20 dentro de cada classe e o mesmo pipeline.
Os rótulos de teste (20% dos formados + 20% dos evadidos) nunca entram em nenhuma etapa.
A rede inclui todos os alunos (configuração transdutiva): os atributos do teste são
conhecidos, só o rótulo fica escondido.
Uso:
  python experimento.py --n-rep 10 --processos 2     # retoma de onde parou
  python experimento.py --n-rep 100 --processos 4
  python experimento.py --diagnostico                # recalcula a escolha das centralidades
"""

import argparse
import itertools
import os
import random
import time
import warnings
from multiprocessing import Pool

import igraph as ig
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, confusion_matrix,
                             f1_score, roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preparar_dados import (ATRIBUTOS, BINARIOS, NOMINAIS, NUMERICOS, Discretizador,
                            carregar_base, dividir_estratificado, similaridade_m3)

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Configuração
# ---------------------------------------------------------------------------
VERSAO = "v4"
GRADE_W = [round(0.60 + 0.025 * i, 3) for i in range(13)]     # 0,60 ... 0,90
GIGANTE_MIN = 0.90            # maior componente com >= 90% dos alunos (os dois critérios)
CRITERIOS = ["5%", "2 grupos"]
FRAC_MIN_GRUPO, COBERTURA_MIN = 0.05, 0.90       # critério 5%
FRAC_MIN_SUBGRUPO, MIN_SUBGRUPO = 0.05, 10
K_GRUPOS = range(2, 31)       # k-means (cotovelo) e espectral (eigengap)
K_SUBGRUPOS = range(2, 11)
METODOS_REDE = ["leiden", "infomap", "espectral"]
TENTATIVAS_INFOMAP = 5        # v3 usava 10; reduzido pelo custo das redes densas
HDBSCAN_MIN_SAMPLES = 5       # v1: o padrão marca quase todos como ruído

CANDIDATAS = ["forca", "intermediacao", "proximidade", "autovetor", "pagerank",
              "agrupamento_local", "nucleo", "participacao"]
CENTRALIDADES = ["pagerank", "agrupamento_local", "participacao"]   # diagnóstico da v3
N_REPRESENTANTES = 10
K_KNN = 15
REINICIO_PPR, ITERACOES_PPR = 0.15, 50

COMPLEMENTO_AXB = True
USAR_MEDIDAS_COM_ROTULO = True
DOBRAS_TAXA = 5
IMPORTANCIA_REPETICOES = 5
GRADE_ROC = np.round(np.linspace(0, 1, 51), 3)
PASTA = "resultados"


def classificadores(semente):
    """Hiperparâmetros fixados a priori (os mesmos da v3)."""
    return {
        "arvore_decisao": DecisionTreeClassifier(max_depth=6, min_samples_leaf=10,
                                                 random_state=semente),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                random_state=semente, n_jobs=1),
        "rede_neural": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(32,), alpha=1e-3, early_stopping=True, max_iter=500,
            random_state=semente)),
        "regressao_logistica": make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=2000)),
    }


def rotulo(metodo, criterio=None):
    """Nome de uma partição: 'leiden (5%)', 'kmeans (cotovelo)', 'hdbscan'."""
    return f"{metodo} ({criterio})" if criterio else metodo


# ---------------------------------------------------------------------------
# Dados de uma rodada
# ---------------------------------------------------------------------------
def matriz_classificador(df, disc):
    """Numéricos e binários como estão; nominais em one-hot com as categorias do treino."""
    partes, nomes = [df[NUMERICOS + BINARIOS].to_numpy(dtype=float)], NUMERICOS + BINARIOS
    grupos = {c: [i] for i, c in enumerate(nomes)}
    for col in NOMINAIS:
        cats = disc.categorias[col]
        oh = np.column_stack([(df[col] == c).to_numpy() for c in cats]
                             + [~df[col].isin(cats).to_numpy()]).astype(float)
        ini = sum(p.shape[1] for p in partes)
        grupos[col] = list(range(ini, ini + oh.shape[1]))
        partes.append(oh)
    return np.hstack(partes), grupos


def matriz_kmeans(A, disc):
    """Ordinais em [0, 1]; nominais em one-hot / sqrt(2) (categoria diferente = distância 1)."""
    nominal, escala = disc.eh_nominal(), disc.escala()
    partes = []
    for k in range(A.shape[1]):
        if nominal[k]:
            partes.append(np.eye(disc.niveis[ATRIBUTOS[k]])[A[:, k]] / np.sqrt(2))
        else:
            partes.append((A[:, k] / escala[k])[:, None])
    return np.hstack(partes)


class Rodada:
    """Tudo o que é comum aos métodos numa rodada. Treino primeiro, teste depois."""

    def __init__(self, semente, caminho_dados="data.csv"):
        base = carregar_base(caminho_dados)
        treino, teste = dividir_estratificado(base, semente)
        self.semente, self.treino, self.teste = semente, treino, teste
        self.disc = Discretizador().ajustar(treino)
        tudo = pd.concat([treino, teste], ignore_index=True)
        self.A = self.disc.transformar(tudo)
        self.S = similaridade_m3(self.A, self.A, self.disc)
        self.n, self.n_tr = len(tudo), len(treino)
        self.idx_tr = np.arange(self.n_tr)
        self.idx_te = np.arange(self.n_tr, self.n)
        self.y_tr = treino["evadiu"].to_numpy()
        self.y_te = teste["evadiu"].to_numpy()
        self.y = np.r_[self.y_tr, -np.ones(len(teste), dtype=int)]   # -1 = escondido
        self.y_real = np.r_[self.y_tr, self.y_te]                    # só para o ARI
        self.X, self.grupos_X = matriz_classificador(tudo, self.disc)
        self.X_km = matriz_kmeans(self.A, self.disc)
        self._iu = np.triu_indices(self.n, k=1)
        self._v = self.S[self._iu]
        self._redes, self._cent = {}, {}

    def rede(self, W, guardar=True):
        if W in self._redes:
            return self._redes[W]
        m = self._v >= W
        g = ig.Graph(n=self.n, edges=np.column_stack([self._iu[0][m], self._iu[1][m]]).tolist())
        g.es["weight"] = self._v[m].astype(float).tolist()
        if guardar:
            self._redes[W] = g
        return g

    def centralidades(self, W, nomes):
        """Centralidades que não dependem da partição, guardadas por W."""
        g = self.rede(W)
        for nome in nomes:
            if (W, nome) not in self._cent and nome != "participacao":
                self._cent[(W, nome)] = calcular_centralidade(g, nome)
        return {nome: self._cent[(W, nome)] for nome in nomes if nome != "participacao"}


# ---------------------------------------------------------------------------
# Agrupamentos
# ---------------------------------------------------------------------------
def adjacencia(g):
    el = np.array(g.get_edgelist()).reshape(-1, 2)
    w = np.asarray(g.es["weight"], dtype=float)
    n = g.vcount()
    return csr_matrix((np.r_[w, w], (np.r_[el[:, 0], el[:, 1]], np.r_[el[:, 1], el[:, 0]])),
                      shape=(n, n))


def maior_componente(g):
    cc = g.connected_components()
    return np.flatnonzero(np.array(cc.membership) == int(np.argmax(cc.sizes())))


def cotovelo(ks, valores):
    """Ponto da curva normalizada mais distante da reta entre o primeiro e o último ('kneedle')."""
    x = (np.array(ks, float) - ks[0]) / (ks[-1] - ks[0])
    y = np.array(valores, float)
    y = (y - y.min()) / (y.max() - y.min() + 1e-12)
    dist = np.abs((y[-1] - y[0]) * x - (x[-1] - x[0]) * y + x[-1] * y[0] - y[-1] * x[0])
    return int(ks[int(np.argmax(dist))])


def kmeans_cotovelo(X, semente, ks):
    ks = list(ks)
    inercias = [KMeans(n_clusters=k, n_init=5, random_state=semente).fit(X).inertia_
                for k in ks]
    k = cotovelo(ks, inercias)
    rot = KMeans(n_clusters=k, n_init=5, random_state=semente).fit(X).labels_
    return rot, k, inercias


def espectral_eigengap(g, semente, ks):
    """Roda na maior componente; o resto fica -1. k = maior salto entre autovalores."""
    memb = -np.ones(g.vcount(), dtype=int)
    nos = maior_componente(g)
    if len(nos) <= max(ks) + 2:
        return memb, np.nan
    Adj = adjacencia(g.subgraph(nos))
    d = np.asarray(Adj.sum(axis=1)).ravel()
    Dm = csr_matrix((1 / np.sqrt(d), (np.arange(len(d)), np.arange(len(d)))))
    lam = eigsh(Dm @ Adj @ Dm, k=max(ks) + 1, which="LA", return_eigenvectors=False)
    mu = np.sort(1.0 - lam)
    k = int(max(ks, key=lambda k: mu[k] - mu[k - 1]))
    memb[nos] = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=semente,
                                   assign_labels="cluster_qr").fit(Adj).labels_
    return memb, k


def detectar(nome, g, semente, X_km=None, ks=K_GRUPOS):
    """Devolve (pertinência, k escolhido ou nan). -1 = sem grupo."""
    random.seed(semente)
    np.random.seed(semente % 2**32)
    if nome != "kmeans" and g.ecount() == 0:
        return -np.ones(g.vcount(), dtype=int), np.nan
    if nome == "leiden":
        return np.array(g.community_leiden(objective_function="modularity", weights="weight",
                                           n_iterations=-1).membership), np.nan
    if nome == "infomap":
        return np.array(g.community_infomap(edge_weights="weight",
                                            trials=TENTATIVAS_INFOMAP).membership), np.nan
    if nome == "espectral":
        return espectral_eigengap(g, semente, ks)
    if nome == "kmeans":
        if len(X_km) <= max(ks):
            return np.zeros(len(X_km), dtype=int), np.nan
        rot, k, _ = kmeans_cotovelo(X_km, semente, ks)
        return rot, k
    raise ValueError(nome)


def consolidar(memb, g, S, frac_min, min_abs=1):
    """Mantém os grupos com >= frac_min dos nós (e >= min_abs); cada nó fora deles vai para o
    grupo mantido com que tem mais peso de aresta (sem aresta: o do nó mais parecido).
    Devolve (pertinência 0..G-1, grupos mantidos, cobertura antes de juntar)."""
    n = len(memb)
    rot, tam = np.unique(memb[memb >= 0], return_counts=True)
    manter = rot[(tam >= frac_min * n) & (tam >= min_abs)]
    novo = -np.ones(n, dtype=int)
    for i, c in enumerate(manter):
        novo[memb == c] = i
    cobertura = float((novo >= 0).mean())
    if len(manter) == 0:
        return np.zeros(n, dtype=int), 0, 0.0
    orfaos = np.flatnonzero(novo < 0)
    if len(orfaos):
        oh = np.zeros((n, len(manter)))
        oh[novo >= 0, novo[novo >= 0]] = 1
        peso = (adjacencia(g)[orfaos] @ oh if g.ecount()
                else np.zeros((len(orfaos), len(manter))))
        dentro = np.flatnonzero(novo >= 0)
        mais_parecido = dentro[np.argmax(S[np.ix_(orfaos, dentro)], axis=1)]
        novo[orfaos] = np.where(peso.sum(axis=1) > 0, peso.argmax(axis=1),
                                novo[mais_parecido])
    return novo, len(manter), cobertura


def frac_entre_grupos(g, memb):
    if g.ecount() == 0:
        return np.nan
    el = np.array(g.get_edgelist())
    return float((memb[el[:, 0]] != memb[el[:, 1]]).mean())


# ---------------------------------------------------------------------------
# 1º planejamento: varredura de W e critérios
# ---------------------------------------------------------------------------
def avaliar_criterio(criterio, memb, g, R, gigante):
    """Aplica um critério a uma partição bruta numa rede. Devolve linha da curva e partição."""
    if criterio == "5%":
        final, n_grupos, cobertura = consolidar(memb, g, R.S, FRAC_MIN_GRUPO)
        ok = gigante >= GIGANTE_MIN and n_grupos >= 2 and cobertura >= COBERTURA_MIN
    else:   # "2 grupos": grupos da maior componente, de qualquer tamanho
        m2 = -np.ones(R.n, dtype=int)
        nos = maior_componente(g)
        m2[nos] = memb[nos]
        final, n_grupos, cobertura = consolidar(m2, g, R.S, 0.0)
        ok = gigante >= GIGANTE_MIN and n_grupos >= 2
    entre = frac_entre_grupos(g, final)
    return {"grupos_considerados": n_grupos, "cobertura": cobertura,
            "frac_arestas_entre_grupos": entre, "admissivel": ok}, final


def chave_criterio(criterio, linha):
    entre = round(linha["frac_arestas_entre_grupos"], 6)
    if criterio == "5%":
        return (entre, -linha["W"])                     # menos arestas; empate -> maior W
    return (abs(linha["grupos_considerados"] - 2), entre, -linha["W"])


def varrer_W(R, metodos, memb_fixas=None):
    """Para cada W da grade, roda cada método na rede e avalia os dois critérios.
    memb_fixas: partições que não dependem de W (k-means), só avaliadas na rede.
    Uma rede por vez fica na memória. Devolve as linhas da curva e as partições."""
    memb_fixas = memb_fixas or {}
    linhas, particoes, tempo = [], {}, {m: 0.0 for m in list(metodos) + list(memb_fixas)}
    for W in GRADE_W:
        t = time.time()
        g = R.rede(W, guardar=False)
        t_rede = time.time() - t
        gigante = len(maior_componente(g)) / R.n
        for nome in list(metodos) + list(memb_fixas):
            t = time.time()
            if nome in memb_fixas:
                memb, k = memb_fixas[nome], np.nan
            else:
                memb, k = detectar(nome, g, R.semente)
            criterios = ["5%"] if nome in memb_fixas else CRITERIOS
            for crit in criterios:
                info, final = avaliar_criterio(crit, memb, g, R, gigante)
                linhas.append({"metodo": nome, "criterio": crit, "W": W, "arestas": g.ecount(),
                               "maior_componente": gigante, "k": k,
                               "grupos_brutos": int(len(np.unique(memb[memb >= 0]))), **info})
                particoes[(nome, crit, W)] = (final, k)
            tempo[nome] += time.time() - t + t_rede
        del g
    escolhas = {}
    for (nome, crit) in {(l["metodo"], l["criterio"]) for l in linhas}:
        idx = [i for i, l in enumerate(linhas) if l["metodo"] == nome and l["criterio"] == crit]
        adm = [i for i in idx if linhas[i]["admissivel"]]
        if adm:
            i = min(adm, key=lambda i: chave_criterio(crit, linhas[i]))
        else:   # nenhum W admissível: o de maior componente (registrado)
            i = max(idx, key=lambda i: (linhas[i]["maior_componente"], linhas[i]["W"]))
        for j in idx:
            linhas[j]["escolhido"] = j == i
        W = linhas[i]["W"]
        final, k = particoes[(nome, crit, W)]
        escolhas[(nome, crit)] = {"W": W, "memb": final, "k": k,
                                  "admissivel": linhas[i]["admissivel"],
                                  "segundos_varredura": tempo[nome]}
    return linhas, escolhas


def subgrupos(nome, R, g, memb):
    """2º nível: o mesmo método dentro de cada grupo."""
    sub = np.zeros(R.n, dtype=int)
    prox = 0
    for c in np.unique(memb):
        nos = np.flatnonzero(memb == c)
        gs = g.subgraph(nos)
        m2, _ = detectar(nome, gs, R.semente, R.X_km[nos], ks=K_SUBGRUPOS)
        final, n_mantidos, _ = consolidar(m2, gs, R.S[np.ix_(nos, nos)],
                                          FRAC_MIN_SUBGRUPO, MIN_SUBGRUPO)
        if n_mantidos < 2:
            final = np.zeros(len(nos), dtype=int)
        sub[nos] = final + prox
        prox += int(final.max()) + 1
    return sub


def rodar_hdbscan(R):
    D = np.clip(1.0 - R.S.astype(np.float64), 0.0, None)
    np.fill_diagonal(D, 0.0)
    return HDBSCAN(min_cluster_size=max(5, int(FRAC_MIN_GRUPO * R.n)),
                   min_samples=HDBSCAN_MIN_SAMPLES, metric="precomputed",
                   copy=True).fit(D).labels_


def renumerar(memb):
    """Grupos 0..G-1; o ruído do HDBSCAN (-1) vira um grupo próprio."""
    return np.unique(memb, return_inverse=True)[1]


# ---------------------------------------------------------------------------
# Centralidades
# ---------------------------------------------------------------------------
def distancias(g):
    return [1.0 - w + 1e-3 for w in g.es["weight"]]


def calcular_centralidade(g, nome, memb=None):
    if nome == "forca":
        return np.array(g.strength(weights="weight"))
    if nome == "intermediacao":
        return np.array(g.betweenness(weights=distancias(g)))
    if nome == "proximidade":
        return np.array(g.harmonic_centrality(weights=distancias(g)))
    if nome == "autovetor":
        return np.array(g.eigenvector_centrality(weights="weight"))
    if nome == "pagerank":
        return np.array(g.pagerank(weights="weight"))
    if nome == "agrupamento_local":
        # Barrat ponderado (o mesmo do igraph), por matrizes: rápido em redes densas
        Wm = adjacencia(g).toarray().astype(np.float32)
        A = (Wm > 0).astype(np.float32)
        num = (Wm * (A @ A)).sum(axis=1)
        s, k = Wm.sum(axis=1), A.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(k > 1, num / (s * (k - 1)), 0.0).astype(float)
    if nome == "nucleo":
        return np.array(g.coreness(), dtype=float)
    if nome == "participacao":      # quão espalhadas entre os grupos são as ligações do nó
        Adj = adjacencia(g)
        oh = np.zeros((g.vcount(), memb.max() + 1))
        oh[np.arange(len(memb)), memb] = 1
        por_grupo = np.asarray(Adj @ oh)
        forca = por_grupo.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            p = 1.0 - ((por_grupo / forca[:, None]) ** 2).sum(axis=1)
        return np.nan_to_num(np.where(forca > 0, p, 0.0))
    raise ValueError(nome)


def centralidades_da_particao(R, W, g, memb, nomes):
    c = R.centralidades(W, nomes)
    if "participacao" in nomes:
        c["participacao"] = calcular_centralidade(g, "participacao", memb)
    return {n: c[n] for n in nomes}


def escolher_trio(corr):
    """Trio com a menor correlação absoluta máxima entre pares (desempate: média)."""
    def custo(trio):
        pares = [abs(corr.loc[a, b]) for a, b in itertools.combinations(trio, 2)]
        return max(pares), np.mean(pares)
    return list(min(itertools.combinations(list(corr.index), 3), key=custo))


# ---------------------------------------------------------------------------
# 3º planejamento: previsões (cada uma devolve rótulo e escore de evasão)
# ---------------------------------------------------------------------------
def metricas(y, pred, escore):
    vn, fp, fn, vp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else 0.0
    precisao, recall = div(vp, vp + fp), div(vp, vp + fn)
    auc = roc_auc_score(y, escore) if np.unique(escore).size > 1 else 0.5
    return {"acuracia": accuracy_score(y, pred), "precisao": precisao, "recall": recall,
            "especificidade": div(vn, vn + fp),
            "f1": div(2 * precisao * recall, precisao + recall),
            "f1_macro": f1_score(y, pred, average="macro"), "auc": auc,
            "vp": int(vp), "fp": int(fp), "vn": int(vn), "fn": int(fn)}


def curva_roc(y, escore):
    fpr, tpr, _ = roc_curve(y, escore)
    t = np.interp(GRADE_ROC, fpr, tpr)
    t[0] = 0.0
    return t


def _taxa(memb, idx_rotulados, y_rotulados, global_):
    soma = np.bincount(memb[idx_rotulados], weights=y_rotulados, minlength=memb.max() + 1)
    cont = np.bincount(memb[idx_rotulados], minlength=memb.max() + 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cont[memb] > 0, soma[memb] / cont[memb], global_)


def taxa_por_grupo(memb, R, fora_da_dobra=False):
    """Taxa de evasão do grupo de cada aluno, só com rótulos do treino.
    fora_da_dobra=True (medida para classificador): o aluno de treino recebe a taxa calculada
    com as outras partes do treino; tirar só o próprio aluno vaza o rótulo (achado da v3)."""
    global_ = R.y_tr.mean()
    taxa = _taxa(memb, R.idx_tr, R.y_tr, global_)
    if fora_da_dobra:
        dobra = np.random.default_rng(R.semente).permutation(R.n_tr) % DOBRAS_TAXA
        for f in range(DOBRAS_TAXA):
            fora = dobra != f
            taxa_f = _taxa(memb, R.idx_tr[fora], R.y_tr[fora], global_)
            taxa[R.idx_tr[~fora]] = taxa_f[R.idx_tr[~fora]]
    return taxa


def prever_por_grupo(memb, R):
    escore = taxa_por_grupo(memb, R)[R.idx_te]
    return (escore > 0.5).astype(int), escore


def prever_representante(memb, cent, R):
    """Representantes = os N alunos de treino mais centrais de cada grupo."""
    taxa = taxa_por_grupo(memb, R)
    grupos = np.unique(memb)
    afin = np.full((len(R.idx_te), len(grupos)), -np.inf)
    taxa_g = np.full(len(grupos), R.y_tr.mean())
    for j, c in enumerate(grupos):
        membros = R.idx_tr[memb[R.idx_tr] == c]
        if len(membros) == 0:
            continue
        reps = membros[np.argsort(-cent[membros])[:N_REPRESENTANTES]]
        afin[:, j] = R.S[np.ix_(R.idx_te, reps)].mean(axis=1)
        taxa_g[j] = taxa[membros[0]]
    escore = taxa_g[afin.argmax(axis=1)]
    return (escore > 0.5).astype(int), escore


def prever_passeio(g, R):
    """Passeio aleatório com reinício (PageRank personalizado) a partir de cada aluno de teste.
    Escore = parte do tempo passada em evadidos / tempo passado em alunos de treino.
    Calculado com 2 passeios (um saindo dos evadidos, outro dos formados), usando a simetria
    do PageRank personalizado em rede não direcionada: pi_i(s) = d_s pi_s(i) / d_i."""
    Adj = adjacencia(g)
    d = np.asarray(Adj.sum(axis=1)).ravel()
    with np.errstate(divide="ignore"):
        inv = np.where(d > 0, 1.0 / d, 0.0)
    T_t = (csr_matrix((inv, (np.arange(R.n), np.arange(R.n)))) @ Adj).T.tocsr()
    massa = []
    for classe in (1, 0):
        v = np.zeros(R.n)
        alvo = R.idx_tr[R.y_tr == classe]
        v[alvo] = d[alvo]
        total = v.sum()
        v /= total
        r = v.copy()
        for _ in range(ITERACOES_PPR):
            r = REINICIO_PPR * v + (1 - REINICIO_PPR) * (T_t @ r)
        massa.append(total * r * inv)
    m_ev, m_fo = massa[0][R.idx_te], massa[1][R.idx_te]
    soma = m_ev + m_fo
    vizinho = R.idx_tr[np.argmax(R.S[np.ix_(R.idx_te, R.idx_tr)], axis=1)]
    escore = np.where(soma > 0, m_ev / np.where(soma > 0, soma, 1), R.y_tr[vizinho])
    # Corte = taxa de evasão do treino: é o escore de um passeio que se espalha pela rede
    # inteira sem preferência. Com 0,5, nas redes densas ninguém era marcado (rodada de teste).
    return (escore > R.y_tr.mean()).astype(int), escore


def prever_knn(R, k=K_KNN):
    S_te = R.S[np.ix_(R.idx_te, R.idx_tr)]
    viz = np.argpartition(-S_te, k, axis=1)[:, :k]
    escore = R.y_tr[viz].mean(axis=1)
    return (escore > 0.5).astype(int), escore


def one_hot(v):
    return (v[:, None] == np.unique(v)[None, :]).astype(float)


def medidas_rede(R, g, memb, sub, cents):
    """Complemento A x B. Estruturais: centralidades, grupo e subgrupo (one-hot).
    Com rótulo: fração de vizinhos de treino evadidos e taxa do grupo e do subgrupo
    fora da dobra. Rótulos de teste nunca entram."""
    estr = [np.column_stack([np.asarray(cents[n], float) for n in CENTRALIDADES])]
    nomes = {n: [i] for i, n in enumerate(CENTRALIDADES)}
    for nome, v in [("grupo", memb), ("subgrupo", sub)]:
        oh = one_hot(v)
        ini = sum(p.shape[1] for p in estr)
        nomes[nome] = list(range(ini, ini + oh.shape[1]))
        estr.append(oh)
    Xe = np.hstack(estr)
    Adj = adjacencia(g)
    num = Adj @ (R.y == 1).astype(float)
    den = Adj @ (R.y >= 0).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(den > 0, num / den, R.y_tr.mean())
    Xr = np.column_stack([frac, taxa_por_grupo(memb, R, True), taxa_por_grupo(sub, R, True)])
    nomes_r = {"frac_vizinhos_evadidos": [0], "taxa_evasao_grupo": [1],
               "taxa_evasao_subgrupo": [2]}
    return Xe, nomes, Xr, nomes_r


def importancia_permutacao(modelo, X_te, y_te, grupos_cols, semente, n_rep):
    gerador = np.random.default_rng(semente)
    base = accuracy_score(y_te, modelo.predict(X_te))
    saida = {}
    for nome, cols in grupos_cols.items():
        quedas = []
        for _ in range(n_rep):
            Xp = X_te.copy()
            Xp[:, cols] = X_te[gerador.permutation(len(X_te))][:, cols]
            quedas.append(base - accuracy_score(y_te, modelo.predict(Xp)))
        saida[nome] = float(np.mean(quedas))
    return saida


def homofilia(g, R, n_perm=200):
    """Arestas entre alunos de treino com o mesmo desfecho: observado x rótulos embaralhados."""
    el = np.array(g.get_edgelist())
    el = el[(el[:, 0] < R.n_tr) & (el[:, 1] < R.n_tr)]
    obs = float((R.y_tr[el[:, 0]] == R.y_tr[el[:, 1]]).mean())
    gerador = np.random.default_rng(R.semente)
    nulo = [(p[el[:, 0]] == p[el[:, 1]]).mean()
            for p in (gerador.permutation(R.y_tr) for _ in range(n_perm))]
    return {"homofilia": obs, "homofilia_acaso": float(np.mean(nulo)),
            "homofilia_z": float((obs - np.mean(nulo)) / (np.std(nulo) + 1e-12))}


# ---------------------------------------------------------------------------
# Uma rodada
# ---------------------------------------------------------------------------
def uma_rodada(args):
    rep, semente, caminho = args
    t_rodada = time.time()
    R = Rodada(semente, caminho)
    saida = {"resultados": [], "agrupamentos": [], "curva_W": [], "roc": [], "importancia": []}
    base_id = {"versao": VERSAO, "rep": rep, "semente": semente}

    def registrar(familia, particao, regra, pred, escore, segundos, **extra):
        metodo = f"{particao} | {regra}"
        saida["resultados"].append({**base_id, "metodo": metodo, "familia": familia,
                                    "particao": particao, "regra": regra,
                                    **metricas(R.y_te, pred, escore),
                                    "segundos": round(segundos, 3), **extra})
        for f, t in zip(GRADE_ROC, curva_roc(R.y_te, escore)):
            saida["roc"].append({**base_id, "metodo": metodo, "fpr": f, "tpr": t})

    def agrupamento(particao, metodo, criterio, memb, segundos, g=None, **extra):
        tam = np.bincount(memb) / R.n
        linha = {**base_id, "particao": particao, "metodo": metodo, "criterio": criterio,
                 "n_grupos": int(memb.max() + 1),
                 "ari": adjusted_rand_score(R.y_real, memb),
                 "ari_teste": adjusted_rand_score(R.y_te, memb[R.idx_te]),
                 "menor_grupo_pct": float(tam.min()), "maior_grupo_pct": float(tam.max()),
                 "segundos": round(segundos, 3), **extra}
        if g is not None:
            linha.update({"frac_arestas_entre_grupos": frac_entre_grupos(g, memb),
                          "modularidade": g.modularity(memb.tolist(), weights="weight"),
                          "arestas": g.ecount(), "grau_medio": 2 * g.ecount() / R.n,
                          "maior_componente": len(maior_componente(g)) / R.n, **homofilia(g, R)})
        saida["agrupamentos"].append(linha)

    # --- tradicionais: classificadores (14 atributos) e referências -------------------
    X_tr, X_te = R.X[R.idx_tr], R.X[R.idx_te]
    for nome_c, modelo in classificadores(semente).items():
        t = time.time()
        modelo.fit(X_tr, R.y_tr)
        registrar("classificador tradicional", nome_c, "A", modelo.predict(X_te),
                  modelo.predict_proba(X_te)[:, 1], time.time() - t)
    t = time.time()
    pred, esc = prever_knn(R)
    registrar("referencia", "knn", "referencia", pred, esc, time.time() - t)
    registrar("referencia", "maioria", "referencia",
              np.full(len(R.y_te), int(R.y_tr.mean() > 0.5)), np.full(len(R.y_te), R.y_tr.mean()), 0.0)

    # --- agrupamentos tradicionais (sem rede) ------------------------------------------
    t = time.time()
    km, k_km, inercias = kmeans_cotovelo(R.X_km, semente, K_GRUPOS)
    t_km = time.time() - t
    t = time.time()
    km2 = KMeans(n_clusters=2, n_init=5, random_state=semente).fit(R.X_km).labels_
    t_km2 = time.time() - t
    t = time.time()
    hd = rodar_hdbscan(R)
    t_hd = time.time() - t
    for particao, memb, seg, extra in [("kmeans (cotovelo)", km, t_km, {"k": k_km}),
                                       ("kmeans (k=2)", km2, t_km2, {"k": 2}),
                                       ("hdbscan", renumerar(hd), t_hd,
                                        {"ruido_pct": float((hd < 0).mean())})]:
        agrupamento(particao, particao.split(" ")[0], "-", memb, seg, **extra)
        pred, esc = prever_por_grupo(memb, R)
        registrar("agrupamento tradicional", particao, "grupo", pred, esc, seg)
    saida["cotovelo"] = [{**base_id, "k": k, "inercia": v} for k, v in zip(K_GRUPOS, inercias)]

    # --- 1º planejamento: W por método e critério --------------------------------------
    curva, escolhas = varrer_W(R, METODOS_REDE,
                               {"kmeans": km} if COMPLEMENTO_AXB else None)
    for c in curva:
        saida["curva_W"].append({**base_id, **c})

    # --- 2º e 3º planejamentos para cada partição de rede ------------------------------
    for (metodo, criterio), e in sorted(escolhas.items()):
        if metodo == "kmeans":
            continue
        particao = rotulo(metodo, criterio)
        W, memb = e["W"], e["memb"]
        g = R.rede(W)
        t = time.time()
        sub = subgrupos(metodo, R, g, memb)
        t_sub = time.time() - t
        t_part = e["segundos_varredura"]
        t = time.time()
        cents = centralidades_da_particao(R, W, g, memb, CENTRALIDADES)
        t_cent = time.time() - t
        info = {"W": W, "n_grupos": int(memb.max() + 1), "n_subgrupos": int(sub.max() + 1)}
        agrupamento(particao, metodo, criterio, memb, t_part, g, W=W, k=e["k"],
                    W_admissivel=e["admissivel"], n_subgrupos=int(sub.max() + 1),
                    ari_subgrupo=adjusted_rand_score(R.y_real, sub),
                    segundos_subgrupos=round(t_sub, 3), segundos_centralidades=round(t_cent, 3))
        pred, esc = prever_por_grupo(memb, R)
        registrar("rede", particao, "grupo", pred, esc, t_part, **info)
        pred, esc = prever_por_grupo(sub, R)
        registrar("rede", particao, "subgrupo", pred, esc, t_part + t_sub, **info)
        for n_c in CENTRALIDADES:
            t = time.time()
            pred, esc = prever_representante(memb, cents[n_c], R)
            registrar("rede", particao, f"rep. {n_c}", pred, esc,
                      t_part + t_cent + time.time() - t, **info)
        t = time.time()
        pred, esc = prever_passeio(g, R)
        registrar("rede", particao, "passeio", pred, esc, time.time() - t, **info)

    # --- complemento A x B (partições do critério 5%, como na v3) ----------------------
    if COMPLEMENTO_AXB:
        for metodo in METODOS_REDE + ["kmeans"]:
            e = escolhas[(metodo, "5%")]
            W, memb = e["W"], e["memb"]
            g = R.rede(W)
            sub = subgrupos(metodo, R, g, memb)
            cents = centralidades_da_particao(R, W, g, memb, CENTRALIDADES)
            Xe, nomes_e, Xr, nomes_r = medidas_rede(R, g, memb, sub, cents)
            variantes = [("estrutural", np.hstack([R.X, Xe]))]
            if USAR_MEDIDAS_COM_ROTULO:
                variantes.append(("com rotulo", np.hstack([R.X, Xe, Xr])))
            for variante, XB in variantes:
                for nome_c, modelo in classificadores(semente).items():
                    t = time.time()
                    modelo.fit(XB[R.idx_tr], R.y_tr)
                    registrar("complemento A x B", nome_c, f"B {metodo} {variante}",
                              modelo.predict(XB[R.idx_te]), modelo.predict_proba(XB[R.idx_te])[:, 1],
                              time.time() - t, W=W)
                    if nome_c == "random_forest" and variante == variantes[-1][0]:
                        p = R.X.shape[1]
                        cols = dict(R.grupos_X)
                        cols.update({n: [p + i for i in c] for n, c in nomes_e.items()})
                        cols.update({n: [p + Xe.shape[1] + i for i in c]
                                     for n, c in nomes_r.items()})
                        imp = importancia_permutacao(modelo, XB[R.idx_te], R.y_te, cols,
                                                     semente, IMPORTANCIA_REPETICOES)
                        for medida, queda in imp.items():
                            saida["importancia"].append({
                                **base_id, "particao": rotulo(metodo, "5%"), "variante": variante,
                                "medida": medida,
                                "tipo": "atributo" if medida in R.grupos_X else "rede",
                                "queda_acuracia": queda})

    seg = round(time.time() - t_rodada, 1)
    for linha in saida["agrupamentos"]:
        linha["segundos_rodada"] = seg
    return saida


# ---------------------------------------------------------------------------
# Diagnóstico das centralidades (mesmo da v3)
# ---------------------------------------------------------------------------
def diagnostico(sementes, caminho, arquivo):
    mats = []
    for s in sementes:
        R = Rodada(int(s), caminho)
        _, escolhas = varrer_W(R, METODOS_REDE)
        for (metodo, criterio), e in escolhas.items():
            g = R.rede(e["W"])
            c = centralidades_da_particao(R, e["W"], g, e["memb"], CANDIDATAS)
            mats.append(pd.DataFrame(c).corr(method="spearman"))
            print(f"semente {s} | {metodo} ({criterio}): W = {e['W']}", flush=True)
    media = sum(mats) / len(mats)
    media.round(3).to_csv(arquivo)
    print(media.round(2).to_string())
    print("trio menos correlacionado:", escolher_trio(media))


def ler_sementes(caminho, n):
    return np.loadtxt(caminho, comments="#", dtype=int)[:n]


ARQUIVOS = ["resultados", "agrupamentos", "curva_W", "roc", "importancia", "cotovelo"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dados", default="data.csv")
    p.add_argument("--sementes", default="seeds.txt")
    p.add_argument("--n-rep", type=int, default=100)
    p.add_argument("--processos", type=int, default=1)
    p.add_argument("--pasta", default=PASTA)
    p.add_argument("--diagnostico", action="store_true")
    a = p.parse_args()
    os.makedirs(a.pasta, exist_ok=True)
    caminho = lambda nome: os.path.join(a.pasta, nome)

    if a.diagnostico:
        diagnostico(ler_sementes(a.sementes, 3), a.dados, caminho("centralidades_correlacao.csv"))
        return

    sementes = ler_sementes(a.sementes, a.n_rep)
    feitas = (set(pd.read_csv(caminho("resultados.csv"))["semente"])
              if os.path.exists(caminho("resultados.csv")) else set())
    tarefas = [(r + 1, int(s), a.dados) for r, s in enumerate(sementes) if int(s) not in feitas]
    print(f"{len(tarefas)} rodadas a rodar ({len(feitas)} já gravadas)", flush=True)

    def gravar(saida):
        for nome in ARQUIVOS:
            if saida.get(nome):
                arq = caminho(nome + ".csv")
                pd.DataFrame(saida[nome]).to_csv(arq, mode="a", index=False,
                                                 header=not os.path.exists(arq))
        res = pd.DataFrame(saida["resultados"]).set_index("metodo")
        ag = pd.DataFrame(saida["agrupamentos"]).set_index("particao")
        print(f"rodada {saida['resultados'][0]['rep']:3d} | {ag['segundos_rodada'].iloc[0]}s | "
              f"RF {res.loc['random_forest | A', 'acuracia']:.3f} | "
              + " | ".join(f"{p}: W={ag.loc[p, 'W']} G={ag.loc[p, 'n_grupos']} "
                           f"ARI={ag.loc[p, 'ari']:.2f} acc={res.loc[p + ' | grupo', 'acuracia']:.3f}"
                           for p in ag.index if "(" in p and "kmeans" not in p), flush=True)

    if a.processos > 1:
        with Pool(a.processos) as pool:
            for s in pool.imap_unordered(uma_rodada, tarefas):
                gravar(s)
    else:
        for t in tarefas:
            gravar(uma_rodada(t))


if __name__ == "__main__":
    main()
