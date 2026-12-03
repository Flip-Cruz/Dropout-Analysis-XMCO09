"""
Experimento v3 (30/11/2026): desenho após a consultoria de 18/11

Pergunta central: a rede de similaridade acrescenta informação à previsão da evasão?
O teste é o mesmo classificador treinado com só os 14 atributos (versão A) e com os
14 atributos mais as medidas tiradas da rede (versão B).

Para cada uma das sementes de seeds.txt (mesma semente para todos os métodos):

 1. Divisão 80/20 dentro de cada classe (Dropout x Graduate). Os 20% + 20% de teste
    nunca têm o rótulo usado, em nenhuma etapa.
 2. Discretização ajustada só no treino e similaridade M3 sem pesos entre TODOS os
    alunos. Configuração transdutiva: os alunos de teste entram na rede porque os
    atributos deles são conhecidos; só o rótulo fica escondido.
 3. Rede com limiar W: há aresta (i, j) quando S[i, j] >= W, com peso S[i, j].
 4. Agrupamentos (nenhum usa rótulo):
      leiden     comunidades por modularidade
      infomap    comunidades por fluxo de passeios aleatórios
      espectral  corte normalizado; número de grupos k pelo maior salto entre
                 autovalores do Laplaciano normalizado (eigengap), k de 2 a 30
      kmeans     sem rede; k de 2 a 30 escolhido pelo cotovelo da inércia
 5. W ajustado para cada método. Para cada W da grade, uma partição é admissível quando:
      (a) a maior componente da rede tem >= 90% dos alunos;
      (b) há >= 2 grupos com >= 5% dos alunos;
      (c) esses grupos cobrem >= 90% dos alunos.
    Os alunos fora dos grupos grandes vão para o grupo grande com que mais têm
    ligação. Entre as admissíveis, fica o W com a MENOR fração de arestas entre grupos
    (empate: maior W). O k-means faz o mesmo: a partição não muda com W, mas o W
    define a rede de onde saem as medidas.
 6. Subgrupos (2º nível): o mesmo método roda dentro de cada grupo (k de 2 a 10),
    com subgrupos de >= 5% do grupo e >= 10 alunos.
 7. Centralidades: as 3 menos correlacionadas entre si (Spearman), escolhidas uma vez
    pelo diagnóstico (python experimento.py --diagnostico) e fixadas em CENTRALIDADES.
 8. Previsões. Todo método recebe o mesmo treino e o mesmo teste.
      agrupamento | grupo           classe majoritária (no treino) do grupo do aluno
      agrupamento | subgrupo        idem, no subgrupo
      agrupamento | rep. <medida>   grupo cujos 10 alunos de treino mais centrais
                                    são, em média, os mais parecidos com o aluno
      <classificador> | A           só os 14 atributos
      <classificador> | B <agrup.> estrutural   + 3 centralidades + grupo + subgrupo
      <classificador> | B <agrup.> com rotulo   + fração de vizinhos evadidos
                                    + taxa de evasão do grupo e do subgrupo; só rótulos
                                    do treino; para o aluno de treino, a taxa vem das
                                    outras 4 de 5 partes do treino (fora da dobra)
      knn | referencia              voto dos 15 mais parecidos (M3)
      maioria | referencia          sempre "formado"
 9. Importância por permutação (floresta, versão B com rótulo): queda de acurácia no
    teste quando cada atributo ou medida da rede é embaralhado.

Uso:
  python experimento.py --diagnostico            # escolhe as 3 centralidades (3 sementes)
  python experimento.py --n-rep 10 --processos 2 # rodadas (retoma de onde parou)
  python experimento.py --n-rep 100 --processos 8

Saídas (pasta resultados/):
  resultados.csv      uma linha por rodada x método (acurácia, F1 macro etc.)
  particoes.csv       uma linha por rodada x agrupamento (W, grupos, arestas entre grupos, tempo)
  curva_W.csv         cada W testado: admissível?, fração de arestas entre grupos
  cotovelo.csv        inércia do k-means para k = 2..30
  importancia.csv     importância por permutação
"""
import os, sys  # versão arquivada: rode a partir da pasta principal (python anteriores/<script>.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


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
from scipy.stats import spearmanr
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preparar_dados import (ATRIBUTOS, BINARIOS, NOMINAIS, NUMERICOS, Discretizador,
                            carregar_base, dividir_estratificado, similaridade_m3)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ---------------------------------------------------------------------------
# Configuração (tudo o que depende da resposta do professor está aqui)
# ---------------------------------------------------------------------------
GRADE_W = [0.75, 0.775, 0.80, 0.825, 0.85, 0.875, 0.90]
COBERTURA_MIN = 0.90          # maior componente e alunos em grupos grandes
FRAC_MIN_GRUPO = 0.05         # grupo "grande" = >= 5% dos alunos
FRAC_MIN_SUBGRUPO, MIN_SUBGRUPO = 0.05, 10
K_GRUPOS = range(2, 31)       # k-means (cotovelo) e espectral (eigengap)
K_SUBGRUPOS = range(2, 11)
AGRUPAMENTOS = ["leiden", "infomap", "espectral", "kmeans"]
TENTATIVAS_INFOMAP = 10

CANDIDATAS = ["forca", "intermediacao", "proximidade", "autovetor", "pagerank",
              "agrupamento_local", "nucleo", "participacao"]
CENTRALIDADES = ["pagerank", "agrupamento_local", "participacao"]   # saída do --diagnostico
N_REPRESENTANTES = 10
K_KNN = 15

USAR_MEDIDAS_COM_ROTULO = True     # False -> só a versão B estrutural (pergunta 2 ao professor)
DOBRAS_TAXA = 5                    # taxa do grupo fora da dobra, para os alunos de treino
IMPORTANCIA_REPETICOES = 5
PASTA = "anteriores/resultados_v3"


def classificadores(semente):
    """Hiperparâmetros fixados a priori, iguais nas versões A e B."""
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


# ---------------------------------------------------------------------------
# 1-2. Dados de uma rodada
# ---------------------------------------------------------------------------
def matriz_classificador(df, disc):
    """Atributos para os classificadores: numéricos e binários como estão,
    nominais em one-hot com as categorias do treino (< 2% = 'outros')."""
    partes, nomes = [df[NUMERICOS + BINARIOS].to_numpy(dtype=float)], NUMERICOS + BINARIOS
    grupos = {c: [i] for i, c in enumerate(nomes)}
    for col in NOMINAIS:
        cats = disc.categorias[col]
        oh = np.column_stack([(df[col] == c).to_numpy() for c in cats]
                             + [~df[col].isin(cats).to_numpy()]).astype(float)
        grupos[col] = list(range(sum(p.shape[1] for p in partes),
                                 sum(p.shape[1] for p in partes) + oh.shape[1]))
        partes.append(oh)
    return np.hstack(partes), grupos


def matriz_kmeans(A, disc):
    """Ordinais em [0, 1]; nominais em one-hot / sqrt(2) (diferença = distância 1)."""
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
        self.X, self.grupos_X = matriz_classificador(tudo, self.disc)
        self.X_km = matriz_kmeans(self.A, self.disc)
        self._iu = np.triu_indices(self.n, k=1)
        self._v = self.S[self._iu]
        self._redes, self._cent = {}, {}

    def rede(self, W):
        if W not in self._redes:
            m = self._v >= W
            g = ig.Graph(n=self.n,
                         edges=np.column_stack([self._iu[0][m], self._iu[1][m]]).tolist())
            g.es["weight"] = self._v[m].astype(float).tolist()
            self._redes[W] = g
        return self._redes[W]

    def centralidades(self, W, nomes):
        """Centralidades que não dependem da partição, guardadas por W."""
        g = self.rede(W)
        for nome in nomes:
            if (W, nome) not in self._cent and nome != "participacao":
                self._cent[(W, nome)] = calcular_centralidade(g, nome)
        return {nome: self._cent[(W, nome)] for nome in nomes if nome != "participacao"}


# ---------------------------------------------------------------------------
# 4. Agrupamentos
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
    """Cotovelo pelo ponto mais distante da reta entre o primeiro e o último ponto
    da curva normalizada (método 'kneedle')."""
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
    """Roda na maior componente; o resto fica -1 (vai para um grupo na consolidação)."""
    memb = -np.ones(g.vcount(), dtype=int)
    nos = maior_componente(g)
    if len(nos) <= max(ks) + 2:
        return memb, np.nan
    Adj = adjacencia(g.subgraph(nos))
    d = np.asarray(Adj.sum(axis=1)).ravel()
    Dm = csr_matrix((1 / np.sqrt(d), (np.arange(len(d)), np.arange(len(d)))))
    lam = eigsh(Dm @ Adj @ Dm, k=max(ks) + 1, which="LA", return_eigenvectors=False)
    mu = np.sort(1.0 - lam)                         # autovalores do Laplaciano normalizado
    k = int(max(ks, key=lambda k: mu[k] - mu[k - 1]))
    memb[nos] = SpectralClustering(n_clusters=k, affinity="precomputed", random_state=semente,
                                   assign_labels="cluster_qr").fit(Adj).labels_
    return memb, k


def detectar(nome, g, semente, X_km=None, ks=K_GRUPOS):
    """Devolve (pertinência, k escolhido ou nan)."""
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
    """Mantém os grupos com >= frac_min dos nós (e >= min_abs); cada nó fora deles vai
    para o grupo mantido com que tem mais peso de aresta (sem aresta: o grupo do nó mais
    parecido). Devolve (pertinência 0..G-1, n de grupos mantidos, cobertura antes)."""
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
        peso = adjacencia(g)[orfaos] @ oh if g.ecount() else np.zeros((len(orfaos), len(manter)))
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
# 5. Escolha de W por método
# ---------------------------------------------------------------------------
def escolher_W(nome, R):
    curva, candidatos = [], []
    memb_km = k_km = None
    if nome == "kmeans":
        memb_km, k_km = detectar("kmeans", None, R.semente, R.X_km)
    for W in GRADE_W:
        g = R.rede(W)
        gigante = len(maior_componente(g)) / R.n
        memb, k = (memb_km, k_km) if nome == "kmeans" else detectar(nome, g, R.semente)
        final, n_grandes, cobertura = consolidar(memb, g, R.S, FRAC_MIN_GRUPO)
        entre = frac_entre_grupos(g, final)
        ok = gigante >= COBERTURA_MIN and n_grandes >= 2 and cobertura >= COBERTURA_MIN
        curva.append({"agrupamento": nome, "W": W, "arestas": g.ecount(),
                      "maior_componente": gigante, "k": k,
                      "grupos_brutos": int(len(np.unique(memb[memb >= 0]))),
                      "grupos_grandes": n_grandes, "cobertura": cobertura,
                      "frac_arestas_entre_grupos": entre, "admissivel": ok})
        candidatos.append((W, final, k))
    adm = [i for i, c in enumerate(curva) if c["admissivel"]]
    if adm:   # menor fração de arestas entre grupos; empate -> maior W
        i = min(adm, key=lambda i: (round(curva[i]["frac_arestas_entre_grupos"], 6), -curva[i]["W"]))
    else:     # nenhum W admissível: o de maior cobertura (registrado em 'admissivel')
        i = max(range(len(curva)), key=lambda i: (curva[i]["cobertura"]
                                                   * curva[i]["maior_componente"]))
    for j, c in enumerate(curva):
        c["escolhido"] = j == i
    W, memb, k = candidatos[i]
    return W, memb, k, curva, curva[i]["admissivel"]


# ---------------------------------------------------------------------------
# 6. Subgrupos
# ---------------------------------------------------------------------------
def subgrupos(nome, R, g, memb):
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


# ---------------------------------------------------------------------------
# 7. Centralidades
# ---------------------------------------------------------------------------
def distancias(g):
    return [1.0 - w + 1e-3 for w in g.es["weight"]]     # aresta forte = caminho curto


def calcular_centralidade(g, nome, memb=None):
    if nome == "forca":
        return np.array(g.strength(weights="weight"))
    if nome == "intermediacao":
        return np.array(g.betweenness(weights=distancias(g)))
    if nome == "proximidade":       # harmônica: funciona com rede desconexa
        return np.array(g.harmonic_centrality(weights=distancias(g)))
    if nome == "autovetor":
        return np.array(g.eigenvector_centrality(weights="weight"))
    if nome == "pagerank":
        return np.array(g.pagerank(weights="weight"))
    if nome == "agrupamento_local":
        return np.array(g.transitivity_local_undirected(mode="zero", weights="weight"))
    if nome == "nucleo":
        return np.array(g.coreness(), dtype=float)
    if nome == "participacao":      # Guimerà & Amaral: quão espalhadas são as ligações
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
    nomes = list(corr.index)
    def custo(trio):
        pares = [abs(corr.loc[a, b]) for a, b in itertools.combinations(trio, 2)]
        return max(pares), np.mean(pares)
    return list(min(itertools.combinations(nomes, 3), key=custo))


# ---------------------------------------------------------------------------
# 8. Previsões
# ---------------------------------------------------------------------------
def metricas(y, pred):
    return {"acuracia": accuracy_score(y, pred),
            "f1_macro": f1_score(y, pred, average="macro"),
            "recall_evadidos": recall_score(y, pred, pos_label=1, zero_division=0),
            "precisao_evadidos": precision_score(y, pred, pos_label=1, zero_division=0),
            "formados_marcados_pct": float(((pred == 1) & (y == 0)).sum() / (y == 0).sum())}


def _taxa(memb, idx_rotulados, y_rotulados, global_):
    soma = np.bincount(memb[idx_rotulados], weights=y_rotulados, minlength=memb.max() + 1)
    cont = np.bincount(memb[idx_rotulados], minlength=memb.max() + 1).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cont[memb] > 0, soma[memb] / cont[memb], global_)


def taxa_por_grupo(memb, R, fora_da_dobra=False):
    """Taxa de evasão de cada aluno pelo grupo dele, só com rótulos do treino.

    fora_da_dobra=True (para usar como medida nos classificadores): o treino é dividido
    em DOBRAS_TAXA partes e a taxa de cada aluno de treino vem só das outras partes; o
    teste usa o treino inteiro. Tirar só o próprio aluno (leave-one-out) vaza o rótulo:
    dentro de um grupo, quem evadiu fica com uma taxa um pouco menor que quem se formou,
    e a árvore aprende essa diferença."""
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
    return (taxa_por_grupo(memb, R)[R.idx_te] > 0.5).astype(int)


def prever_representante(memb, cent, R):
    """Representantes = os N alunos de treino mais centrais de cada grupo."""
    taxa = taxa_por_grupo(memb, R)
    grupos = np.unique(memb)
    afin = np.full((len(R.idx_te), len(grupos)), -np.inf)
    rotulo = np.zeros(len(grupos), dtype=int)
    for j, c in enumerate(grupos):
        membros = R.idx_tr[memb[R.idx_tr] == c]
        if len(membros) == 0:
            continue
        reps = membros[np.argsort(-cent[membros])[:N_REPRESENTANTES]]
        afin[:, j] = R.S[np.ix_(R.idx_te, reps)].mean(axis=1)
        rotulo[j] = int(taxa[membros[0]] > 0.5)
    return rotulo[afin.argmax(axis=1)]


def prever_knn(R, k=K_KNN):
    S_te = R.S[np.ix_(R.idx_te, R.idx_tr)]
    viz = np.argpartition(-S_te, k, axis=1)[:, :k]
    return (R.y_tr[viz].mean(axis=1) > 0.5).astype(int)


def one_hot(v):
    return (v[:, None] == np.unique(v)[None, :]).astype(float)


def medidas_rede(R, g, memb, sub, cents):
    """Medidas por aluno. Estruturais: centralidades, grupo e subgrupo (one-hot).
    Com rótulo: fração ponderada de vizinhos de treino evadidos (o próprio aluno não é
    vizinho de si mesmo) e taxa de evasão do grupo e do subgrupo fora da dobra.
    Rótulos de teste nunca entram."""
    estr = [np.column_stack([np.asarray(cents[n], float) for n in CENTRALIDADES])]
    nomes = {n: [i] for i, n in enumerate(CENTRALIDADES)}
    for rotulo, v in [("grupo", memb), ("subgrupo", sub)]:
        oh = one_hot(v)
        ini = sum(p.shape[1] for p in estr)
        nomes[rotulo] = list(range(ini, ini + oh.shape[1]))
        estr.append(oh)
    Xe = np.hstack(estr)
    Adj = adjacencia(g)
    rotulado = (R.y >= 0).astype(float)
    evadido = (R.y == 1).astype(float)
    num, den = Adj @ evadido, Adj @ rotulado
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


# ---------------------------------------------------------------------------
# Uma rodada
# ---------------------------------------------------------------------------
def homofilia(g, R, n_perm=200):
    """Arestas entre alunos de treino: fração com o mesmo desfecho, comparada com a
    mesma fração após embaralhar os rótulos (z), e assortatividade nominal."""
    el = np.array(g.get_edgelist())
    el = el[(el[:, 0] < R.n_tr) & (el[:, 1] < R.n_tr)]
    obs = float((R.y_tr[el[:, 0]] == R.y_tr[el[:, 1]]).mean())
    gerador = np.random.default_rng(R.semente)
    nulo = []
    for _ in range(n_perm):
        p = gerador.permutation(R.y_tr)
        nulo.append((p[el[:, 0]] == p[el[:, 1]]).mean())
    gtr = g.subgraph(range(R.n_tr))
    return {"homofilia": obs, "homofilia_acaso": float(np.mean(nulo)),
            "homofilia_z": float((obs - np.mean(nulo)) / (np.std(nulo) + 1e-12)),
            "assortatividade_desfecho": gtr.assortativity_nominal(types=R.y_tr.tolist(),
                                                                   directed=False)}


def uma_rodada(args):
    rep, semente, caminho = args
    t_rodada = time.time()
    R = Rodada(semente, caminho)
    linhas, particoes, curvas, importancias = [], [], [], []
    base_id = {"rep": rep, "semente": semente}

    def registrar(familia, agrupamento, regra, classificador, pred, segundos, **extra):
        nome = (f"{classificador} | {regra}" if classificador != "-"
                else f"{agrupamento} | {regra}")
        linhas.append({**base_id, "metodo": nome, "familia": familia,
                       "agrupamento": agrupamento, "regra": regra,
                       "classificador": classificador, **metricas(R.y_te, pred),
                       "segundos": round(segundos, 2), **extra})

    # versão A e referências
    X_tr, X_te = R.X[R.idx_tr], R.X[R.idx_te]
    for nome_c, modelo in classificadores(semente).items():
        t = time.time()
        modelo.fit(X_tr, R.y_tr)
        registrar("classificador", "-", "A", nome_c, modelo.predict(X_te), time.time() - t,
                  versao="A", n_medidas=X_tr.shape[1])
    t = time.time()
    registrar("referencia", "knn", "referencia", "-", prever_knn(R), time.time() - t)
    registrar("referencia", "maioria", "referencia", "-",
              np.full(len(R.y_te), int(R.y_tr.mean() > 0.5)), 0.0)

    for nome in AGRUPAMENTOS:
        t = time.time()
        W, memb, k, curva, admissivel = escolher_W(nome, R)
        g = R.rede(W)
        sub = subgrupos(nome, R, g, memb)
        t_agrup = time.time() - t
        for c in curva:
            curvas.append({**base_id, **c})
        t = time.time()
        cents = centralidades_da_particao(R, W, g, memb, CENTRALIDADES)
        t_cent = time.time() - t
        corr = spearmanr(np.column_stack([cents[n] for n in CENTRALIDADES])).statistic
        info = {"W": W, "k": k, "n_grupos": int(memb.max() + 1),
                "n_subgrupos": int(sub.max() + 1), "W_admissivel": admissivel}
        particoes.append({
            **base_id, "agrupamento": nome, **info,
            "frac_arestas_entre_grupos": frac_entre_grupos(g, memb),
            "frac_arestas_entre_subgrupos": frac_entre_grupos(g, sub),
            "modularidade": g.modularity(memb.tolist(), weights="weight"),
            "arestas": g.ecount(), "grau_medio": 2 * g.ecount() / R.n,
            "maior_componente": len(maior_componente(g)) / R.n,
            "menor_grupo_pct": float(np.bincount(memb).min() / R.n),
            "taxa_evasao_min_grupo": float(np.min([R.y_tr[memb[R.idx_tr] == c].mean()
                                                   for c in np.unique(memb)])),
            "taxa_evasao_max_grupo": float(np.max([R.y_tr[memb[R.idx_tr] == c].mean()
                                                   for c in np.unique(memb)])),
            "corr_max_centralidades": float(np.max(np.abs(corr[np.triu_indices(3, 1)]))),
            **homofilia(g, R), "segundos_agrupamento": round(t_agrup, 2),
            "segundos_centralidades": round(t_cent, 2)})

        registrar("agrupamento", nome, "grupo", "-", prever_por_grupo(memb, R), t_agrup, **info)
        registrar("agrupamento", nome, "subgrupo", "-", prever_por_grupo(sub, R), t_agrup, **info)
        for n_c in CENTRALIDADES:
            registrar("representante", nome, f"rep. {n_c}", "-",
                      prever_representante(memb, cents[n_c], R), t_agrup + t_cent, **info)

        # versão B
        Xe, nomes_e, Xr, nomes_r = medidas_rede(R, g, memb, sub, cents)
        variantes = [("estrutural", np.hstack([R.X, Xe]))]
        if USAR_MEDIDAS_COM_ROTULO:
            variantes.append(("com rotulo", np.hstack([R.X, Xe, Xr])))
        for variante, XB in variantes:
            for nome_c, modelo in classificadores(semente).items():
                t = time.time()
                modelo.fit(XB[R.idx_tr], R.y_tr)
                registrar("classificador", nome, f"B {nome} {variante}", nome_c,
                          modelo.predict(XB[R.idx_te]), time.time() - t,
                          versao=f"B {variante}", n_medidas=XB.shape[1], **info)
                if nome_c == "random_forest" and variante == variantes[-1][0]:
                    p = R.X.shape[1]
                    cols = dict(R.grupos_X)
                    cols.update({n: [p + i for i in c] for n, c in nomes_e.items()})
                    cols.update({n: [p + Xe.shape[1] + i for i in c] for n, c in nomes_r.items()})
                    imp = importancia_permutacao(modelo, XB[R.idx_te], R.y_te, cols, semente,
                                                 IMPORTANCIA_REPETICOES)
                    for medida, queda in imp.items():
                        importancias.append({**base_id, "agrupamento": nome,
                                             "variante": variante, "medida": medida,
                                             "tipo": "atributo" if medida in R.grupos_X else "rede",
                                             "queda_acuracia": queda})

    seg = round(time.time() - t_rodada, 1)
    for p in particoes:
        p["segundos_rodada"] = seg
    return linhas, particoes, curvas, importancias


# ---------------------------------------------------------------------------
# Diagnóstico das centralidades
# ---------------------------------------------------------------------------
def diagnostico(sementes, caminho, saida):
    mats = []
    for s in sementes:
        R = Rodada(int(s), caminho)
        for nome in AGRUPAMENTOS:
            W, memb, *_ = escolher_W(nome, R)
            g = R.rede(W)
            c = centralidades_da_particao(R, W, g, memb, CANDIDATAS)
            df = pd.DataFrame(c)
            mats.append(df.corr(method="spearman"))
            print(f"semente {s} | {nome}: W = {W}")
    media = sum(mats) / len(mats)
    media.round(3).to_csv(saida)
    trio = escolher_trio(media)
    print(media.round(2).to_string())
    print("trio menos correlacionado:", trio)
    return media, trio


def ler_sementes(caminho, n):
    return np.loadtxt(caminho, comments="#", dtype=int)[:n]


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
    print(f"{len(tarefas)} rodadas a rodar ({len(feitas)} já gravadas)")

    def gravar(saida):
        for dados, arq in zip(saida, ["resultados.csv", "particoes.csv", "curva_W.csv",
                                      "importancia.csv"]):
            if dados:
                pd.DataFrame(dados).to_csv(caminho(arq), mode="a", index=False,
                                           header=not os.path.exists(caminho(arq)))
        res = pd.DataFrame(saida[0]).set_index("metodo")["acuracia"]
        part = pd.DataFrame(saida[1]).set_index("agrupamento")
        print(f"rodada {saida[0][0]['rep']:3d} | {part['segundos_rodada'].iloc[0]}s | "
              f"RF A {res['random_forest | A']:.3f} | "
              + " | ".join(f"{n} W={part.loc[n, 'W']} G={part.loc[n, 'n_grupos']} "
                           f"grupo {res[n + ' | grupo']:.3f}" for n in AGRUPAMENTOS))

    if a.processos > 1:
        with Pool(a.processos) as pool:
            for s in pool.imap_unordered(uma_rodada, tarefas):
                gravar(s)
    else:
        for t in tarefas:
            gravar(uma_rodada(t))


if __name__ == "__main__":
    main()
