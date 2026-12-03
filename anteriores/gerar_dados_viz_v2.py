"""Gera dados_viz.json: uma rodada real (semente da linha 1 de seeds.txt) para a visualização."""
import os, sys  # versão arquivada: rode a partir da pasta principal (python anteriores/<script>.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json, random
import numpy as np, pandas as pd
from experimento_v2_redes import *
from preparar_dados import NOMES_CURSO

SEM = int(np.loadtxt("seeds.txt", comments="#", dtype=int)[0])
res = pd.read_csv("anteriores/resultados_v1_v2/resultados_redes.csv")
par = res[res.semente == SEM].groupby("agrupamento").parametro.first().to_dict()

treino, teste, disc, A_tr, S_tr, S_te = preparar_rodada(SEM, "data.csv")
y_tr, y_te = treino.evadiu.to_numpy(), teste.evadiu.to_numpy()
g = grafo_knn(S_tr); P = ligar_novos(S_te); X_km = matriz_kmeans(A_tr, disc)

# layout só para o desenho: Fruchterman-Reingold com arestas dentro das comunidades do Leiden reforçadas
random.seed(SEM)
p_l = par.get("leiden")
memb_l = agrupar("leiden", g, S_tr, X_km, SEM, float(p_l))
el0 = np.array(g.get_edgelist()); w0 = np.array(g.es["weight"])
mesma = memb_l[el0[:, 0]] == memb_l[el0[:, 1]]
random.seed(SEM)
lay = np.array(g.layout_fruchterman_reingold(weights=(w0 * np.where(mesma, 3, 0.5)).tolist(), niter=1000).coords)
lay = (lay - lay.min(0)) / (lay.max(0) - lay.min(0))
xy = np.round(lay * 1000).astype(int)

def perfil(idx):
    t = treino.iloc[idx]
    return {"idade": float(t.idade_ingresso.median()), "bolsista": round(float(t.bolsista.mean()), 2),
            "noturno": round(float(1 - t.turno_diurno.mean()), 2),
            "mensalidade": round(float(t.mensalidade_em_dia.mean()), 2),
            "aprovadas": float(t.aprovadas_1sem.median()), "nota": round(float(t.nota_1sem.median()), 1)}

metodos = {}
for nome in ["leiden", "infomap", "espectral"]:
    p = par.get(nome); p = None if pd.isna(p) else (int(p) if nome == "espectral" else float(p))
    rot = agrupar(nome, g, S_tr, X_km, SEM, p)
    rotulo = rotular_grupos(rot, y_tr)
    grupos, obs, esp = afinidade_modularidade(P, g, rot)
    dq = obs - esp
    reps = representantes(g, rot, "forca")
    afin_rep = np.column_stack([S_te[:, reps[c]].mean(axis=1) for c in grupos])
    pred_af = np.array([rotulo[c] for c in grupos[dq.argmax(1)]])
    pred_rep = np.array([rotulo[c] for c in grupos[afin_rep.argmax(1)]])
    gs = []
    for c in grupos:
        m = np.flatnonzero(rot == c)
        gs.append({"id": int(c), "n": int(len(m)), "evad": round(float(y_tr[m].mean()), 3),
                   "rotulo": rotulo[c], "reps": reps[c][:5].tolist(),
                   "cx": int(xy[m, 0].mean()), "cy": int(xy[m, 1].mean()), **perfil(m)})
    alunos = []
    for i in range(len(teste)):
        top = np.argsort(-dq[i])[:6]
        alunos.append({"top": [[int(grupos[t]), round(float(obs[i, t]), 3), round(float(esp[i, t]), 3)] for t in top],
                       "esc": int(grupos[dq[i].argmax()]), "escRep": int(grupos[afin_rep[i].argmax()]),
                       "simRep": round(float(afin_rep[i].max()), 3),
                       "pa": int(pred_af[i]), "pr": int(pred_rep[i])})
    metodos[nome] = {"param": p, "memb": rot.tolist(), "grupos": gs, "alunos": alunos,
                     "Q": round(g.modularity(rot.tolist(), weights="weight"), 3),
                     "acc_af": round(float((pred_af == y_te).mean()), 3),
                     "acc_rep": round(float((pred_rep == y_te).mean()), 3)}

r = passeio_aleatorio(P, g)
pred_pp = ((r @ y_tr) > 0.5).astype(int)
viz = np.argsort(-S_te, axis=1)[:, :15]
pred_knn = (y_tr[viz].mean(1) > 0.5).astype(int)
NOMES_MODO_CURTO = {1: "1ª fase geral", 39: "Maiores de 23", 43: "Mudança de curso", 44: "Diploma tecnológico",
                    7: "Outro curso superior", 17: "2ª fase geral", 18: "3ª fase geral", 42: "Transferência",
                    51: "Mudança instituição/curso", 53: "Ciclo curto", 15: "Internacional", 16: "Madeira",
                    5: "Açores", 2: "Portaria 612/93", 10: "Portaria 854-B/99", 26: "Portaria b2", 27: "Portaria b3", 57: "Mudança (intern.)"}
teste_out = []
for i, (_, t) in enumerate(teste.iterrows()):
    nb = viz[i]
    pos = (xy[nb] * S_te[i, nb][:, None]).sum(0) / S_te[i, nb].sum()
    top_pp = np.argsort(-r[i])[:40]
    teste_out.append({"y": int(y_te[i]), "x": int(pos[0]), "yy": int(pos[1]),
        "nb": nb.tolist(), "ns": np.round(S_te[i, nb], 3).tolist(),
        "pp": top_pp.tolist(), "pm": np.round(r[i, top_pp] / r[i, top_pp].max(), 3).tolist(),
        "ppEvad": round(float(r[i] @ y_tr), 3), "ppPred": int(pred_pp[i]), "knnPred": int(pred_knn[i]),
        "a": {"idade": int(t.idade_ingresso), "curso": NOMES_CURSO.get(int(t.curso), str(t.curso)),
              "modo": NOMES_MODO_CURTO.get(int(t.modo_candidatura), str(t.modo_candidatura)),
              "admissao": round(float(t.nota_admissao), 1), "inscritas": int(t.inscritas_1sem),
              "aprovadas": int(t.aprovadas_1sem), "nota": round(float(t.nota_1sem), 1),
              "mensalidade": int(t.mensalidade_em_dia), "bolsista": int(t.bolsista), "devedor": int(t.devedor),
              "diurno": int(t.turno_diurno), "genero": int(t.genero), "deslocado": int(t.deslocado)}})
el = np.array(g.get_edgelist())
dados = {"semente": SEM, "nos": xy.tolist(), "y": y_tr.tolist(), "arestas": el.tolist(),
         "metodos": metodos, "teste": teste_out,
         "acc": {"passeio": round(float((pred_pp == y_te).mean()), 3), "knn": round(float((pred_knn == y_te).mean()), 3)}}
json.dump(dados, open("dados_viz.json", "w"), separators=(",", ":"))
print({k: (v["param"], len(v["grupos"]), v["acc_af"], v["acc_rep"], v["Q"]) for k, v in metodos.items()}, dados["acc"])
print(res[res.semente == SEM].set_index("metodo")[["acuracia"]].round(3).T.to_string())
