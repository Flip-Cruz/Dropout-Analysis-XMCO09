"""Perfis dos grupos do Infomap (critério 5%) e estabilidade entre rodadas.

Refaz a partição do Infomap das primeiras N rodadas (o mesmo W escolhido no experimento,
lido de <pasta>/agrupamentos.csv), confere com o ARI gravado, mede o ARI entre as
partições de rodadas diferentes e descreve os grupos da primeira rodada.

   python perfis_grupos.py --pasta resultados_lab --n 10
Saídas em <pasta>/analise/: perfis_grupos.csv e perfis_estabilidade.csv
"""
import argparse, itertools, os
import numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score
import experimento as E
from preparar_dados import carregar_base, NOMES_CURSO

p = argparse.ArgumentParser()
p.add_argument("--pasta", default="resultados_lab"); p.add_argument("--n", type=int, default=10)
p.add_argument("--dados", default="data.csv"); p.add_argument("--sementes", default="seeds.txt")
a = p.parse_args()
ag = pd.read_csv(os.path.join(a.pasta, "agrupamentos.csv"))
parts = {}
for s in map(int, E.ler_sementes(a.sementes, a.n)):
    R = E.Rodada(s, a.dados)
    lin = ag[(ag.particao == "infomap (5%)") & (ag.semente == s)].iloc[0]
    g = R.rede(float(lin.W))
    memb, _ = E.detectar("infomap", g, s)
    final, _, _ = E.consolidar(memb, g, R.S, E.FRAC_MIN_GRUPO)
    ari = adjusted_rand_score(R.y_real, final)
    print(f"semente {s}: W={lin.W} grupos={final.max() + 1} ARI={ari:.4f} (gravado {lin.ari:.4f})", flush=True)
    ids = np.r_[R.treino["id_aluno"].values, R.teste["id_aluno"].values]
    parts[s] = pd.Series(final, index=ids).sort_index()

aris = [adjusted_rand_score(parts[x].values, parts[y].values) for x, y in itertools.combinations(parts, 2)]
os.makedirs(os.path.join(a.pasta, "analise"), exist_ok=True)
pd.DataFrame({"ari_entre_rodadas": aris}).describe().to_csv(os.path.join(a.pasta, "analise", "perfis_estabilidade.csv"))
print(f"ARI entre rodadas: média {np.mean(aris):.3f} | mín {np.min(aris):.3f} | máx {np.max(aris):.3f}")

base = carregar_base(a.dados).set_index("id_aluno")
primeira = parts[next(iter(parts))]
b = base.loc[primeira.index]
def perfil(m):
    d = b[m]; top = d.curso.value_counts(normalize=True).head(2)
    return {"n": len(d), "pct": len(d) / len(b), "evasao": d.evadiu.mean(), "aprov": d.aprovadas_1sem.mean(),
            "zero_aprov": (d.aprovadas_1sem == 0).mean(), "noturno": 1 - d.turno_diurno.mean(),
            "mens_dia": d.mensalidade_em_dia.mean(), "devedor": d.devedor.mean(), "bolsista": d.bolsista.mean(),
            "idade": d.idade_ingresso.mean(), "masc": d.genero.mean(),
            "cursos": "; ".join(f"{NOMES_CURSO.get(k, k)} {v:.0%}" for k, v in top.items())}
linhas = [{"grupo": str(gr), **perfil((primeira == gr).values)} for gr in sorted(primeira.unique())]
linhas.append({"grupo": "todos", **perfil(np.ones(len(b), bool))})
pd.DataFrame(linhas).to_csv(os.path.join(a.pasta, "analise", "perfis_grupos.csv"), index=False)
print(pd.DataFrame(linhas).round(2).to_string(index=False))
