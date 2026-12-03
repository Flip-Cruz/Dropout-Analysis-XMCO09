"""
   python remover_sementes.py --pasta resultados_lab
"""
import argparse, os
import numpy as np, pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--pasta", default="resultados_lab")
p.add_argument("--sementes", default="seeds.txt")
a = p.parse_args()
validas = set(np.loadtxt(a.sementes, comments="#", dtype=int).tolist())
os.makedirs(os.path.join(a.pasta, "removidas"), exist_ok=True)
for nome in ["resultados", "agrupamentos", "curva_W", "roc", "importancia", "cotovelo"]:
    arq = os.path.join(a.pasta, nome + ".csv")
    if not os.path.exists(arq):
        continue
    df = pd.read_csv(arq)
    fora = ~df["semente"].isin(validas)
    if fora.any():
        df[fora].to_csv(os.path.join(a.pasta, "removidas", nome + ".csv"), index=False)
        df[~fora].to_csv(arq, index=False)
    print(f"{nome}: {int(fora.sum())} linhas removidas (sementes {sorted(df.loc[fora, 'semente'].unique().tolist())})")
