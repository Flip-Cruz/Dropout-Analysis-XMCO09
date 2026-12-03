"""
Preparação dos dados — artigo final XMCO09 (evasão em redes de similaridade)

Uso:
  python preparar_dados.py data.csv          -> gera dados_preparados.csv e dicionario_dados.csv
  base = carregar_base("data.csv")
  treino, teste = dividir_estratificado(base, semente)
  disc = Discretizador().ajustar(treino)    # cortes aprendidos SÓ no treino
  A_treino, A_teste = disc.transformar(treino), disc.transformar(teste)
  S = similaridade_m3(A_treino, A_treino, disc)   # matriz N x N em [0, 1]
"""

import sys
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Vetor de características
# ---------------------------------------------------------------------------
RENOMEAR = {
    "Curricular units 1st sem (approved)": "aprovadas_1sem",
    "Curricular units 1st sem (grade)": "nota_1sem",
    "Curricular units 1st sem (enrolled)": "inscritas_1sem",
    "Curricular units 1st sem (evaluations)": "avaliacoes_1sem",
    "Tuition fees up to date": "mensalidade_em_dia",
    "Scholarship holder": "bolsista",
    "Debtor": "devedor",
    "Age at enrollment": "idade_ingresso",
    "Gender": "genero",
    "Course": "curso",
    "Application mode": "modo_candidatura",
    "Admission grade": "nota_admissao",
    "Daytime/evening attendance": "turno_diurno",
    "Displaced": "deslocado",
    # fora da similaridade (coorte de ingresso)
    "Unemployment rate": "macro_desemprego",
    "Inflation rate": "macro_inflacao",
    "GDP": "macro_pib",
}

ATRIBUTOS = [
    "aprovadas_1sem", "nota_1sem", "inscritas_1sem", "avaliacoes_1sem",
    "mensalidade_em_dia", "bolsista", "devedor",
    "idade_ingresso", "genero", "curso", "modo_candidatura",
    "nota_admissao", "turno_diurno", "deslocado",
]
NOMINAIS = ["curso", "modo_candidatura"]                       # distância 0/1
BINARIOS = ["mensalidade_em_dia", "bolsista", "devedor",
            "genero", "turno_diurno", "deslocado"]             # já são 0/1
NUMERICOS = ["aprovadas_1sem", "nota_1sem", "inscritas_1sem",
             "avaliacoes_1sem", "idade_ingresso", "nota_admissao"]  # discretizar
CLASSE_ZERO = ["aprovadas_1sem", "nota_1sem"]   # 0 = "sem aprovação", classe própria

N_QUANTIS = 10          # até 10 classes por atributo numérico
FREQ_MIN_NOMINAL = 0.02  # categorias < 2% do treino viram "outros"
DOMINANCIA_MIN = 0.50    # valor mínimo com > 50% vira classe própria


def carregar_base(caminho):
    """Lê o CSV da UCI (sep=';'), mantém só Dropout/Graduate e os 14 atributos."""
    df = pd.read_csv(caminho, sep=";", encoding="utf-8-sig")
    df.columns = [c.strip().replace("\t", "") for c in df.columns]
    df["id_aluno"] = np.arange(len(df))          # linha original, para rastrear
    df = df[df["Target"] != "Enrolled"].copy()
    df = df.rename(columns=RENOMEAR)
    df["evadiu"] = (df["Target"] == "Dropout").astype(int)
    colunas = ["id_aluno"] + ATRIBUTOS + ["macro_desemprego", "macro_inflacao",
                                          "macro_pib", "Target", "evadiu"]
    return df[colunas].rename(columns={"Target": "desfecho"}).reset_index(drop=True)


def dividir_estratificado(base, semente, frac_teste=0.20):
    """80/20 dentro de cada classe, como no quadro da consultoria."""
    gerador = np.random.default_rng(semente)
    idx_teste = []
    for _, grupo in base.groupby("evadiu"):
        n_teste = int(round(len(grupo) * frac_teste))
        idx_teste.extend(gerador.choice(grupo.index.values, n_teste, replace=False))
    teste = base.loc[sorted(idx_teste)]
    treino = base.drop(index=teste.index)
    return treino.reset_index(drop=True), teste.reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Discretização (ajustada no treino, aplicada no teste)
# ---------------------------------------------------------------------------
class Discretizador:
    """Converte os 14 atributos em classes inteiras 0..k-1.

    numéricos -> classe própria para 0 (aprovadas/nota) ou para o mínimo dominante,
                 resto em até 10 quantis do treino (ordinal)
    nominais  -> categorias com >= 2% do treino; demais = "outros" (0/1)
    binários  -> mantidos
    """

    def ajustar(self, treino):
        self.cortes, self.especial, self.categorias, self.niveis = {}, {}, {}, {}
        for col in NUMERICOS:
            x = treino[col].to_numpy(dtype=float)
            if col in CLASSE_ZERO:
                especial = 0.0
            else:
                minimo = x.min()
                especial = minimo if np.mean(x == minimo) > DOMINANCIA_MIN else None
            resto = x if especial is None else x[x != especial]
            qs = np.quantile(resto, np.linspace(0, 1, N_QUANTIS + 1)[1:-1])
            cortes = np.unique(qs)
            self.cortes[col], self.especial[col] = cortes, especial
            self.niveis[col] = len(cortes) + 1 + (especial is not None)
        for col in NOMINAIS:
            freq = treino[col].value_counts(normalize=True)
            self.categorias[col] = sorted(freq[freq >= FREQ_MIN_NOMINAL].index.tolist())
            self.niveis[col] = len(self.categorias[col]) + 1   # +1 = "outros"
        for col in BINARIOS:
            self.niveis[col] = 2
        return self

    def transformar(self, df):
        saida = pd.DataFrame(index=df.index)
        for col in NUMERICOS:
            x = df[col].to_numpy(dtype=float)
            esp, cortes = self.especial[col], self.cortes[col]
            classe = np.searchsorted(cortes, x, side="right")
            if esp is not None:
                classe = np.where(x == esp, 0, classe + 1)
            saida[col] = classe
        for col in NOMINAIS:
            mapa = {c: i for i, c in enumerate(self.categorias[col])}
            saida[col] = df[col].map(mapa).fillna(len(mapa)).astype(int)
        for col in BINARIOS:
            saida[col] = df[col].astype(int)
        return saida[ATRIBUTOS].to_numpy(dtype=np.int16)

    def eh_nominal(self):
        return np.array([c in NOMINAIS for c in ATRIBUTOS])

    def escala(self):
        """Divisor de |a - b| para cada atributo ordinal (k - 1)."""
        return np.array([max(self.niveis[c] - 1, 1) for c in ATRIBUTOS], dtype=np.float32)


# ---------------------------------------------------------------------------
# 3. Similaridade M3 sem pesos
# ---------------------------------------------------------------------------
def similaridade_m3(A, B, disc):
    """S[i, j] = 1 - média das distâncias por atributo, em [0, 1].

    ordinal: |a - b| / (k - 1)    nominal: 0 se igual, 1 se diferente
    Todos os 14 atributos com o mesmo peso (decisão de 12/11).
    """
    nominal, escala = disc.eh_nominal(), disc.escala()
    soma = np.zeros((A.shape[0], B.shape[0]), dtype=np.float32)
    for k in range(A.shape[1]):
        a, b = A[:, k][:, None], B[:, k][None, :]
        if nominal[k]:
            soma += (a != b)
        else:
            soma += np.abs(a - b).astype(np.float32) / escala[k]
    return 1.0 - soma / A.shape[1]


# ---------------------------------------------------------------------------
# 4. Saídas: base preparada, dicionário e checagem rápida
# ---------------------------------------------------------------------------
NOMES_CURSO = {
    33: "Tecnologias de Produção de Biocombustíveis", 171: "Design de Animação e Multimídia",
    8014: "Serviço Social (noturno)", 9003: "Agronomia", 9070: "Design de Comunicação",
    9085: "Enfermagem Veterinária", 9119: "Engenharia Informática", 9130: "Equinocultura",
    9147: "Gestão", 9238: "Serviço Social", 9254: "Turismo", 9500: "Enfermagem",
    9556: "Higiene Oral", 9670: "Gestão de Publicidade e Marketing",
    9773: "Jornalismo e Comunicação", 9853: "Educação Básica", 9991: "Gestão (noturno)",
}
NOMES_MODO = {
    1: "1ª fase - contingente geral", 2: "Portaria 612/93",
    5: "1ª fase - contingente especial (Açores)", 7: "Titulares de outros cursos superiores",
    10: "Portaria 854-B/99", 15: "Estudante internacional (licenciatura)",
    16: "1ª fase - contingente especial (Madeira)", 17: "2ª fase - contingente geral",
    18: "3ª fase - contingente geral", 26: "Portaria 533-A/99, alínea b2 (plano diferente)",
    27: "Portaria 533-A/99, alínea b3 (outra instituição)", 39: "Maiores de 23 anos",
    42: "Transferência", 43: "Mudança de curso", 44: "Diploma de especialização tecnológica",
    51: "Mudança de instituição/curso", 53: "Diploma de ciclo curto",
    57: "Mudança de instituição/curso (internacional)",
}

DICIONARIO = [
    # coluna, grupo, tipo na similaridade, descrição, codificação original
    ("aprovadas_1sem", "Acadêmico", "ordinal (0 = classe própria + até 10 quantis)", "Unidades curriculares aprovadas no 1º semestre", "inteiro"),
    ("nota_1sem", "Acadêmico", "ordinal (0 = 'sem aprovação' + até 10 quantis)", "Média das notas no 1º semestre", "0 a 20; 0 ocorre exatamente quando aprovadas = 0"),
    ("inscritas_1sem", "Acadêmico", "ordinal (até 10 quantis)", "Unidades curriculares inscritas no 1º semestre", "inteiro"),
    ("avaliacoes_1sem", "Acadêmico", "ordinal (até 10 quantis)", "Avaliações realizadas no 1º semestre", "inteiro"),
    ("mensalidade_em_dia", "Socioeconômico", "binário", "Mensalidades em dia (momento da medição não informado)", "1 = sim, 0 = não"),
    ("bolsista", "Socioeconômico", "binário", "Bolsista (momento da medição não informado)", "1 = sim, 0 = não"),
    ("devedor", "Socioeconômico", "binário", "Devedor (momento da medição não informado)", "1 = sim, 0 = não"),
    ("idade_ingresso", "Demográfico", "ordinal (até 10 quantis)", "Idade no ingresso", "anos"),
    ("genero", "Demográfico", "binário", "Gênero", "1 = masculino, 0 = feminino"),
    ("curso", "Acadêmico (ingresso)", "nominal (< 2% do treino = 'outros')", "Curso", "código UCI (ver aba de códigos)"),
    ("modo_candidatura", "Acadêmico (ingresso)", "nominal (< 2% do treino = 'outros')", "Modo de candidatura", "código UCI (ver aba de códigos)"),
    ("nota_admissao", "Acadêmico (ingresso)", "ordinal (até 10 quantis)", "Nota de admissão", "0 a 200"),
    ("turno_diurno", "Demográfico", "binário", "Turno", "1 = diurno, 0 = noturno"),
    ("deslocado", "Demográfico", "binário", "Mora fora da cidade de origem", "1 = sim, 0 = não"),
    ("macro_desemprego", "Coorte (fora)", "não entra", "Taxa de desemprego (%) do ano de ingresso", "real"),
    ("macro_inflacao", "Coorte (fora)", "não entra", "Taxa de inflação (%) do ano de ingresso", "real"),
    ("macro_pib", "Coorte (fora)", "não entra", "PIB do ano de ingresso", "real"),
    ("evadiu", "Rótulo", "não entra", "Desfecho binário", "1 = Dropout, 0 = Graduate"),
]


def checagem(base):
    """Roda uma divisão (semente 1) e um kNN com M3 só para ver se tudo encaixa."""
    treino, teste = dividir_estratificado(base, semente=1)
    disc = Discretizador().ajustar(treino)
    A_tr, A_te = disc.transformar(treino), disc.transformar(teste)
    S = similaridade_m3(A_te, A_tr, disc)
    vizinhos = np.argsort(-S, axis=1)[:, :15]
    voto = treino["evadiu"].to_numpy()[vizinhos].mean(axis=1) > 0.5
    acuracia = (voto == teste["evadiu"].to_numpy()).mean()
    print(f"treino {len(treino)} | teste {len(teste)} | "
          f"evadidos no teste {teste['evadiu'].mean():.1%}")
    print("classes por atributo:", {c: disc.niveis[c] for c in ATRIBUTOS})
    print("curso mantido:", disc.categorias["curso"])
    print(f"kNN-15 com M3 (semente 1): acurácia no teste = {acuracia:.3f}")


if __name__ == "__main__":
    caminho = sys.argv[1] if len(sys.argv) > 1 else "data.csv"
    base = carregar_base(caminho)
    base.to_csv("dados_preparados.csv", index=False, encoding="utf-8")
    dic = pd.DataFrame(DICIONARIO, columns=["coluna", "grupo", "tipo_na_similaridade",
                                            "descricao", "codificacao"])
    dic.to_csv("dicionario_dados.csv", index=False, encoding="utf-8")
    codigos = pd.concat([
        pd.DataFrame({"variavel": "curso", "codigo": list(NOMES_CURSO), "nome": list(NOMES_CURSO.values())}),
        pd.DataFrame({"variavel": "modo_candidatura", "codigo": list(NOMES_MODO), "nome": list(NOMES_MODO.values())}),
    ])
    codigos["n_alunos"] = [int(base.loc[:, v].eq(c).sum()) for v, c in zip(codigos.variavel, codigos.codigo)]
    codigos.to_csv("codigos_uci.csv", index=False, encoding="utf-8")
    print(f"base preparada: {base.shape[0]} alunos, {len(ATRIBUTOS)} atributos "
          f"({base['evadiu'].sum()} evadidos, {(1 - base['evadiu']).sum()} formados)")
    checagem(base)
