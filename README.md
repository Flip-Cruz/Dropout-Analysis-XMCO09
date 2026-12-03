# Redes de similaridade de atributos na previsão da evasão acadêmica

Código, dados, sementes e resultados do artigo final de XMCO09 – Ciência de Redes (UNIFEI, 2026).

O trabalho avalia se uma rede de similaridade construída a partir dos atributos dos estudantes ajuda a prever se um estudante vai evadir ou se formar, ao fim do primeiro semestre, em comparação com classificadores tradicionais. A comparação é feita em três planejamentos fatoriais, repetidos com 100 sementes verdadeiramente aleatórias e a mesma divisão entre treino e teste para todos os métodos.

## Dados

`data.csv` é a base *Predict Students' Dropout and Academic Success* (Realinho et al., 2022), disponível no UCI Machine Learning Repository (https://doi.org/10.24432/C5MC89), sob licença CC BY 4.0. São 4.424 estudantes de 17 cursos de um instituto politécnico português. O experimento exclui os estudantes ainda matriculados (*Enrolled*), o que deixa 3.630 estudantes, e usa 14 atributos de ingresso e do 1º semestre.

## Estrutura

| Arquivo ou pasta | Conteúdo |
|---|---|
| `preparar_dados.py` | Leitura da base, divisão 80/20 por classe, discretização (ajustada só no treino) e similaridade M3 |
| `experimento.py` | Experimento completo (v4): rede com limiar W, detecção de comunidades, agrupamentos tradicionais, regras de previsão pela rede, classificadores e complemento A × B |
| `analise.py` | Médias, dispersão, intervalo de confiança pareado corrigido (Nadeau e Bengio), Wilcoxon com Holm, vereditos e comparação entre versões |
| `figuras_artigo.py` | Figuras do artigo |
| `perfis_grupos.py` | Tabela de perfis dos grupos do Infomap e estabilidade entre rodadas |
| `remover_sementes.py` | Move para `removidas/` as rodadas de sementes que não estão mais em `seeds.txt` |
| `rodar_lab.sh` | Execução das 100 rodadas em paralelo no servidor, com registro do ambiente |
| `seeds.txt` | As 100 sementes (linha r = rodada r) |
| `experimento_100rodadas.ipynb` | Notebook executado com os resultados das 100 rodadas |
| `requirements.txt`, `environment.yml` | Dependências (pip ou conda) |
| `resultados_lab/` | Saídas das 100 rodadas: `resultados.csv`, `agrupamentos.csv`, `curva_W.csv`, `roc.csv`, `importancia.csv`, `cotovelo.csv`, `log.txt`, `ambiente.txt` e a pasta `analise/` com as tabelas de comparação |
| `anteriores/` | Código e resultados das versões v1 a v3, usados na comparação entre versões |

## Sementes

As 100 sementes são inteiros verdadeiramente aleatórios entre 9.999 e 999.999, gerados no random.org e fixados antes das rodadas oficiais. O cabeçalho de `seeds.txt` registra o sorteio original e a substituição, em 03/12/2026, das 2 sementes que tinham ficado abaixo de 9.999 por um novo sorteio na mesma faixa. A semente de cada rodada define a divisão entre treino e teste e alimenta os geradores pseudoaleatórios das bibliotecas.

## Como executar

```bash
# ambiente (uma das duas opções)
conda env create -f environment.yml && conda activate evasao
python -m pip install -r requirements.txt

# experimento: 100 rodadas; retoma de onde parou se for interrompido
python experimento.py --n-rep 100 --processos 4 --pasta resultados

# análise estatística e comparação entre versões
python analise.py --pasta resultados

# figuras e tabela de perfis
python figuras_artigo.py --pasta resultados --saida figs
python perfis_grupos.py --pasta resultados
```

No servidor, `bash rodar_lab.sh teste` roda 1 rodada para conferência, e `nohup bash rodar_lab.sh 36 &` roda as 100 rodadas com 36 processos, executa a análise e compacta a pasta de resultados.

Cada rodada é determinística dada a semente: as métricas não mudam entre execuções, apenas os tempos.

## Ambiente dos resultados publicados

Os resultados de `resultados_lab/` foram obtidos em um servidor com Intel Xeon Silver 4316 (20 núcleos físicos, 40 *threads*), 124 GiB de RAM e Rocky Linux 9.7, com Python 3.12.16, python-igraph 1.0.0, scikit-learn 1.9.1, NumPy 2.5.5, SciPy 1.18.0, pandas 3.1.2 e Matplotlib 3.11.2. A lista completa de pacotes está em `resultados_lab/ambiente.txt`.

## Uso de inteligência artificial

Os comentários do código e parte da estruturação dos arquivos foram feitos com auxílio de ferramentas de inteligência artificial.