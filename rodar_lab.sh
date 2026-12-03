#!/usr/bin/env bash

set -e
cd "$(dirname "$0")"
# Núcleos contados ANTES de limitar as threads: o nproc obedece a OMP_NUM_THREADS e
# devolveria 1 (era o que acontecia na primeira versão deste script).
NUCLEOS=$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # 1 núcleo por processo

RAM_LIVRE=$(free -g | awk '/^Mem:/{print $7}')
AUTO=$(( NUCLEOS - 2 )); POR_RAM=$(( RAM_LIVRE / 2 ))      # ~2 GB por processo
[ "$POR_RAM" -lt "$AUTO" ] && AUTO=$POR_RAM
[ "$AUTO" -lt 1 ] && AUTO=1

if [ "$1" = "teste" ]; then
    echo "teste: 1 rodada (núcleos=$NUCLEOS, RAM livre=${RAM_LIVRE} GB, processos possíveis=$AUTO)"
    python experimento.py --n-rep 1 --processos 1 --pasta teste
    echo "teste ok. Para as 100 rodadas: nohup bash rodar_lab.sh &"
    exit 0
fi

N=${1:-$AUTO}
PASTA=resultados_lab
mkdir -p "$PASTA"
echo "início $(date) | núcleos=$NUCLEOS | RAM livre=${RAM_LIVRE} GB | processos=$N" | tee -a "$PASTA/log.txt"
{ echo "data: $(date)"; echo "processos: $N"; echo "núcleos: $NUCLEOS"; cat /etc/os-release 2>/dev/null; uname -a
  lscpu | head -20; free -g; python --version
  conda list 2>/dev/null || pip freeze; } > "$PASTA/ambiente.txt"     # para a Seção 3.6
python experimento.py --n-rep 100 --processos "$N" --pasta "$PASTA" 2>&1 | tee -a "$PASTA/log.txt"
python analise.py --pasta "$PASTA" >> "$PASTA/log.txt" 2>&1
tar czf resultados_lab.tar.gz "$PASTA"
echo "fim $(date) | baixe o arquivo resultados_lab.tar.gz" | tee -a "$PASTA/log.txt"
