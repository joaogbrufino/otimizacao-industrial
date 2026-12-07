"""Resolução direta do exercício: Simulação de Entrega de Componentes de Software.

Enunciado:
    A divisão SX libera em média 50.000 módulos de código por ano (distribuição Normal,
    desvio-padrão de 200). Cada módulo gera 35 entregas funcionais por ano segundo uma
    distribuição de Poisson. Qual a quantidade MÍNIMA de entregas funcionais por ano com
    99% de confiança? Realizar 10.000 simulações de Monte Carlo.

Execução (só precisa do NumPy):
    python exercicio.py

Este arquivo é a versão curta e comentada. O pacote em ``src/otimizacao_industrial`` faz
o mesmo cálculo e acrescenta histogramas, solução analítica exata e testes. Os números
impressos aqui são idênticos aos do relatório (mesma semente, mesma ordem de sorteios).
"""

import numpy as np

# ---------------------------------------------------------------- dados do enunciado
MEDIA_MODULOS = 50_000  # µ: módulos liberados por ano
DESVIO_MODULOS = 200  # σ: desvio-padrão dos módulos por ano
ENTREGAS_POR_MODULO = 35  # λ: média da Poisson (entregas por módulo por ano)
SIMULACOES = 10_000  # número de iterações de Monte Carlo
CONFIANCA = 0.99  # nível de confiança pedido pela gerência
SEMENTE = 42  # semente fixa: qualquer pessoa obtém os mesmos números


def br(valor: float, casas: int = 0) -> str:
    """Formata número no padrão brasileiro (1.733.006 / 35,01)."""
    return f"{valor:,.{casas}f}".replace(",", "_").replace(".", ",").replace("_", ".")


rng = np.random.default_rng(SEMENTE)

# 1) Módulos liberados no ano: N ~ Normal(50.000; 200), arredondado (módulo é inteiro).
modulos = np.rint(rng.normal(MEDIA_MODULOS, DESVIO_MODULOS, SIMULACOES)).astype(np.int64)

# 2a) Método da planilha vista em aula (coluna =B2*C2): UM sorteio de Poisson por
#     simulação, multiplicado pelo número de módulos. Supõe que todos os módulos do ano
#     produzem a mesma quantidade de entregas.
entregas_por_modulo = rng.poisson(ENTREGAS_POR_MODULO, SIMULACOES)
total_planilha = modulos * entregas_por_modulo

# 2b) Modelo composto: cada módulo produz de forma independente, então o total é a soma
#     de N variáveis Poisson(35). A soma de Poissons independentes é Poisson(35 × N),
#     o que permite um único sorteio por simulação em vez de somar ~50.000 valores.
total_composto = rng.poisson(ENTREGAS_POR_MODULO * modulos)

# 3) Mínimo com 99% de confiança: ordenar do menor para o maior e ler a posição
#    10.000 × (1 − 0,99) = 100. Apenas 1% das simulações fica abaixo desse valor.
posicao = round(SIMULACOES * (1 - CONFIANCA))  # 100ª menor
minimo_planilha = np.sort(total_planilha)[posicao - 1]
minimo_composto = np.sort(total_composto)[posicao - 1]

# ---------------------------------------------------------------- resultados
print(f"Simulação de Monte Carlo — {br(SIMULACOES)} iterações, confiança de {CONFIANCA:.0%}\n")

print("Módulos liberados por ano (Normal)")
print(f"  média = {br(modulos.mean(), 2)}   variância (VAR.A) = {br(modulos.var(ddof=1), 2)}")
print("Entregas por módulo (Poisson)")
print(
    f"  média = {br(entregas_por_modulo.mean(), 4)}   "
    f"variância (VAR.A) = {br(entregas_por_modulo.var(ddof=1), 4)}\n"
)

print(f"Mínimo de entregas funcionais por ano com {CONFIANCA:.0%} de confiança")
print(f"  (posição {posicao} das {br(SIMULACOES)} simulações ordenadas)")
print(f"  Método da planilha (N × X) ................ {br(minimo_planilha)}")
print(f"  Modelo composto (módulos independentes) ... {br(minimo_composto)}")
