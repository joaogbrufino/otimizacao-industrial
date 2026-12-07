"""Orquestração da simulação de Monte Carlo (camada de aplicação, sem E/S)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .analitico import SOLUCOES_ANALITICAS, SolucaoAnalitica
from .estatisticas import (
    ResumoEstatistico,
    erro_padrao_quantil_bootstrap,
    proporcao_acima,
    quantil_inferior,
    resumir,
)
from .modelos import MODELOS_PADRAO, ArrayInt, ModeloEntregas, ResultadoModelo, amostrar_modulos
from .parametros import ParametrosSimulacao


@dataclass(frozen=True, slots=True)
class AnaliseModelo:
    """Resultado de um modelo: amostras, estatísticas, resposta e validação analítica."""

    resultado: ResultadoModelo
    resumo_entregas_por_modulo: ResumoEstatistico
    resumo_total: ResumoEstatistico
    minimo_garantido: float
    erro_padrao_minimo: float
    confianca_empirica: float
    analitico: SolucaoAnalitica | None

    @property
    def erro_relativo_analitico(self) -> float | None:
        """Diferença relativa entre o quantil simulado e o exato."""
        if self.analitico is None:
            return None
        exato = self.analitico.quantil_exato
        return (self.minimo_garantido - exato) / exato


@dataclass(frozen=True, slots=True)
class ResultadoSimulacao:
    parametros: ParametrosSimulacao
    modulos: ArrayInt
    resumo_modulos: ResumoEstatistico
    analises: dict[str, AnaliseModelo] = field(default_factory=dict)


def executar_simulacao(
    params: ParametrosSimulacao,
    modelos: Sequence[ModeloEntregas] = MODELOS_PADRAO,
    n_bootstrap: int = 1_000,
) -> ResultadoSimulacao:
    """Executa a simulação para cada modelo usando a **mesma** amostra de módulos.

    Usar números aleatórios comuns (*common random numbers*) faz com que a diferença
    entre os modelos reflita apenas a hipótese de modelagem, não o ruído amostral de ``N``.
    """
    rng = np.random.default_rng(params.semente)
    # O bootstrap usa um gerador derivado e independente: assim a sequência de sorteios da
    # simulação depende só da semente e não é deslocada pelo cálculo do erro.
    rng_bootstrap = rng.spawn(1)[0]
    modulos = amostrar_modulos(params, rng)

    analises: dict[str, AnaliseModelo] = {}
    for modelo in modelos:
        resultado = modelo.simular(modulos, params.taxa_entregas, rng)
        minimo = quantil_inferior(resultado.total_entregas, params.alfa)
        solucao = SOLUCOES_ANALITICAS.get(resultado.nome)
        analises[resultado.nome] = AnaliseModelo(
            resultado=resultado,
            resumo_entregas_por_modulo=resumir(resultado.entregas_por_modulo),
            resumo_total=resumir(resultado.total_entregas),
            minimo_garantido=minimo,
            erro_padrao_minimo=erro_padrao_quantil_bootstrap(
                resultado.total_entregas, params.alfa, rng_bootstrap, n_bootstrap
            ),
            confianca_empirica=proporcao_acima(resultado.total_entregas, minimo),
            analitico=solucao(params) if solucao else None,
        )

    return ResultadoSimulacao(
        parametros=params,
        modulos=modulos,
        resumo_modulos=resumir(modulos),
        analises=analises,
    )
