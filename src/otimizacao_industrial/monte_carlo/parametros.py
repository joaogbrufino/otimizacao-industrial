"""Parâmetros do problema do último slide (Simulação de Entrega de Componentes de Software)."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParametrosSimulacao:
    """Entrada da simulação, validada na construção (objeto imutável).

    Attributes:
        media_modulos: µ da Normal que descreve os módulos liberados por ano.
        desvio_modulos: σ da Normal dos módulos liberados por ano.
        taxa_entregas: λ da Poisson — entregas funcionais por módulo por ano.
        n_simulacoes: número de iterações de Monte Carlo.
        confianca: nível de confiança exigido pela gerência (ex.: 0,99).
        semente: semente do gerador pseudoaleatório (``None`` = não reprodutível).
    """

    media_modulos: float = 50_000.0
    desvio_modulos: float = 200.0
    taxa_entregas: float = 35.0
    n_simulacoes: int = 10_000
    confianca: float = 0.99
    semente: int | None = 42

    def __post_init__(self) -> None:
        if self.media_modulos <= 0:
            raise ValueError("media_modulos deve ser positiva.")
        if self.desvio_modulos < 0:
            raise ValueError("desvio_modulos não pode ser negativo.")
        if self.taxa_entregas <= 0:
            raise ValueError("taxa_entregas (λ) deve ser positiva.")
        if self.n_simulacoes < 2:
            raise ValueError("n_simulacoes deve ser pelo menos 2 (variância amostral).")
        if not 0 < self.confianca < 1:
            raise ValueError("confianca deve estar no intervalo aberto (0, 1).")

    @property
    def alfa(self) -> float:
        """Probabilidade da cauda inferior (1 − confiança)."""
        return 1.0 - self.confianca

    @property
    def posicao_quantil(self) -> int:
        """Posição (1-indexada) na amostra ordenada crescentemente que corta a cauda ``alfa``.

        Equivale ao procedimento da aula: ordenar as 10.000 simulações e ler a
        posição ``n × alfa`` (100ª posição para 99% de confiança).
        """
        return posicao_ordenada(self.n_simulacoes, self.alfa)


def posicao_ordenada(n: int, p: float) -> int:
    """Menor posição ``k`` (1-indexada) tal que ``k / n ≥ p`` — estatística de ordem do quantil.

    Uma tolerância numérica evita que ``10_000 × 0,01 = 100,000…01`` vire 101.
    """
    return min(n, max(1, math.ceil(n * p - 1e-9)))
