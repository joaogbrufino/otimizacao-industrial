"""Modelos estocásticos para o total anual de entregas funcionais.

Variáveis aleatórias do problema (slide 158):

* ``N ~ Normal(µ = 50.000, σ = 200)`` — módulos liberados no ano (arredondado para inteiro,
  pois módulos são contáveis);
* ``X ~ Poisson(λ = 35)`` — entregas funcionais geradas por um módulo no ano.

Duas formas de combinar ``N`` e ``X`` são implementadas como estratégias intercambiáveis
(padrão *Strategy*), ambas obedecendo ao protocolo :class:`ModeloEntregas`:

``ModeloDisciplina``
    Replica o procedimento da planilha visto em aula (coluna ``=B2*C2``): em cada iteração
    sorteia-se **um** ``X`` e o total é ``T = N · X``. Implicitamente, todos os módulos do ano
    produzem o mesmo número de entregas (correlação perfeita entre módulos).

``ModeloComposto``
    Cada módulo ``i`` gera ``Xᵢ`` entregas, independentes entre si:
    ``T = X₁ + X₂ + … + X_N``. Como a soma de Poissons independentes é Poisson,
    ``T | N ~ Poisson(λ · N)`` — uma Poisson composta (mistura normal-Poisson).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from .parametros import ParametrosSimulacao

ArrayInt = NDArray[np.int64]
ArrayFloat = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ResultadoModelo:
    """Saída de um modelo para todas as iterações."""

    nome: str
    descricao: str
    entregas_por_modulo: ArrayFloat
    total_entregas: ArrayInt


@runtime_checkable
class ModeloEntregas(Protocol):
    """Contrato de um modelo: recebe a amostra de módulos e devolve os totais."""

    nome: str
    descricao: str

    def simular(
        self, modulos: ArrayInt, taxa: float, rng: np.random.Generator
    ) -> ResultadoModelo: ...


class ModeloDisciplina:
    """``T = N · X`` com um único ``X ~ Poisson(λ)`` por iteração (método da planilha)."""

    nome = "disciplina"
    descricao = "Método da disciplina: T = N × X (um sorteio de Poisson por iteração)"

    def simular(self, modulos: ArrayInt, taxa: float, rng: np.random.Generator) -> ResultadoModelo:
        entregas = rng.poisson(lam=taxa, size=modulos.shape).astype(np.int64)
        return ResultadoModelo(
            nome=self.nome,
            descricao=self.descricao,
            entregas_por_modulo=entregas.astype(np.float64),
            total_entregas=modulos * entregas,
        )


class ModeloComposto:
    """``T = Σᵢ Xᵢ`` com ``Xᵢ ~ Poisson(λ)`` independentes ⇒ ``T | N ~ Poisson(λN)``."""

    nome = "composto"
    descricao = "Modelo composto: T = X₁ + … + X_N (módulos independentes)"

    def simular(self, modulos: ArrayInt, taxa: float, rng: np.random.Generator) -> ResultadoModelo:
        # Somar N ≈ 50.000 Poissons por iteração custaria 5·10⁸ sorteios; a propriedade
        # aditiva da Poisson permite um único sorteio exato de Poisson(λ·N).
        total = rng.poisson(lam=taxa * modulos).astype(np.int64)
        por_modulo = np.divide(
            total, modulos, out=np.zeros(total.shape, dtype=np.float64), where=modulos > 0
        )
        return ResultadoModelo(
            nome=self.nome,
            descricao=self.descricao,
            entregas_por_modulo=por_modulo,
            total_entregas=total,
        )


def amostrar_modulos(params: ParametrosSimulacao, rng: np.random.Generator) -> ArrayInt:
    """Sorteia ``N ~ Normal(µ, σ)``, arredondado para inteiro e truncado em zero."""
    brutos = rng.normal(
        loc=params.media_modulos, scale=params.desvio_modulos, size=params.n_simulacoes
    )
    return np.clip(np.rint(brutos), 0, None).astype(np.int64)


MODELOS_PADRAO: tuple[ModeloEntregas, ...] = (ModeloDisciplina(), ModeloComposto())
