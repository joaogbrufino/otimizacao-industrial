"""Solução analítica (exata) dos dois modelos — usada para validar a simulação.

Notação: ``N`` módulos/ano (Normal discretizada, µ, σ), ``X ~ Poisson(λ)`` entregas/módulo.

Modelo da disciplina, ``T = N · X`` com ``N ⟂ X``:

    E[T]   = µ λ
    Var[T] = E[N²] E[X²] − (µ λ)² = σ² λ + σ² λ² + µ² λ
    F(t)   = P(X = 0) + Σₓ≥₁ P(X = x) · P(N ≤ ⌊t / x⌋)

Modelo composto, ``T = Σᵢ₌₁ᴺ Xᵢ`` ⇒ ``T | N ~ Poisson(λN)``; pela lei da variância total:

    E[T]   = E[ E[T|N] ]                     = µ λ
    Var[T] = E[ Var(T|N) ] + Var( E[T|N] )   = λ µ + λ² σ²
    F(t)   = Σₙ P(N = n) · F_Poisson(t; λn)

O "mínimo com confiança 1 − α" é o quantil ``q = min{ t : F(t) ≥ α }``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from .parametros import ParametrosSimulacao

_LARGURA_SIGMAS = 10.0  # cobre a Normal até ±10σ (massa desprezada < 10⁻²³)


@dataclass(frozen=True, slots=True)
class SolucaoAnalitica:
    modelo: str
    media: float
    variancia: float
    desvio_padrao: float
    quantil_exato: int
    quantil_aprox_normal: float

    def como_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class _DistribuicaoModulos:
    """Distribuição exata de ``N = max(0, round(Normal(µ, σ)))``."""

    valores: np.ndarray
    probabilidades: np.ndarray
    media: float
    variancia: float
    mu: float
    sigma: float

    def cdf(self, m: np.ndarray) -> np.ndarray:
        """``P(N ≤ m)`` para inteiros ``m`` (vetorizado)."""
        m = np.asarray(m, dtype=np.float64)
        if self.sigma == 0:
            return (m >= self.valores[0]).astype(np.float64)
        p = stats.norm.cdf((m + 0.5 - self.mu) / self.sigma)
        return np.where(m < 0, 0.0, p)


def _distribuicao_modulos(params: ParametrosSimulacao) -> _DistribuicaoModulos:
    mu, sigma = params.media_modulos, params.desvio_modulos
    if sigma == 0:
        valor = np.array([max(0, round(mu))], dtype=np.float64)
        return _DistribuicaoModulos(valor, np.ones(1), float(valor[0]), 0.0, mu, sigma)
    inicio = max(0, math.floor(mu - _LARGURA_SIGMAS * sigma))
    fim = math.ceil(mu + _LARGURA_SIGMAS * sigma)
    n = np.arange(inicio, fim + 1, dtype=np.float64)
    cdf_sup = stats.norm.cdf((n + 0.5 - mu) / sigma)
    cdf_inf = stats.norm.cdf((n - 0.5 - mu) / sigma)
    cdf_inf[0] = 0.0 if inicio == 0 else cdf_inf[0]  # massa negativa é truncada em zero
    w = cdf_sup - cdf_inf
    w /= w.sum()
    media = float(np.dot(w, n))
    variancia = float(np.dot(w, (n - media) ** 2))
    return _DistribuicaoModulos(n, w, media, variancia, mu, sigma)


def _menor_inteiro_com_cdf(cdf: Callable[[int], float], p: float, lo: int, hi: int) -> int:
    """Busca binária do menor ``t`` inteiro em ``[lo, hi]`` com ``cdf(t) ≥ p``."""
    while cdf(hi) < p:
        hi *= 2
    while lo < hi:
        meio = (lo + hi) // 2
        if cdf(meio) >= p:
            hi = meio
        else:
            lo = meio + 1
    return lo


def solucao_modelo_disciplina(params: ParametrosSimulacao) -> SolucaoAnalitica:
    """Momentos e quantil exatos de ``T = N · X``."""
    dist = _distribuicao_modulos(params)
    lam = params.taxa_entregas
    media = dist.media * lam
    variancia = dist.variancia * lam + dist.variancia * lam**2 + dist.media**2 * lam

    x_max = int(stats.poisson.ppf(1 - 1e-15, lam)) + 1
    x = np.arange(1, x_max + 1, dtype=np.float64)
    pmf = stats.poisson.pmf(x, lam)
    p0 = float(stats.poisson.pmf(0, lam))

    def cdf(t: int) -> float:
        return p0 + float(np.dot(pmf, dist.cdf(np.floor(t / x))))

    hi = int(dist.valores[-1] * x_max)
    quantil = _menor_inteiro_com_cdf(cdf, params.alfa, 0, max(hi, 1))
    desvio = math.sqrt(variancia)
    return SolucaoAnalitica(
        modelo="disciplina",
        media=media,
        variancia=variancia,
        desvio_padrao=desvio,
        quantil_exato=quantil,
        quantil_aprox_normal=float(media + stats.norm.ppf(params.alfa) * desvio),
    )


def solucao_modelo_composto(params: ParametrosSimulacao) -> SolucaoAnalitica:
    """Momentos e quantil exatos de ``T | N ~ Poisson(λN)`` (mistura normal-Poisson)."""
    dist = _distribuicao_modulos(params)
    lam = params.taxa_entregas
    media = lam * dist.media
    variancia = lam * dist.media + lam**2 * dist.variancia
    taxas = lam * dist.valores

    def cdf(t: int) -> float:
        return float(np.dot(dist.probabilidades, stats.poisson.cdf(t, taxas)))

    desvio = math.sqrt(variancia)
    hi = math.ceil(media + 20 * desvio)
    quantil = _menor_inteiro_com_cdf(cdf, params.alfa, 0, max(hi, 1))
    return SolucaoAnalitica(
        modelo="composto",
        media=media,
        variancia=variancia,
        desvio_padrao=desvio,
        quantil_exato=quantil,
        quantil_aprox_normal=float(media + stats.norm.ppf(params.alfa) * desvio),
    )


SOLUCOES_ANALITICAS: dict[str, Callable[[ParametrosSimulacao], SolucaoAnalitica]] = {
    "disciplina": solucao_modelo_disciplina,
    "composto": solucao_modelo_composto,
}
