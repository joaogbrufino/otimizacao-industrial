"""Estatísticas descritivas usadas na leitura da simulação (equivalentes às funções do Excel)."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .parametros import posicao_ordenada


@dataclass(frozen=True, slots=True)
class ResumoEstatistico:
    """Média (=MÉDIA), variância amostral (=VAR.A), desvio, mínimo (=MÍNIMO) e máximo (=MÁXIMO)."""

    n: int
    media: float
    variancia: float
    desvio_padrao: float
    minimo: float
    maximo: float

    def como_dict(self) -> dict[str, float]:
        return asdict(self)


def resumir(amostra: ArrayLike) -> ResumoEstatistico:
    """Resumo descritivo com variância **amostral** (divisor ``n − 1``), como ``VAR.A``."""
    x = np.asarray(amostra, dtype=np.float64)
    if x.size < 2:
        raise ValueError("São necessárias ao menos 2 observações.")
    variancia = float(np.var(x, ddof=1))
    return ResumoEstatistico(
        n=int(x.size),
        media=float(np.mean(x)),
        variancia=variancia,
        desvio_padrao=math.sqrt(variancia),
        minimo=float(np.min(x)),
        maximo=float(np.max(x)),
    )


def quantil_inferior(amostra: ArrayLike, alfa: float) -> float:
    """Valor mínimo garantido com confiança ``1 − alfa``.

    Reproduz o procedimento da aula: ordenar as simulações e ler a posição
    ``⌈n·alfa⌉`` (para 10.000 simulações e 99%, a 100ª menor). É o quantil empírico pela
    inversa da distribuição acumulada (``method="inverted_cdf"`` do NumPy).
    """
    x = np.sort(np.asarray(amostra, dtype=np.float64))
    if not 0 < alfa < 1:
        raise ValueError("alfa deve estar em (0, 1).")
    return float(x[posicao_ordenada(x.size, alfa) - 1])


def proporcao_acima(amostra: ArrayLike, limite: float) -> float:
    """Fração das simulações com valor ``≥ limite`` (confiança empírica atingida)."""
    x = np.asarray(amostra, dtype=np.float64)
    return float(np.mean(x >= limite))


def erro_padrao_quantil_bootstrap(
    amostra: ArrayLike,
    alfa: float,
    rng: np.random.Generator,
    n_reamostras: int = 1_000,
) -> float:
    """Erro de Monte Carlo do quantil estimado, por *bootstrap* não paramétrico.

    Indica quanto o resultado varia se a simulação for repetida com outra semente.
    """
    x = np.asarray(amostra, dtype=np.float64)
    estimativas = np.empty(n_reamostras)
    for b in range(n_reamostras):
        reamostra = rng.choice(x, size=x.size, replace=True)
        estimativas[b] = quantil_inferior(reamostra, alfa)
    return float(np.std(estimativas, ddof=1))


def largura_bloco_sugerida(amostra: ArrayLike, alvo_blocos: int = 40) -> float:
    """Largura "redonda" (1, 2 ou 5 × 10ᵏ) que gera cerca de ``alvo_blocos`` blocos."""
    x = np.asarray(amostra, dtype=np.float64)
    amplitude = float(x.max() - x.min())
    if amplitude <= 0:
        return 1.0
    bruto = amplitude / alvo_blocos
    expoente = math.floor(math.log10(bruto))
    for fator in (1, 2, 5, 10):
        largura = fator * 10.0**expoente
        if largura >= bruto:
            return max(largura, 1.0)
    return 10.0 ** (expoente + 1)


def tabela_frequencia(amostra: ArrayLike, blocos: NDArray[np.float64]) -> list[tuple[float, int]]:
    """Tabela "Bloco × Frequência" como a gerada pelo Histograma da Análise de Dados.

    Cada linha traz o limite superior do bloco e quantas simulações caem em
    ``(limite anterior, limite]``.
    """
    x = np.asarray(amostra, dtype=np.float64)
    indices = np.searchsorted(blocos, x, side="left")
    contagens = np.bincount(indices, minlength=blocos.size + 1)
    return [(float(b), int(c)) for b, c in zip(blocos, contagens[: blocos.size], strict=True)]


def blocos_histograma(amostra: ArrayLike, largura: float) -> NDArray[np.float64]:
    """Limites de blocos de largura fixa, como no histograma "em blocos" da aula.

    O primeiro limite é o mínimo arredondado para baixo e o último, o máximo arredondado
    para cima, ambos em múltiplos de ``largura`` (ex.: 9.744 → 9.700; 30.434 → 30.500).
    """
    if largura <= 0:
        raise ValueError("largura deve ser positiva.")
    x = np.asarray(amostra, dtype=np.float64)
    inicio = math.floor(x.min() / largura) * largura
    fim = math.ceil(x.max() / largura) * largura
    if fim <= inicio:
        fim = inicio + largura
    return np.arange(inicio, fim + largura / 2, largura)
