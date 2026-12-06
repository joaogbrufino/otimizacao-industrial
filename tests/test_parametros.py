import dataclasses

import pytest

from otimizacao_industrial.monte_carlo.parametros import ParametrosSimulacao, posicao_ordenada


def test_valores_padrao_sao_os_do_slide():
    p = ParametrosSimulacao()
    assert p.media_modulos == 50_000
    assert p.desvio_modulos == 200
    assert p.taxa_entregas == 35
    assert p.n_simulacoes == 10_000
    assert p.confianca == pytest.approx(0.99)


def test_alfa_e_posicao_da_cauda():
    p = ParametrosSimulacao()
    assert p.alfa == pytest.approx(0.01)
    assert p.posicao_quantil == 100  # 100ª menor das 10.000 simulações


def test_objeto_e_imutavel():
    with pytest.raises(dataclasses.FrozenInstanceError):
        ParametrosSimulacao().taxa_entregas = 10  # type: ignore[misc]


@pytest.mark.parametrize(
    "campo, valor",
    [
        ("media_modulos", 0),
        ("desvio_modulos", -1),
        ("taxa_entregas", 0),
        ("n_simulacoes", 1),
        ("confianca", 1.0),
        ("confianca", 0.0),
    ],
)
def test_parametros_invalidos_sao_rejeitados(campo, valor):
    with pytest.raises(ValueError):
        ParametrosSimulacao(**{campo: valor})


@pytest.mark.parametrize(
    "n, p, esperado",
    [(10_000, 0.01, 100), (10_000, 0.05, 500), (10_000, 0.025, 250), (7, 0.5, 4), (5, 1e-9, 1)],
)
def test_posicao_ordenada(n, p, esperado):
    assert posicao_ordenada(n, p) == esperado
