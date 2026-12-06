import numpy as np
import pytest

from otimizacao_industrial.monte_carlo.estatisticas import (
    blocos_histograma,
    erro_padrao_quantil_bootstrap,
    largura_bloco_sugerida,
    proporcao_acima,
    quantil_inferior,
    resumir,
    tabela_frequencia,
)


def test_resumir_usa_variancia_amostral_como_var_a():
    r = resumir([2, 4, 4, 4, 5, 5, 7, 9])
    assert r.media == pytest.approx(5.0)
    assert r.variancia == pytest.approx(32 / 7)  # divisor n − 1
    assert r.desvio_padrao == pytest.approx(np.sqrt(32 / 7))
    assert (r.minimo, r.maximo, r.n) == (2, 9, 8)


def test_resumir_exige_duas_observacoes():
    with pytest.raises(ValueError):
        resumir([1.0])


def test_quantil_inferior_le_a_posicao_ordenada_da_aula():
    amostra = np.arange(10_000, 0, -1)  # 10.000 … 1, fora de ordem
    assert quantil_inferior(amostra, 0.01) == 100  # 100ª menor


def test_quantil_inferior_equivale_ao_inverted_cdf_do_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(size=9_999)
    for alfa in (0.01, 0.025, 0.05, 0.5):
        assert quantil_inferior(x, alfa) == pytest.approx(
            np.quantile(x, alfa, method="inverted_cdf")
        )


def test_quantil_inferior_valida_alfa():
    with pytest.raises(ValueError):
        quantil_inferior([1, 2, 3], 1.5)


def test_minimo_garantido_atinge_a_confianca():
    rng = np.random.default_rng(1)
    x = rng.poisson(35, size=10_000)
    q = quantil_inferior(x, 0.01)
    assert proporcao_acima(x, q) >= 0.99


def test_blocos_reproduzem_o_exemplo_do_oleo_da_aula():
    blocos = blocos_histograma([9_744.73, 20_000, 30_434.92], largura=100)
    assert blocos[0] == 9_700
    assert blocos[1] == 9_800
    assert blocos[-1] == 30_500


def test_tabela_frequencia_conta_todas_as_simulacoes():
    rng = np.random.default_rng(2)
    x = rng.uniform(400, 800, size=5_000)
    tabela = tabela_frequencia(x, blocos_histograma(x, 50))
    assert sum(freq for _, freq in tabela) == x.size


def test_tabela_frequencia_usa_intervalo_fechado_a_direita():
    tabela = tabela_frequencia([10, 10.5, 20], np.array([10.0, 20.0]))
    assert tabela == [(10.0, 1), (20.0, 2)]


@pytest.mark.parametrize(
    "amplitude, esperado", [(60_000, 2_000), (2_500_000, 100_000), (40, 1), (900, 50)]
)
def test_largura_bloco_e_um_numero_redondo(amplitude, esperado):
    assert largura_bloco_sugerida([0, amplitude]) == esperado


def test_erro_padrao_bootstrap_e_positivo_e_pequeno():
    rng = np.random.default_rng(3)
    x = rng.normal(0, 1, size=10_000)
    ep = erro_padrao_quantil_bootstrap(x, 0.01, rng, n_reamostras=200)
    # Teoria assintótica: sqrt(α(1−α)/n) / φ(z_α) ≈ 0,037 para a Normal padrão.
    assert 0.015 < ep < 0.08
