import numpy as np
import pytest
from scipy import stats

from otimizacao_industrial.monte_carlo.analitico import (
    solucao_modelo_composto,
    solucao_modelo_disciplina,
)
from otimizacao_industrial.monte_carlo.estatisticas import quantil_inferior
from otimizacao_industrial.monte_carlo.modelos import (
    ModeloComposto,
    ModeloDisciplina,
    amostrar_modulos,
)
from otimizacao_industrial.monte_carlo.parametros import ParametrosSimulacao

PADRAO = ParametrosSimulacao()


def test_momentos_do_modelo_composto_pela_lei_da_variancia_total():
    s = solucao_modelo_composto(PADRAO)
    # Var(N) da Normal discretizada = σ² + 1/12 (correção do arredondamento).
    var_n = 200**2 + 1 / 12
    assert s.media == pytest.approx(35 * 50_000)
    assert s.variancia == pytest.approx(35 * 50_000 + 35**2 * var_n, rel=1e-9)


def test_momentos_do_modelo_disciplina():
    s = solucao_modelo_disciplina(PADRAO)
    var_n = 200**2 + 1 / 12
    esperado = var_n * 35 + var_n * 35**2 + 50_000**2 * 35
    assert s.media == pytest.approx(1_750_000)
    assert s.variancia == pytest.approx(esperado, rel=1e-9)


def test_quantis_exatos_do_problema():
    assert solucao_modelo_composto(PADRAO).quantil_exato == 1_733_429
    assert solucao_modelo_disciplina(PADRAO).quantil_exato == 1_099_582


def test_composto_degenerado_sem_incerteza_em_n_e_poisson_pura():
    p = ParametrosSimulacao(desvio_modulos=0)
    esperado = stats.poisson.ppf(p.alfa, 35 * 50_000)
    assert solucao_modelo_composto(p).quantil_exato == esperado


def test_disciplina_degenerada_sem_incerteza_em_n_e_n_vezes_quantil_poisson():
    p = ParametrosSimulacao(desvio_modulos=0)
    assert solucao_modelo_disciplina(p).quantil_exato == 50_000 * stats.poisson.ppf(p.alfa, 35)


def test_aproximacao_normal_e_boa_para_o_modelo_composto():
    s = solucao_modelo_composto(PADRAO)
    assert s.quantil_aprox_normal == pytest.approx(s.quantil_exato, rel=1e-5)


@pytest.mark.parametrize(
    "modelo, solucao, tolerancia",
    [
        (ModeloComposto(), solucao_modelo_composto, 0.001),
        (ModeloDisciplina(), solucao_modelo_disciplina, 0.01),
    ],
)
def test_simulacao_converge_para_a_solucao_exata(modelo, solucao, tolerancia):
    p = ParametrosSimulacao(n_simulacoes=200_000, semente=2026)
    rng = np.random.default_rng(p.semente)
    total = modelo.simular(amostrar_modulos(p, rng), p.taxa_entregas, rng).total_entregas
    exato = solucao(p)
    assert quantil_inferior(total, p.alfa) == pytest.approx(exato.quantil_exato, rel=tolerancia)
    assert total.mean() == pytest.approx(exato.media, rel=0.002)
    assert total.var(ddof=1) == pytest.approx(exato.variancia, rel=0.02)
