import numpy as np
import pytest
from scipy import stats

from otimizacao_industrial.monte_carlo.modelos import (
    MODELOS_PADRAO,
    ModeloComposto,
    ModeloDisciplina,
    ModeloEntregas,
    amostrar_modulos,
)
from otimizacao_industrial.monte_carlo.parametros import ParametrosSimulacao


@pytest.fixture
def rng():
    return np.random.default_rng(123)


def test_modelos_padrao_cumprem_o_protocolo():
    assert all(isinstance(m, ModeloEntregas) for m in MODELOS_PADRAO)
    assert {m.nome for m in MODELOS_PADRAO} == {"disciplina", "composto"}


def test_modulos_sao_inteiros_nao_negativos(rng):
    n = amostrar_modulos(ParametrosSimulacao(), rng)
    assert n.dtype == np.int64
    assert n.shape == (10_000,)
    assert (n >= 0).all()
    assert n.mean() == pytest.approx(50_000, abs=10)
    assert n.std(ddof=1) == pytest.approx(200, rel=0.05)


def test_modulos_sao_truncados_em_zero(rng):
    p = ParametrosSimulacao(media_modulos=1, desvio_modulos=5, n_simulacoes=1_000)
    assert (amostrar_modulos(p, rng) >= 0).all()


def test_modelo_disciplina_multiplica_modulos_pelo_sorteio(rng):
    modulos = np.array([10, 20, 30], dtype=np.int64)
    r = ModeloDisciplina().simular(modulos, 35, rng)
    np.testing.assert_array_equal(r.total_entregas, modulos * r.entregas_por_modulo.astype(int))


def test_modelo_composto_com_um_modulo_e_poisson(rng):
    modulos = np.ones(50_000, dtype=np.int64)
    total = ModeloComposto().simular(modulos, 35, rng).total_entregas
    assert total.mean() == pytest.approx(35, rel=0.01)
    assert total.var(ddof=1) == pytest.approx(35, rel=0.03)


def test_modelo_composto_equivale_a_somar_poissons_independentes():
    """Valida a propriedade aditiva usada no código contra a soma "força bruta"."""
    modulos = np.full(4_000, 30, dtype=np.int64)
    taxa = 3.5
    atalho = ModeloComposto().simular(modulos, taxa, np.random.default_rng(7)).total_entregas
    soma = np.random.default_rng(8).poisson(taxa, size=(4_000, 30)).sum(axis=1)
    resultado = stats.ks_2samp(atalho, soma)
    assert resultado.pvalue > 0.01


def test_modelo_composto_trata_zero_modulos(rng):
    r = ModeloComposto().simular(np.array([0, 5], dtype=np.int64), 35, rng)
    assert r.total_entregas[0] == 0
    assert r.entregas_por_modulo[0] == 0


def test_mesma_semente_reproduz_os_resultados():
    p = ParametrosSimulacao(n_simulacoes=500)
    a = amostrar_modulos(p, np.random.default_rng(p.semente))
    b = amostrar_modulos(p, np.random.default_rng(p.semente))
    np.testing.assert_array_equal(a, b)
