import json

import numpy as np
import pytest

from otimizacao_industrial.cli import main
from otimizacao_industrial.monte_carlo import ParametrosSimulacao, executar_simulacao


@pytest.fixture(scope="module")
def resultado():
    return executar_simulacao(ParametrosSimulacao(), n_bootstrap=100)


def test_executa_os_dois_modelos(resultado):
    assert set(resultado.analises) == {"disciplina", "composto"}


def test_modelos_compartilham_a_amostra_de_modulos(resultado):
    disc = resultado.analises["disciplina"].resultado
    np.testing.assert_array_equal(
        disc.total_entregas, resultado.modulos * disc.entregas_por_modulo.astype(int)
    )


def test_resposta_fica_dentro_do_erro_de_monte_carlo(resultado):
    for analise in resultado.analises.values():
        desvio = abs(analise.minimo_garantido - analise.analitico.quantil_exato)
        assert desvio < 4 * analise.erro_padrao_minimo


def test_confianca_empirica_e_respeitada(resultado):
    for analise in resultado.analises.values():
        assert analise.confianca_empirica >= 0.99


def test_modelo_disciplina_e_mais_conservador(resultado):
    a = resultado.analises
    assert a["disciplina"].minimo_garantido < a["composto"].minimo_garantido
    assert a["disciplina"].resumo_total.variancia > 1_000 * a["composto"].resumo_total.variancia


def test_simulacao_e_reprodutivel():
    p = ParametrosSimulacao(n_simulacoes=1_000)
    a = executar_simulacao(p, n_bootstrap=10)
    b = executar_simulacao(p, n_bootstrap=10)
    for nome in a.analises:
        assert a.analises[nome].minimo_garantido == b.analises[nome].minimo_garantido


def test_cli_gera_todos_os_arquivos(tmp_path, capsys):
    codigo = main(["--simulacoes", "2000", "--bootstrap", "20", "--saida", str(tmp_path)])
    assert codigo == 0
    esperados = {
        "histograma_modulos.png",
        "histograma_entregas_por_modulo.png",
        "histograma_total_disciplina.png",
        "histograma_total_composto.png",
        "blocos_total_disciplina.csv",
        "blocos_total_composto.csv",
        "comparacao_modelos.png",
        "simulacoes.csv",
        "resumo.json",
        "RESULTADOS.md",
    }
    assert esperados <= {f.name for f in tmp_path.iterdir()}
    resumo = json.loads((tmp_path / "resumo.json").read_text(encoding="utf-8"))
    assert resumo["parametros"]["n_simulacoes"] == 2000
    assert "MÍNIMO" in capsys.readouterr().out
    linhas = (tmp_path / "simulacoes.csv").read_text(encoding="utf-8").splitlines()
    assert len(linhas) == 2001  # cabeçalho + 2.000 iterações


def test_cli_rejeita_confianca_invalida(tmp_path):
    with pytest.raises(SystemExit):
        main(["--confianca", "1.5", "--saida", str(tmp_path)])
