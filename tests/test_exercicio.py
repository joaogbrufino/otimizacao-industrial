"""O script curto ``exercicio.py`` precisa dar exatamente a mesma resposta do pacote."""

import runpy
from pathlib import Path

from otimizacao_industrial.monte_carlo import ParametrosSimulacao, executar_simulacao

EXERCICIO = Path(__file__).resolve().parents[1] / "exercicio.py"


def test_exercicio_reproduz_os_resultados_do_pacote(capsys):
    variaveis = runpy.run_path(str(EXERCICIO))
    capsys.readouterr()
    resultado = executar_simulacao(ParametrosSimulacao(), n_bootstrap=10)
    assert variaveis["minimo_planilha"] == resultado.analises["disciplina"].minimo_garantido
    assert variaveis["minimo_composto"] == resultado.analises["composto"].minimo_garantido
