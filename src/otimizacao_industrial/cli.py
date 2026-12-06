"""Interface de linha de comando: ``monte-carlo-entregas`` / ``python -m otimizacao_industrial``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .monte_carlo.parametros import ParametrosSimulacao
from .monte_carlo.relatorio import TITULO_MODELO, gerar_relatorio
from .monte_carlo.simulacao import executar_simulacao


def _parser() -> argparse.ArgumentParser:
    padrao = ParametrosSimulacao()
    p = argparse.ArgumentParser(
        prog="monte-carlo-entregas",
        description=(
            "Simulação de Monte Carlo da entrega de componentes de software "
            "(último slide do material de Matemática Computacional)."
        ),
    )
    p.add_argument(
        "--simulacoes",
        type=int,
        default=padrao.n_simulacoes,
        help="número de iterações (padrão: %(default)s)",
    )
    p.add_argument(
        "--confianca",
        type=float,
        default=padrao.confianca,
        help="nível de confiança (padrão: %(default)s)",
    )
    p.add_argument(
        "--media",
        type=float,
        default=padrao.media_modulos,
        help="média de módulos liberados por ano (padrão: %(default)s)",
    )
    p.add_argument(
        "--desvio",
        type=float,
        default=padrao.desvio_modulos,
        help="desvio-padrão dos módulos por ano (padrão: %(default)s)",
    )
    p.add_argument(
        "--taxa",
        type=float,
        default=padrao.taxa_entregas,
        help="λ da Poisson: entregas por módulo/ano (padrão: %(default)s)",
    )
    p.add_argument(
        "--semente",
        type=int,
        default=padrao.semente,
        help="semente do gerador para reprodutibilidade (padrão: %(default)s)",
    )
    p.add_argument(
        "--bootstrap",
        type=int,
        default=1_000,
        help="reamostras para o erro de Monte Carlo (padrão: %(default)s)",
    )
    p.add_argument(
        "--saida",
        type=Path,
        default=Path("resultados"),
        help="diretório dos resultados (padrão: %(default)s)",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        params = ParametrosSimulacao(
            media_modulos=args.media,
            desvio_modulos=args.desvio,
            taxa_entregas=args.taxa,
            n_simulacoes=args.simulacoes,
            confianca=args.confianca,
            semente=args.semente,
        )
    except ValueError as erro:
        _parser().error(str(erro))

    resultado = executar_simulacao(params, n_bootstrap=args.bootstrap)
    arquivos = gerar_relatorio(resultado, args.saida)

    conf = f"{params.confianca:.1%}"
    print(f"\nSimulação de Monte Carlo — {params.n_simulacoes:,} iterações, confiança {conf}")
    print(
        f"Módulos/ano: média {resultado.resumo_modulos.media:,.2f}, "
        f"variância {resultado.resumo_modulos.variancia:,.2f}\n"
    )
    for nome, analise in resultado.analises.items():
        exato = analise.analitico.quantil_exato if analise.analitico else None
        print(f"{TITULO_MODELO[nome]}")
        print(f"  média do total ........ {analise.resumo_total.media:,.0f}")
        print(f"  variância do total .... {analise.resumo_total.variancia:,.0f}")
        print(
            f"  MÍNIMO com {conf} ... {analise.minimo_garantido:,.0f} "
            f"(± {analise.erro_padrao_minimo:,.0f} erro MC)"
        )
        if exato is not None:
            print(f"  quantil exato ......... {exato:,}")
        print()
    print(f"{len(arquivos)} arquivos gerados em {args.saida.resolve()}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
