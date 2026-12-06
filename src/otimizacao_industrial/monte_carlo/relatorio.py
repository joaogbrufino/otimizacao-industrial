"""Camada de apresentação: histogramas, tabelas CSV, resumo JSON e relatório Markdown."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import FuncFormatter

from .estatisticas import (
    blocos_histograma,
    largura_bloco_sugerida,
    tabela_frequencia,
)
from .simulacao import AnaliseModelo, ResultadoSimulacao

# Paleta de referência (slots categóricos 1 e 2) e tintas de texto/eixos recessivos.
COR_MODELO = {"disciplina": "#257de0", "composto": "#f47230"}
COR_NEUTRA = "#257de0"
TEXTO = "#191919"
TEXTO_SECUNDARIO = "#666666"
GRADE = "#e6e6e6"

TITULO_MODELO = {
    "disciplina": "Método da disciplina (T = N × X)",
    "composto": "Modelo composto (T = ΣXᵢ, i = 1…N)",
}


def _num(valor: float, casas: int = 0) -> str:
    """Formata no padrão brasileiro: 1.733.429 / 35,01."""
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


def _estilizar(ax: Axes, titulo: str, subtitulo: str, rotulo_x: str) -> None:
    ax.set_title(f"{titulo}\n", loc="left", fontsize=13, color=TEXTO, fontweight="bold")
    ax.text(0, 1.02, subtitulo, transform=ax.transAxes, fontsize=9.5, color=TEXTO_SECUNDARIO)
    ax.set_xlabel(rotulo_x, color=TEXTO_SECUNDARIO)
    ax.set_ylabel("Frequência (nº de simulações)", color=TEXTO_SECUNDARIO)
    ax.grid(axis="y", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#bfbfbf")
    ax.tick_params(colors=TEXTO_SECUNDARIO, length=0)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))


def _salvar(fig: plt.Figure, caminho: Path) -> Path:
    fig.tight_layout()
    fig.savefig(caminho, dpi=150, facecolor="white")
    plt.close(fig)
    return caminho


def histograma_modulos(resultado: ResultadoSimulacao, destino: Path) -> Path:
    """Histograma simples da quantidade de módulos liberados (Normal)."""
    p = resultado.parametros
    r = resultado.resumo_modulos
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(resultado.modulos, bins=40, color=COR_NEUTRA, edgecolor="white", linewidth=1)
    _estilizar(
        ax,
        "Módulos de código liberados por ano",
        f"{_num(p.n_simulacoes)} simulações · N ~ Normal(µ = {_num(p.media_modulos)}, "
        f"σ = {_num(p.desvio_modulos)}) · média {_num(r.media, 1)} · "
        f"variância {_num(r.variancia, 1)}",
        "Módulos liberados no ano",
    )
    return _salvar(fig, destino / "histograma_modulos.png")


def histograma_entregas_por_modulo(resultado: ResultadoSimulacao, destino: Path) -> Path:
    """Histograma simples das entregas por módulo (Poisson) — uma barra por valor inteiro."""
    p = resultado.parametros
    analise = resultado.analises["disciplina"]
    x = analise.resultado.entregas_por_modulo.astype(int)
    r = analise.resumo_entregas_por_modulo
    valores, contagens = np.unique(x, return_counts=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(valores, contagens, width=0.8, color=COR_NEUTRA)
    _estilizar(
        ax,
        "Entregas funcionais por módulo",
        f"{_num(p.n_simulacoes)} simulações · X ~ Poisson(λ = {_num(p.taxa_entregas)}) · "
        f"média {_num(r.media, 2)} · variância {_num(r.variancia, 2)}",
        "Entregas funcionais por módulo no ano",
    )
    return _salvar(fig, destino / "histograma_entregas_por_modulo.png")


def histograma_total(
    resultado: ResultadoSimulacao, nome_modelo: str, destino: Path
) -> tuple[Path, list[tuple[float, int]]]:
    """Histograma em blocos do total de entregas, com o mínimo garantido destacado."""
    p = resultado.parametros
    analise = resultado.analises[nome_modelo]
    total = analise.resultado.total_entregas
    blocos = blocos_histograma(total, largura_bloco_sugerida(total))
    tabela = tabela_frequencia(total, blocos)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    cor = COR_MODELO[nome_modelo]
    ax.hist(total, bins=blocos, color=cor, edgecolor="white", linewidth=0.8)
    cauda = total[total < analise.minimo_garantido]
    ax.hist(cauda, bins=blocos, color=TEXTO_SECUNDARIO, edgecolor="white", linewidth=0.8)
    ax.axvline(analise.minimo_garantido, color=TEXTO, linestyle="--", linewidth=1.5)
    topo = ax.get_ylim()[1]
    ax.annotate(
        f"Mínimo com {_num(p.confianca * 100)}% de confiança:\n"
        f"{_num(analise.minimo_garantido)} entregas/ano",
        xy=(analise.minimo_garantido, topo * 0.55),
        xytext=(0.02, 0.80),
        textcoords="axes fraction",
        color=TEXTO,
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": GRADE},
        arrowprops={"arrowstyle": "->", "color": TEXTO, "linewidth": 1},
    )
    largura = blocos[1] - blocos[0]
    _estilizar(
        ax,
        f"Total de entregas funcionais por ano — {TITULO_MODELO[nome_modelo]}",
        f"{_num(p.n_simulacoes)} simulações · blocos de {_num(largura)} · "
        f"cinza = {_num(p.alfa * 100)}% inferiores (cauda abaixo do mínimo garantido)",
        "Entregas funcionais no ano",
    )
    return _salvar(fig, destino / f"histograma_total_{nome_modelo}.png"), tabela


def grafico_comparacao(resultado: ResultadoSimulacao, destino: Path) -> Path:
    """Os dois modelos em painéis com o mesmo eixo x: mostra o peso da hipótese de correlação."""
    p = resultado.parametros
    analises = list(resultado.analises.items())
    fig, eixos = plt.subplots(
        len(analises), 1, figsize=(10, 3.2 * len(analises) + 0.8), sharex=True
    )
    eixos = np.atleast_1d(eixos)
    for ax, (nome, analise) in zip(eixos, analises, strict=True):
        total = analise.resultado.total_entregas
        ax.hist(
            total,
            bins=blocos_histograma(total, largura_bloco_sugerida(total)),
            color=COR_MODELO[nome],
            linewidth=0,
        )  # sem borda: picos estreitos visíveis
        ax.axvline(analise.minimo_garantido, color=TEXTO, linestyle="--", linewidth=1.2)
        ax.set_title(
            f"{TITULO_MODELO[nome]} — mínimo {_num(analise.minimo_garantido)} · "
            f"desvio-padrão {_num(analise.resumo_total.desvio_padrao)}",
            loc="left",
            fontsize=10.5,
            color=TEXTO,
        )
        ax.set_ylabel("Frequência", color=TEXTO_SECUNDARIO)
        ax.grid(axis="y", color=GRADE, linewidth=0.8)
        ax.set_axisbelow(True)
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color("#bfbfbf")
        ax.tick_params(colors=TEXTO_SECUNDARIO, length=0)
    eixos[-1].set_xlabel("Entregas funcionais no ano", color=TEXTO_SECUNDARIO)
    eixos[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))
    fig.suptitle(
        "Comparação dos modelos — mesmo eixo, mesma amostra de módulos\n"
        f"{_num(p.n_simulacoes)} simulações · linha tracejada = mínimo com "
        f"{_num(p.confianca * 100)}% de confiança",
        x=0.01,
        ha="left",
        fontsize=12,
        color=TEXTO,
    )
    return _salvar(fig, destino / "comparacao_modelos.png")


def _escrever_csv(caminho: Path, cabecalho: list[str], linhas) -> Path:
    with caminho.open("w", newline="", encoding="utf-8") as f:
        escritor = csv.writer(f)
        escritor.writerow(cabecalho)
        escritor.writerows(linhas)
    return caminho


def exportar_simulacoes(resultado: ResultadoSimulacao, destino: Path) -> Path:
    """Uma linha por iteração, no mesmo formato das colunas da planilha da aula."""
    a = resultado.analises
    colunas = [np.arange(1, resultado.modulos.size + 1), resultado.modulos]
    cabecalho = ["simulacao", "modulos"]
    if "disciplina" in a:
        colunas += [
            a["disciplina"].resultado.entregas_por_modulo.astype(int),
            a["disciplina"].resultado.total_entregas,
        ]
        cabecalho += ["entregas_por_modulo", "total_disciplina"]
    if "composto" in a:
        colunas.append(a["composto"].resultado.total_entregas)
        cabecalho.append("total_composto")
    return _escrever_csv(destino / "simulacoes.csv", cabecalho, zip(*colunas, strict=True))


def _resumo_analise(analise: AnaliseModelo) -> dict:
    dados = {
        "descricao": analise.resultado.descricao,
        "entregas_por_modulo": analise.resumo_entregas_por_modulo.como_dict(),
        "total_entregas": analise.resumo_total.como_dict(),
        "minimo_garantido": analise.minimo_garantido,
        "erro_padrao_bootstrap": analise.erro_padrao_minimo,
        "confianca_empirica": analise.confianca_empirica,
    }
    if analise.analitico is not None:
        dados["analitico"] = analise.analitico.como_dict()
        dados["erro_relativo_vs_exato"] = analise.erro_relativo_analitico
    return dados


def exportar_resumo_json(resultado: ResultadoSimulacao, destino: Path) -> Path:
    p = resultado.parametros
    conteudo = {
        "parametros": {
            "media_modulos": p.media_modulos,
            "desvio_modulos": p.desvio_modulos,
            "taxa_entregas": p.taxa_entregas,
            "n_simulacoes": p.n_simulacoes,
            "confianca": p.confianca,
            "semente": p.semente,
            "posicao_ordenada": p.posicao_quantil,
        },
        "modulos": resultado.resumo_modulos.como_dict(),
        "modelos": {nome: _resumo_analise(a) for nome, a in resultado.analises.items()},
    }
    caminho = destino / "resumo.json"
    caminho.write_text(json.dumps(conteudo, indent=2, ensure_ascii=False), encoding="utf-8")
    return caminho


def _linha_modelo(nome: str, a: AnaliseModelo) -> str:
    exato = a.analitico.quantil_exato if a.analitico else float("nan")
    erro = (a.erro_relativo_analitico or 0.0) * 100
    return (
        f"| {TITULO_MODELO[nome]} | {_num(a.resumo_total.media)} | "
        f"{_num(a.resumo_total.variancia)} | {_num(a.resumo_total.desvio_padrao)} | "
        f"**{_num(a.minimo_garantido)}** | ± {_num(a.erro_padrao_minimo)} | "
        f"{_num(exato)} | {_num(erro, 2)}% |"
    )


def exportar_markdown(resultado: ResultadoSimulacao, destino: Path) -> Path:
    """Relatório legível com as respostas pedidas e as tabelas de estatísticas."""
    p = resultado.parametros
    rm = resultado.resumo_modulos
    a = resultado.analises
    disc, comp = a["disciplina"], a["composto"]
    rx = disc.resumo_entregas_por_modulo
    conf = _num(p.confianca * 100)

    texto = f"""# Resultados — Simulação de Entrega de Componentes de Software

> Gerado por `monte-carlo-entregas` · {_num(p.n_simulacoes)} simulações ·
> semente {p.semente} · confiança {conf}% (posição {p.posicao_quantil} da amostra ordenada).

## Resposta à gerência de produto

| Abordagem | Mínimo de entregas funcionais/ano com {conf}% de confiança |
|-----------|------------------------------:|
| Método da disciplina (`T = N × X`, como na planilha) | **{_num(disc.minimo_garantido)}** |
| Modelo composto (módulos independentes) | **{_num(comp.minimo_garantido)}** |

Com {conf}% de confiança, a divisão SX entrega **pelo menos {_num(comp.minimo_garantido)}
entregas funcionais por ano** quando cada módulo produz de forma independente (modelo
composto). Pelo procedimento da planilha usado em aula, que multiplica os módulos por um
único sorteio de Poisson, o mínimo é **{_num(disc.minimo_garantido)}**. A diferença vem da
hipótese de correlação entre módulos — ver `docs/modelagem-matematica.md`.

## Quantidade de módulos liberados — N ~ Normal({_num(p.media_modulos)}; {_num(p.desvio_modulos)})

| Média | Variância (VAR.A) | Desvio-padrão | Mínimo | Máximo |
|------:|------------------:|--------------:|-------:|-------:|
| {_num(rm.media, 2)} | {_num(rm.variancia, 2)} | {_num(rm.desvio_padrao, 2)} | {_num(rm.minimo)} | {_num(rm.maximo)} |

![Histograma dos módulos](histograma_modulos.png)

## Entregas por módulo — X ~ Poisson({_num(p.taxa_entregas)})

| Média | Variância (VAR.A) | Desvio-padrão | Mínimo | Máximo |
|------:|------------------:|--------------:|-------:|-------:|
| {_num(rx.media, 4)} | {_num(rx.variancia, 4)} | {_num(rx.desvio_padrao, 4)} | {_num(rx.minimo)} | {_num(rx.maximo)} |

Na Poisson, média e variância coincidem (λ = {_num(p.taxa_entregas)}); a simulação confirma.

![Histograma das entregas por módulo](histograma_entregas_por_modulo.png)

## Total de entregas funcionais por ano

| Modelo | Média | Variância (VAR.A) | Desvio-padrão | Mínimo ({conf}%) | Erro MC (bootstrap) | Quantil exato | Desvio vs exato |
|--------|------:|------------------:|--------------:|-----------------:|--------------------:|--------------:|----------------:|
{_linha_modelo("disciplina", disc)}
{_linha_modelo("composto", comp)}

O "quantil exato" é calculado sem simulação (ver `analitico.py`) e serve como prova real
de que o código está correto: o mínimo simulado fica dentro do erro de Monte Carlo.

![Histograma do total — método da disciplina](histograma_total_disciplina.png)

![Histograma do total — modelo composto](histograma_total_composto.png)

![Comparação dos modelos](comparacao_modelos.png)

## Arquivos

- `simulacoes.csv` — as {_num(p.n_simulacoes)} iterações (equivalente às colunas da planilha).
- `blocos_total_disciplina.csv`, `blocos_total_composto.csv` — tabelas Bloco × Frequência.
- `resumo.json` — todos os números deste relatório em formato estruturado.
"""
    caminho = destino / "RESULTADOS.md"
    caminho.write_text(texto, encoding="utf-8")
    return caminho


def gerar_relatorio(resultado: ResultadoSimulacao, destino: Path) -> list[Path]:
    """Gera todos os artefatos de saída no diretório ``destino``."""
    destino.mkdir(parents=True, exist_ok=True)
    arquivos = [
        histograma_modulos(resultado, destino),
        histograma_entregas_por_modulo(resultado, destino),
    ]
    for nome in resultado.analises:
        figura, tabela = histograma_total(resultado, nome, destino)
        arquivos.append(figura)
        arquivos.append(
            _escrever_csv(destino / f"blocos_total_{nome}.csv", ["bloco", "frequencia"], tabela)
        )
    arquivos += [
        grafico_comparacao(resultado, destino),
        exportar_simulacoes(resultado, destino),
        exportar_resumo_json(resultado, destino),
        exportar_markdown(resultado, destino),
    ]
    return arquivos
