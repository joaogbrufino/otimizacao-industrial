"""Gera o trabalho acadêmico em PDF (ABNT, UniRV) com os resultados da simulação.

Disciplina de Matemática Computacional — Bacharelado em Engenharia de Software (UniRV).

Formatação conforme o Manual para Padronização de Trabalhos Acadêmicos da UniRV:
A4, margens 3 cm (superior/esquerda) e 2 cm (inferior/direita), fonte Arial (Liberation
Sans, métrica idêntica), corpo 12 pt justificado com espaçamento 1,5 e recuo de 1,25 cm,
paginação no canto superior direito contada desde a capa e exibida a partir da Introdução.

Uso:
    python scripts/gerar_relatorio_unirv.py [--saida docs/relatorio/Relatorio_Monte_Carlo_UniRV.pdf]

Os números são recalculados pela própria simulação (semente 42), não digitados à mão.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from otimizacao_industrial.monte_carlo import ParametrosSimulacao, executar_simulacao
from otimizacao_industrial.monte_carlo.estatisticas import (
    blocos_histograma,
    largura_bloco_sugerida,
)

# --------------------------------------------------------------------------- identificação
INSTITUICAO = "UNIVERSIDADE DE RIO VERDE (UniRV)"
CURSO = "FACULDADE DE ENGENHARIA DE SOFTWARE"
AUTOR = "JOÃO GUILHERME BATISTA RUFINO"
TITULO = "SIMULAÇÃO DE MONTE CARLO: ENTREGAS FUNCIONAIS DE COMPONENTES DE SOFTWARE"
PROFESSOR = "Me. Darlan Marques Gomes Rodrigues"  # vazio = não exibe
DISCIPLINA = "Matemática Computacional"
CIDADE = "RIO VERDE, GO"
ANO = "2026"
DATA_ACESSO = "6 dez. 2026"
REPOSITORIO = "https://github.com/joaogbrufino/otimizacao-industrial"

RAIZ = Path(__file__).resolve().parents[1]
LOGO = RAIZ / "docs" / "relatorio" / "assets" / "logo-unirv.png"

# --------------------------------------------------------------------------- aparência
VERDE_UNIRV = "#0b5132"
COR_DISCIPLINA = "#257de0"
COR_COMPOSTO = "#f47230"
TEXTO = "#191919"
TEXTO_SEC = "#555555"
GRADE = "#e3e3e3"

FONTES = Path("/usr/share/fonts/truetype/liberation")
MARGEM_SUP, MARGEM_ESQ, MARGEM_INF, MARGEM_DIR = 3 * cm, 3 * cm, 2 * cm, 2 * cm
LARGURA_UTIL = A4[0] - MARGEM_ESQ - MARGEM_DIR


def _registrar_fontes() -> None:
    for nome, arquivo in {
        "Arial": "LiberationSans-Regular.ttf",
        "Arial-Bold": "LiberationSans-Bold.ttf",
        "Arial-Italic": "LiberationSans-Italic.ttf",
        "Arial-BoldItalic": "LiberationSans-BoldItalic.ttf",
        "Mono": "LiberationMono-Regular.ttf",
    }.items():
        pdfmetrics.registerFont(TTFont(nome, str(FONTES / arquivo)))
    pdfmetrics.registerFontFamily(
        "Arial",
        normal="Arial",
        bold="Arial-Bold",
        italic="Arial-Italic",
        boldItalic="Arial-BoldItalic",
    )
    for arquivo in FONTES.glob("LiberationSans-*.ttf"):
        font_manager.fontManager.addfont(str(arquivo))
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
        }
    )


# --------------------------------------------------------------------------- estilos
def _estilos() -> dict[str, ParagraphStyle]:
    base = {"fontName": "Arial", "textColor": colors.black}
    return {
        "corpo": ParagraphStyle(
            "corpo",
            **base,
            fontSize=12,
            leading=18,
            alignment=TA_JUSTIFY,
            firstLineIndent=1.25 * cm,
            spaceAfter=6,
        ),
        "h1": ParagraphStyle(
            "h1",
            fontName="Arial-Bold",
            fontSize=12,
            leading=18,
            spaceBefore=18,
            spaceAfter=12,
            keepWithNext=True,
        ),
        "h2": ParagraphStyle(
            "h2",
            fontName="Arial-Bold",
            fontSize=12,
            leading=18,
            spaceBefore=12,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "titulo_centro": ParagraphStyle(
            "titulo_centro",
            fontName="Arial-Bold",
            fontSize=12,
            leading=18,
            alignment=TA_CENTER,
            spaceAfter=18,
        ),
        "legenda": ParagraphStyle(
            "legenda",
            **base,
            fontSize=11,
            leading=13.2,
            alignment=TA_LEFT,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "fonte": ParagraphStyle(
            "fonte", **base, fontSize=10, leading=12, spaceBefore=4, spaceAfter=12
        ),
        "celula": ParagraphStyle("celula", **base, fontSize=11, leading=13.2),
        "celula_dir": ParagraphStyle("celula_dir", **base, fontSize=11, leading=13.2, alignment=2),
        "celula_neg": ParagraphStyle(
            "celula_neg", fontName="Arial-Bold", fontSize=11, leading=13.2
        ),
        "referencia": ParagraphStyle(
            "referencia", **base, fontSize=12, leading=14.4, alignment=TA_LEFT, spaceAfter=12
        ),
        "eq_num": ParagraphStyle("eq_num", **base, fontSize=12, leading=14, alignment=2),
        "natureza": ParagraphStyle(
            "natureza", **base, fontSize=11, leading=13.2, alignment=TA_JUSTIFY
        ),
    }


def _num(valor: float, casas: int = 0) -> str:
    texto = f"{valor:,.{casas}f}"
    return texto.replace(",", "§").replace(".", ",").replace("§", ".")


# --------------------------------------------------------------------------- equações
def _equacao(latex: str, pasta: Path, nome: str) -> Image:
    """Renderiza a equação com corpo de 12 pt, no mesmo tamanho do texto."""
    dpi = 400
    with plt.rc_context({"mathtext.fontset": "dejavusans"}):
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=12, color="black")
        caminho = pasta / f"eq_{nome}.png"
        fig.savefig(caminho, dpi=dpi, bbox_inches="tight", pad_inches=0.03, transparent=True)
        plt.close(fig)
    img = Image(str(caminho))
    img.drawWidth = img.imageWidth / dpi * 72
    img.drawHeight = img.imageHeight / dpi * 72
    return img


def _bloco_equacao(img: Image, numero: int, est: dict) -> Table:
    tabela = Table(
        [[img, Paragraph(f"({numero})", est["eq_num"])]],
        colWidths=[LARGURA_UTIL - 1.5 * cm, 1.5 * cm],
    )
    tabela.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (0, 0), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tabela


# --------------------------------------------------------------------------- figuras
def _eixo_limpo(ax, rotulo_x: str, rotulo_y: str = "Frequência (nº de simulações)") -> None:
    ax.set_xlabel(rotulo_x, color=TEXTO_SEC, fontsize=10)
    ax.set_ylabel(rotulo_y, color=TEXTO_SEC, fontsize=10)
    ax.grid(axis="y", color=GRADE, linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#b0b0b0")
    ax.tick_params(colors=TEXTO_SEC, length=0, labelsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))


def _salvar_figura(fig, pasta: Path, nome: str, largura_cm: float = 15.5) -> Image:
    caminho = pasta / f"{nome}.png"
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, facecolor="white")
    plt.close(fig)
    img = Image(str(caminho))
    proporcao = img.imageHeight / img.imageWidth
    img.drawWidth = largura_cm * cm
    img.drawHeight = largura_cm * cm * proporcao
    return img


def _fig_modulos(res, pasta: Path) -> Image:
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.hist(res.modulos, bins=40, color=VERDE_UNIRV, edgecolor="white", linewidth=0.8)
    _eixo_limpo(ax, "Módulos de código liberados no ano")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))
    return _salvar_figura(fig, pasta, "fig_modulos")


def _fig_entregas(res, pasta: Path) -> Image:
    x = res.analises["disciplina"].resultado.entregas_por_modulo.astype(int)
    valores, contagens = np.unique(x, return_counts=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.bar(valores, contagens, width=0.8, color=VERDE_UNIRV)
    _eixo_limpo(ax, "Entregas funcionais por módulo no ano")
    return _salvar_figura(fig, pasta, "fig_entregas")


def _fig_total(res, nome: str, cor: str, pasta: Path) -> Image:
    analise = res.analises[nome]
    total = analise.resultado.total_entregas
    blocos = blocos_histograma(total, largura_bloco_sugerida(total))
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.hist(total, bins=blocos, color=cor, edgecolor="white", linewidth=0.6)
    ax.hist(
        total[total < analise.minimo_garantido],
        bins=blocos,
        color="#6b6b6b",
        edgecolor="white",
        linewidth=0.6,
    )
    ax.axvline(analise.minimo_garantido, color=TEXTO, linestyle="--", linewidth=1.3)
    topo = ax.get_ylim()[1]
    ax.annotate(
        f"Mínimo com 99% de confiança:\n{_num(analise.minimo_garantido)} entregas/ano",
        xy=(analise.minimo_garantido, topo * 0.55),
        xytext=(0.02, 0.80),
        textcoords="axes fraction",
        fontsize=9,
        color=TEXTO,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": GRADE},
        arrowprops={"arrowstyle": "->", "color": TEXTO, "linewidth": 0.9},
    )
    _eixo_limpo(ax, f"Entregas funcionais no ano (blocos de {_num(blocos[1] - blocos[0])})")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))
    return _salvar_figura(fig, pasta, f"fig_total_{nome}")


def _fig_comparacao(res, pasta: Path) -> Image:
    fig, eixos = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True)
    rotulos = {
        "disciplina": "Método da disciplina (T = N × X)",
        "composto": "Modelo composto (T = soma de N Poissons independentes)",
    }
    for ax, (nome, cor) in zip(
        eixos, [("disciplina", COR_DISCIPLINA), ("composto", COR_COMPOSTO)], strict=True
    ):
        a = res.analises[nome]
        total = a.resultado.total_entregas
        ax.hist(
            total,
            bins=blocos_histograma(total, largura_bloco_sugerida(total)),
            color=cor,
            linewidth=0,
        )
        ax.axvline(a.minimo_garantido, color=TEXTO, linestyle="--", linewidth=1.1)
        ax.set_title(
            f"{rotulos[nome]} — mínimo {_num(a.minimo_garantido)}",
            loc="left",
            fontsize=9.5,
            color=TEXTO,
        )
        _eixo_limpo(ax, "", "Frequência")
    eixos[-1].set_xlabel("Entregas funcionais no ano", color=TEXTO_SEC, fontsize=10)
    eixos[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: _num(v)))
    return _salvar_figura(fig, pasta, "fig_comparacao")


# --------------------------------------------------------------------------- tabelas
def _tabela_abnt(dados, larguras, est, destaque_ultima_col=False) -> Table:
    """Tabela no padrão IBGE/ABNT: traços horizontais no topo, sob o cabeçalho e na base."""
    linhas = []
    for i, linha in enumerate(dados):
        celulas = []
        for j, valor in enumerate(linha):
            estilo = (
                est["celula_neg"] if i == 0 else (est["celula"] if j == 0 else est["celula_dir"])
            )
            celulas.append(Paragraph(str(valor), estilo))
        linhas.append(celulas)
    t = Table(linhas, colWidths=larguras, repeatRows=1, hAlign="CENTER")
    t.setStyle(
        TableStyle(
            [
                ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.black),
                ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def _quadro(dados, larguras, est) -> Table:
    """Quadro (informação textual): bordas fechadas, conforme ABNT."""
    linhas = [
        [Paragraph(str(v), est["celula_neg"] if i == 0 else est["celula"]) for v in linha]
        for i, linha in enumerate(dados)
    ]
    t = Table(linhas, colWidths=larguras, repeatRows=1, hAlign="CENTER")
    t.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef3ef")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


FONTE_AUTOR = f"Fonte: elaborado pelo autor ({ANO})."
SUB_I = "<sub rise='2' size='9'>i</sub>"
SUB_T = "<sub rise='2' size='9'>T</sub>"


class _Contador:
    def __init__(self) -> None:
        self.n = {"Tabela": 0, "Figura": 0, "Quadro": 0}

    def __call__(self, tipo: str) -> int:
        self.n[tipo] += 1
        return self.n[tipo]


def _ilustracao(
    tipo: str, titulo: str, corpo, est, contador: _Contador, fonte: str = FONTE_AUTOR
) -> KeepTogether:
    numero = contador(tipo)
    return KeepTogether(
        [
            Paragraph(f"{tipo} {numero} – {titulo}", est["legenda"]),
            corpo,
            Paragraph(fonte, est["fonte"]),
        ]
    )


# --------------------------------------------------------------------------- documento
class RelatorioUniRV(BaseDocTemplate):
    def __init__(self, caminho: str, **kw) -> None:
        super().__init__(
            caminho,
            pagesize=A4,
            leftMargin=MARGEM_ESQ,
            rightMargin=MARGEM_DIR,
            topMargin=MARGEM_SUP,
            bottomMargin=MARGEM_INF,
            title="Simulação de Monte Carlo: entregas funcionais de componentes de software",
            author=AUTOR.title(),
            subject=f"{DISCIPLINA} — Engenharia de Software — UniRV",
            **kw,
        )
        quadro = Frame(
            MARGEM_ESQ,
            MARGEM_INF,
            LARGURA_UTIL,
            A4[1] - MARGEM_SUP - MARGEM_INF,
            id="normal",
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates(
            [
                PageTemplate("capa", [quadro], onPage=self._capa),
                PageTemplate("rosto", [quadro], onPage=self._rosto),
                PageTemplate("pre", [quadro]),
                PageTemplate("texto", [quadro], onPage=self._numerar),
            ]
        )

    # Paginação UniRV: contagem desde a capa (capa = 0), visível a partir da Introdução.
    @staticmethod
    def _numerar(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Arial", 11)
        canvas.drawRightString(A4[0] - MARGEM_DIR, A4[1] - 2 * cm, str(canvas.getPageNumber() - 1))
        canvas.restoreState()

    @staticmethod
    def _centro(canvas, y: float, texto: str, fonte: str = "Arial-Bold", tam: float = 12):
        canvas.setFont(fonte, tam)
        canvas.drawCentredString(MARGEM_ESQ + LARGURA_UTIL / 2, y, texto)

    @staticmethod
    def _quebrar(texto: str, fonte: str, tam: float, largura: float) -> list[str]:
        linhas, atual = [], ""
        for palavra in texto.split():
            teste = f"{atual} {palavra}".strip()
            if pdfmetrics.stringWidth(teste, fonte, tam) <= largura:
                atual = teste
            else:
                linhas.append(atual)
                atual = palavra
        return [*linhas, atual]

    def _cidade_ano(self, canvas) -> None:
        self._centro(canvas, MARGEM_INF + 18, CIDADE)
        self._centro(canvas, MARGEM_INF, ANO)

    def _titulo(self, canvas, y: float, tam: float) -> float:
        for linha in self._quebrar(TITULO, "Arial-Bold", tam, LARGURA_UTIL - 1 * cm):
            self._centro(canvas, y, linha, tam=tam)
            y -= tam * 1.5
        return y

    def _capa(self, canvas, doc) -> None:
        canvas.saveState()
        topo = A4[1] - MARGEM_SUP
        if LOGO.exists():
            largura, altura = 4.2 * cm, 4.2 * cm * 46 / 135
            canvas.drawImage(
                str(LOGO),
                MARGEM_ESQ + (LARGURA_UTIL - largura) / 2,
                topo - altura + 0.6 * cm,
                largura,
                altura,
            )
            topo -= altura + 0.2 * cm
        self._centro(canvas, topo - 12, INSTITUICAO)
        self._centro(canvas, topo - 30, CURSO)
        canvas.setStrokeColor(colors.HexColor(VERDE_UNIRV))
        canvas.setLineWidth(1.2)
        meio = MARGEM_ESQ + LARGURA_UTIL / 2
        canvas.line(meio - 3 * cm, topo - 42, meio + 3 * cm, topo - 42)
        self._centro(canvas, A4[1] - 10.5 * cm, AUTOR)
        self._titulo(canvas, A4[1] - 15 * cm, 14)
        self._cidade_ano(canvas)
        canvas.restoreState()

    def _rosto(self, canvas, doc) -> None:
        canvas.saveState()
        topo = A4[1] - MARGEM_SUP
        self._centro(canvas, topo - 12, AUTOR)
        y = self._titulo(canvas, A4[1] - 11 * cm, 12)
        canvas.restoreState()
        natureza = Paragraph(
            f"Trabalho apresentado à disciplina de {DISCIPLINA} do curso de Bacharelado "
            "em Engenharia de Software da Universidade de Rio Verde (UniRV), como requisito "
            "parcial para avaliação da disciplina."
            + (f"<br/><br/>Professor: {PROFESSOR}" if PROFESSOR else ""),
            _estilos()["natureza"],
        )
        largura = LARGURA_UTIL - 8 * cm
        _, altura = natureza.wrap(largura, 10 * cm)
        natureza.drawOn(canvas, MARGEM_ESQ + 8 * cm, y - 1.2 * cm - altura)
        canvas.saveState()
        self._cidade_ano(canvas)
        canvas.restoreState()

    def afterFlowable(self, flowable) -> None:  # noqa: N802 (API do reportlab)
        if isinstance(flowable, Paragraph) and flowable.style.name in ("h1", "h2", "h1_sem"):
            nivel = 0 if flowable.style.name in ("h1", "h1_sem") else 1
            texto = flowable.getPlainText()
            chave = f"sec-{abs(hash(texto))}"
            self.canv.bookmarkPage(chave)
            self.canv.addOutlineEntry(texto, chave, level=nivel, closed=False)
            self.notify("TOCEntry", (nivel, texto, self.page - 1, chave))


def _conteudo(res, pasta: Path) -> list:
    est = _estilos()
    est["h1_sem"] = ParagraphStyle("h1_sem", parent=est["h1"], alignment=TA_CENTER)
    p = res.parametros
    disc, comp = res.analises["disciplina"], res.analises["composto"]
    rm, rx = res.resumo_modulos, disc.resumo_entregas_por_modulo
    cont = _Contador()
    conf = _num(p.confianca * 100)
    razao_var = disc.analitico.variancia / comp.analitico.variancia
    cont_eq = [0]

    def P(texto: str, estilo: str = "corpo") -> Paragraph:  # noqa: N802
        return Paragraph(texto, est[estilo])

    def eq(latex: str, nome: str) -> Table:
        cont_eq[0] += 1
        return _bloco_equacao(_equacao(latex, pasta, nome), cont_eq[0], est)

    h = []

    # ----- capa e folha de rosto (desenhadas nos modelos de página)
    h += [NextPageTemplate("rosto"), Spacer(1, 1), PageBreak()]
    h += [NextPageTemplate("pre"), Spacer(1, 1), PageBreak()]

    # ----- sumário
    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.levelStyles = [
        ParagraphStyle("toc1", fontName="Arial-Bold", fontSize=12, leading=18),
        ParagraphStyle("toc2", fontName="Arial", fontSize=12, leading=18, leftIndent=0.6 * cm),
    ]
    h += [P("SUMÁRIO", "titulo_centro"), toc, NextPageTemplate("texto"), PageBreak()]

    # ----- 1 introdução
    h += [
        P("1 INTRODUÇÃO", "h1"),
        P(
            "A Simulação de Monte Carlo é uma técnica que resolve problemas com incerteza "
            "repetindo muitas vezes um experimento aleatório. Cada repetição sorteia valores "
            "para as variáveis de entrada segundo suas distribuições de probabilidade, e o "
            "conjunto de resultados mostra não só o valor esperado, mas também a chance de "
            "cada cenário acontecer (METROPOLIS; ULAM, 1949)."
        ),
        P(
            f"Este trabalho, da disciplina de {DISCIPLINA}, resolve o exercício "
            "“Simulação de Entrega de Componentes de Software”. O objetivo é estimar, com "
            f"{_num(p.n_simulacoes)} simulações, a quantidade mínima de entregas funcionais "
            f"que uma divisão de engenharia de software realiza por ano com {conf}% de "
            "confiança. A simulação foi implementada em Python, e os resultados são "
            "apresentados com média, variância, histogramas e a resposta final ao problema."
        ),
    ]

    # ----- 2 problema
    h += [
        P("2 DESCRIÇÃO DO PROBLEMA", "h1"),
        P(
            f"A divisão SX libera, em média, {_num(p.media_modulos)} módulos de código por ano, "
            f"com desvio-padrão de {_num(p.desvio_modulos)} módulos, segundo uma distribuição "
            f"normal. Cada módulo gera, em média, {_num(p.taxa_entregas)} entregas funcionais "
            "por ano (subcomponentes, <i>endpoints</i> ou funcionalidades), segundo uma "
            "distribuição de Poisson. A gerência de produto quer saber qual é a quantidade "
            f"mínima de entregas por ano considerando um nível de confiança de {conf}%. O "
            "Quadro 1 resume as variáveis do problema."
        ),
        _ilustracao(
            "Quadro",
            "Variáveis do problema",
            _quadro(
                [
                    ["Variável", "Significado", "Distribuição"],
                    [
                        "N",
                        "Módulos de código liberados no ano",
                        f"Normal (µ = {_num(p.media_modulos)}; σ = {_num(p.desvio_modulos)})",
                    ],
                    [
                        "X",
                        "Entregas funcionais de um módulo no ano",
                        f"Poisson (λ = {_num(p.taxa_entregas)})",
                    ],
                    ["T", "Total de entregas funcionais no ano", "Resultado da simulação"],
                ],
                [2.2 * cm, 6.6 * cm, 7.2 * cm],
                est,
            ),
            est,
            cont,
        ),
    ]

    # ----- 3 modelagem
    h += [
        P("3 MODELAGEM MATEMÁTICA", "h1"),
        P("3.1 Distribuições utilizadas", "h2"),
        P(
            "A distribuição normal representa grandezas contínuas que variam de forma "
            "simétrica em torno da média µ, com dispersão medida pelo desvio-padrão σ. A "
            "distribuição de Poisson representa contagens de eventos, como o número de "
            "entregas, e tem média e variância iguais à taxa λ. Ela também é aditiva: a soma de "
            "variáveis de Poisson independentes continua sendo uma Poisson, com taxa igual à "
            "soma das taxas."
        ),
        P(f"3.2 Mínimo com {conf}% de confiança", "h2"),
        P(
            "Dizer que a divisão realiza <i>pelo menos</i> t entregas com 99% de confiança "
            "significa que apenas 1% dos cenários fica abaixo de t. Esse valor é o quantil de "
            f"1% do total T (Equação 1), em que F{SUB_T} é a função de distribuição acumulada "
            "e α&nbsp;=&nbsp;0,01."
        ),
        eq(r"t_{0{,}99} = \min\{\, t : F_T(t) \geq \alpha \,\}", "quantil"),
        P(
            "Na prática, basta ordenar os resultados das simulações do menor para o maior e "
            f"ler a posição {_num(p.n_simulacoes)} × 0,01 = {p.posicao_quantil}, o mesmo "
            "procedimento usado em aula na planilha eletrônica."
        ),
        P("3.3 Como combinar módulos e entregas", "h2"),
        P(
            "O enunciado permite duas formas de calcular o total anual. Na primeira, que "
            "reproduz a planilha vista em aula (coluna “=B2*C2”), cada simulação sorteia um "
            "número de módulos N e um único valor de entregas X, e o total é o produto "
            "(Equação 2). Isso supõe que todos os módulos do ano produzem a mesma quantidade."
        ),
        eq(
            r"T = N \cdot X, \qquad \mathrm{Var}[T] = \sigma^2\lambda + \sigma^2\lambda^2 "
            r"+ \mu^2\lambda",
            "modelo_a",
        ),
        P(
            f"Na segunda, chamada aqui de modelo composto, cada módulo i gera X{SUB_I} entregas "
            "de forma independente, e o total é a soma de todos eles. Pela propriedade aditiva, "
            "essa soma é uma Poisson com taxa λN (Equação 3), o que permite simular cada "
            "iteração com um único sorteio, em vez de somar cerca de 50.000 valores."
        ),
        eq(
            r"T = \sum_{i=1}^{N} X_i, \qquad T \mid N \sim \mathrm{Poisson}(\lambda N), "
            r"\qquad \mathrm{Var}[T] = \lambda\mu + \lambda^2\sigma^2",
            "modelo_b",
        ),
        P(
            "As duas formas têm a mesma média, λµ = 1.750.000 entregas por ano, mas "
            "variâncias muito diferentes, como mostram os resultados."
        ),
    ]

    # ----- 4 implementação
    h += [
        P("4 IMPLEMENTAÇÃO EM PYTHON", "h1"),
        P(
            "A simulação foi desenvolvida em Python com as bibliotecas NumPy "
            "(HARRIS <i>et al.</i>, 2020), SciPy (VIRTANEN <i>et al.</i>, 2020) e Matplotlib. "
            "O código separa parâmetros, modelos de simulação, cálculos estatísticos e geração "
            "de gráficos. A semente do gerador aleatório é fixa (42), então qualquer pessoa "
            "obtém exatamente os mesmos números ao rodar o programa. O Quadro 2 mostra como "
            "cada passo da planilha usada em aula foi traduzido para o código."
        ),
        _ilustracao(
            "Quadro",
            "Correspondência entre a planilha e o código Python",
            _quadro(
                [
                    ["Passo na planilha", "Código em Python"],
                    [
                        "Geração de números aleatórios (Normal e Poisson)",
                        "rng.normal e rng.poisson (NumPy)",
                    ],
                    ["Total por linha: =B2*C2", "ModeloDisciplina.simular"],
                    ["=MÉDIA, =VAR.A, =MÍNIMO, =MÁXIMO", "função resumir"],
                    ["Histograma em blocos", "blocos_histograma e tabela_frequencia"],
                    ["Classificar e ler a 100ª posição", "função quantil_inferior"],
                ],
                [8 * cm, 8 * cm],
                est,
            ),
            est,
            cont,
        ),
        P(
            "Para conferir se o programa está correto, o resultado simulado foi comparado com "
            "o valor exato calculado pelas fórmulas da Seção 3, sem sorteios. O projeto também "
            "tem testes automatizados. A resolução direta do exercício está no arquivo "
            f"exercicio.py, dentro do repositório do projeto (RUFINO, {ANO})."
        ),
    ]

    # ----- 5 resultados
    h += [
        P("5 RESULTADOS", "h1"),
        P("5.1 Módulos liberados e entregas por módulo", "h2"),
        P(
            "A Tabela 1 resume as duas variáveis de entrada. Os valores simulados ficam "
            "próximos dos parâmetros do enunciado: a média de módulos é praticamente 50.000, "
            "e as entregas por módulo têm média e variância próximas de 35, como esperado "
            "para uma Poisson. As Figuras 1 e 2 mostram os histogramas."
        ),
        _ilustracao(
            "Tabela",
            "Estatísticas das variáveis de entrada simuladas",
            _tabela_abnt(
                [
                    ["Estatística", "Módulos por ano (N)", "Entregas por módulo (X)"],
                    ["Média", _num(rm.media, 2), _num(rx.media, 4)],
                    ["Variância amostral", _num(rm.variancia, 2), _num(rx.variancia, 4)],
                    ["Desvio-padrão", _num(rm.desvio_padrao, 2), _num(rx.desvio_padrao, 4)],
                    [
                        "Mínimo / máximo",
                        f"{_num(rm.minimo)} / {_num(rm.maximo)}",
                        f"{_num(rx.minimo)} / {_num(rx.maximo)}",
                    ],
                ],
                [5.4 * cm, 5.3 * cm, 5.3 * cm],
                est,
            ),
            est,
            cont,
        ),
        _ilustracao(
            "Figura",
            "Histograma da quantidade de módulos liberados por ano",
            _fig_modulos(res, pasta),
            est,
            cont,
        ),
        _ilustracao(
            "Figura",
            "Histograma das entregas funcionais por módulo",
            _fig_entregas(res, pasta),
            est,
            cont,
        ),
        P("5.2 Total de entregas e mínimo com 99% de confiança", "h2"),
        P(
            "A Tabela 2 traz a resposta ao problema. Pelo método da planilha, a divisão "
            f"realiza pelo menos <b>{_num(disc.minimo_garantido)}</b> entregas funcionais por "
            f"ano com {conf}% de confiança. Pelo modelo composto, o mínimo é "
            f"<b>{_num(comp.minimo_garantido)}</b>. Nos dois casos, o valor simulado ficou "
            "muito próximo do valor exato, com diferença menor que o erro esperado da "
            "simulação."
        ),
        _ilustracao(
            "Tabela",
            "Total anual de entregas funcionais",
            _tabela_abnt(
                [
                    ["Estatística", "Método da planilha", "Modelo composto"],
                    ["Média", _num(disc.resumo_total.media), _num(comp.resumo_total.media)],
                    [
                        "Desvio-padrão",
                        _num(disc.resumo_total.desvio_padrao),
                        _num(comp.resumo_total.desvio_padrao),
                    ],
                    [
                        f"<b>Mínimo com {conf}% (simulado)</b>",
                        f"<b>{_num(disc.minimo_garantido)}</b>",
                        f"<b>{_num(comp.minimo_garantido)}</b>",
                    ],
                    [
                        f"Mínimo com {conf}% (valor exato)",
                        _num(disc.analitico.quantil_exato),
                        _num(comp.analitico.quantil_exato),
                    ],
                    [
                        "Erro da simulação",
                        f"± {_num(disc.erro_padrao_minimo)}",
                        f"± {_num(comp.erro_padrao_minimo)}",
                    ],
                ],
                [5.6 * cm, 5.2 * cm, 5.2 * cm],
                est,
            ),
            est,
            cont,
        ),
        P(
            "As Figuras 3 e 4 mostram os histogramas em blocos do total anual. A parte cinza "
            f"são os {_num(p.alfa * 100)}% piores cenários, e a linha tracejada marca o "
            "mínimo garantido."
        ),
        _ilustracao(
            "Figura",
            "Total anual de entregas pelo método da planilha",
            _fig_total(res, "disciplina", COR_DISCIPLINA, pasta),
            est,
            cont,
        ),
        _ilustracao(
            "Figura",
            "Total anual de entregas pelo modelo composto",
            _fig_total(res, "composto", COR_COMPOSTO, pasta),
            est,
            cont,
        ),
        P("5.3 Por que os dois resultados são diferentes", "h2"),
        P(
            "A variância do método da planilha é cerca de "
            f"{_num(razao_var)} vezes maior que a do modelo composto. Isso acontece porque "
            "multiplicar N por um único sorteio equivale a supor correlação total entre os "
            "módulos: se um módulo produz pouco, todos produzem pouco. A Equação 4 mostra a "
            "variância da soma com uma correlação ρ entre módulos: com ρ = 0 obtém-se o "
            "modelo composto e, com ρ = 1, o método da planilha."
        ),
        eq(
            r"\mathrm{Var}\left(\sum_{i=1}^{n} X_i\right) = n\lambda + n(n-1)\rho\lambda",
            "correlacao",
        ),
        P(
            "A Figura 5 coloca os dois modelos na mesma escala. O modelo composto fica "
            "concentrado perto de 1,75 milhão, enquanto o método da planilha se espalha "
            "por uma faixa muito maior."
        ),
        _ilustracao(
            "Figura",
            "Comparação dos dois modelos na mesma escala",
            _fig_comparacao(res, pasta),
            est,
            cont,
        ),
    ]

    # ----- 6 conclusão
    h += [
        P("6 CONCLUSÃO", "h1"),
        P(
            f"Com {_num(p.n_simulacoes)} simulações de Monte Carlo, conclui-se que a divisão "
            f"SX realiza no mínimo <b>{_num(comp.minimo_garantido)}</b> entregas funcionais "
            f"por ano com {conf}% de confiança, considerando que cada módulo produz de forma "
            "independente. Seguindo exatamente o procedimento da planilha vista em aula, o "
            f"mínimo é de <b>{_num(disc.minimo_garantido)}</b> entregas por ano, um valor mais "
            "conservador."
        ),
        P(
            "A diferença entre os dois resultados mostra que, antes de simular, é importante "
            "verificar se as variáveis são independentes, pois a mesma média pode esconder "
            "riscos muito diferentes. A implementação em Python reproduziu os passos da "
            "planilha e permitiu conferir o resultado com o valor exato."
        ),
    ]

    # ----- referências
    h += [
        PageBreak(),
        P("REFERÊNCIAS", "h1_sem"),
        P(
            "HARRIS, C. R. <i>et al.</i> Array programming with NumPy. <b>Nature</b>, "
            "London, v. 585, p. 357-362, 2020.",
            "referencia",
        ),
        P(
            "METROPOLIS, N.; ULAM, S. The Monte Carlo method. <b>Journal of the American "
            "Statistical Association</b>, Alexandria, v. 44, n. 247, p. 335-341, 1949.",
            "referencia",
        ),
        P(
            f"RUFINO, J. G. B. <b>otimizacao-industrial</b>: simulação de Monte Carlo para "
            f"entregas de componentes de software. [<i>S. l.</i>]: GitHub, {ANO}. Disponível "
            f"em: {REPOSITORIO}. Acesso em: {DATA_ACESSO}.",
            "referencia",
        ),
        P(
            "VIRTANEN, P. <i>et al.</i> SciPy 1.0: fundamental algorithms for scientific "
            "computing in Python. <b>Nature Methods</b>, New York, v. 17, p. 261-272, 2020.",
            "referencia",
        ),
    ]
    return h


def gerar(saida: Path) -> Path:
    _registrar_fontes()
    resultado = executar_simulacao(ParametrosSimulacao())
    saida.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        pasta = Path(tmp)
        doc = RelatorioUniRV(str(saida))
        doc.multiBuild(_conteudo(resultado, pasta))
    return saida


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--saida",
        type=Path,
        default=RAIZ / "docs" / "relatorio" / "Relatorio_Monte_Carlo_UniRV.pdf",
    )
    caminho = gerar(parser.parse_args().saida)
    print(f"Relatório gerado em {caminho}")


if __name__ == "__main__":
    main()
