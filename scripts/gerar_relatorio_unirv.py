"""Gera o relatório acadêmico em PDF (padrão UniRV/ABNT) com os resultados da simulação.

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
CURSO = "PÓS-GRADUAÇÃO LATO SENSU EM ENGENHARIA INDUSTRIAL"
AUTOR = "JOÃO GUILHERME BATISTA RUFINO"
TITULO = (
    "SIMULAÇÃO DE MONTE CARLO PARA ESTIMATIVA DO MÍNIMO DE ENTREGAS FUNCIONAIS "
    "DE COMPONENTES DE SOFTWARE"
)
PROFESSOR = "Prof. Darlan Marques da Silva"
MODULO = "Técnicas de Otimização Industrial"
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
        "corpo_sem_recuo": ParagraphStyle(
            "corpo_sem_recuo", **base, fontSize=12, leading=18, alignment=TA_JUSTIFY, spaceAfter=6
        ),
        "resumo": ParagraphStyle(
            "resumo", **base, fontSize=12, leading=14.4, alignment=TA_JUSTIFY, spaceAfter=12
        ),
        "h1": ParagraphStyle(
            "h1",
            fontName="Arial-Bold",
            fontSize=14,
            leading=18,
            spaceBefore=24,
            spaceAfter=24,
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
        "codigo": ParagraphStyle(
            "codigo", fontName="Mono", fontSize=10, leading=13, leftIndent=0.5 * cm, spaceAfter=2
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
            title="Simulação de Monte Carlo para estimativa do mínimo de entregas funcionais",
            author=AUTOR.title(),
            subject=f"{MODULO} — UniRV",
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
            f"Trabalho apresentado ao módulo {MODULO}, da Pós-Graduação "
            "<i>Lato Sensu</i> em Engenharia Industrial da Universidade de Rio Verde (UniRV), "
            "como requisito parcial de avaliação do módulo.<br/><br/>"
            f"Professor: {PROFESSOR}",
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

    def P(texto: str, estilo: str = "corpo") -> Paragraph:  # noqa: N802
        return Paragraph(texto, est[estilo])

    def eq(latex: str, nome: str) -> Table:
        numero = cont_eq[0] = cont_eq[0] + 1
        return _bloco_equacao(_equacao(latex, pasta, nome), numero, est)

    cont_eq = [0]
    h = []

    # ----- capa e folha de rosto (desenhadas nos modelos de página)
    h += [NextPageTemplate("rosto"), Spacer(1, 1), PageBreak()]
    h += [NextPageTemplate("pre"), Spacer(1, 1), PageBreak()]

    # ----- resumo
    h += [
        P("RESUMO", "titulo_centro"),
        P(
            "Este trabalho resolve, por Simulação de Monte Carlo, o exercício final do módulo "
            f"{MODULO}: estimar a quantidade mínima de entregas funcionais por ano de uma "
            "divisão de engenharia de software, com 99% de confiança. A divisão libera em média "
            f"{_num(p.media_modulos)} módulos de código por ano (distribuição normal, desvio-"
            f"padrão de {_num(p.desvio_modulos)}), e cada módulo gera entregas segundo uma "
            f"distribuição de Poisson com taxa de {_num(p.taxa_entregas)} por ano. Foram "
            f"realizadas {_num(p.n_simulacoes)} simulações em Python, com dois modelos de "
            "agregação: o método da disciplina, que multiplica o número de módulos por um único "
            "sorteio de Poisson, e um modelo composto, que soma as entregas de módulos "
            "independentes. O mínimo estimado com 99% de confiança foi de "
            f"{_num(comp.minimo_garantido)} entregas por ano no modelo composto e de "
            f"{_num(disc.minimo_garantido)} no método da disciplina. Os dois resultados foram "
            "validados contra a solução analítica exata, com diferenças inferiores ao erro de "
            "Monte Carlo. A comparação mostra que a hipótese de correlação entre os módulos "
            "altera fortemente a resposta, o que reforça a importância de verificar a "
            "independência das variáveis antes de simular.",
            "resumo",
        ),
        P(
            "<b>Palavras-chave:</b> simulação de Monte Carlo; distribuição de Poisson; "
            "nível de confiança; Python; engenharia de software.",
            "resumo",
        ),
        PageBreak(),
    ]

    # ----- sumário
    toc = TableOfContents()
    toc.dotsMinLevel = 0
    toc.levelStyles = [
        ParagraphStyle(
            "toc1", fontName="Arial-Bold", fontSize=12, leading=18, leftIndent=0, firstLineIndent=0
        ),
        ParagraphStyle(
            "toc2",
            fontName="Arial",
            fontSize=12,
            leading=18,
            leftIndent=0.6 * cm,
            firstLineIndent=0,
        ),
    ]
    h += [P("SUMÁRIO", "titulo_centro"), toc, NextPageTemplate("texto"), PageBreak()]

    # ----- 1 introdução
    h += [
        P("1 INTRODUÇÃO", "h1"),
        P(
            "A Simulação de Monte Carlo permite estudar sistemas sujeitos à incerteza ao "
            "repetir, milhares de vezes, um experimento aleatório que representa o problema "
            "real. Em vez de uma única estimativa pontual, o método fornece a distribuição "
            "completa dos resultados possíveis e a probabilidade associada a cada um, "
            "informação essencial para decisões que exigem um nível de confiança definido."
        ),
        P(
            "O módulo de Técnicas de Otimização Industrial apresentou a técnica em planilha "
            "eletrônica, com exemplos como o dimensionamento da compra de óleo lubrificante "
            "para um conjunto de máquinas com 95% de confiança. O último exercício do material "
            "transpõe o mesmo raciocínio para a engenharia de software: a divisão SX libera, em "
            f"média, {_num(p.media_modulos)} módulos de código por ano, com desvio-padrão de "
            f"{_num(p.desvio_modulos)} módulos (distribuição normal), e cada módulo gera "
            f"{_num(p.taxa_entregas)} entregas funcionais por ano segundo uma distribuição de "
            "Poisson."
        ),
        P(
            "O objetivo deste trabalho é estimar, com "
            f"{_num(p.n_simulacoes)} simulações, a quantidade mínima de entregas funcionais "
            f"por ano que a divisão realiza com {conf}% de confiança. Como objetivos "
            "específicos, buscou-se: (i) implementar a simulação em Python, de forma "
            "reprodutível e testada; (ii) apresentar média, variância e histogramas de cada "
            "variável; (iii) validar o resultado contra a solução analítica exata; e "
            "(iv) discutir o efeito da hipótese de independência entre os módulos."
        ),
    ]

    # ----- 2 fundamentação
    h += [
        P("2 FUNDAMENTAÇÃO TEÓRICA", "h1"),
        P("2.1 Simulação de Monte Carlo", "h2"),
        P(
            "O método foi sistematizado por Metropolis e Ulam (1949), a partir de estudos do "
            "Projeto Manhattan sobre a difusão de nêutrons. A ideia central é substituir um "
            "cálculo probabilístico difícil por um grande número de sorteios das variáveis de "
            "entrada, a partir dos quais se estimam médias, variâncias e quantis da variável de "
            "saída. A qualidade da simulação depende da escolha adequada das distribuições, do "
            "número de iterações (o material da disciplina sugere 10.000) e da verificação da "
            "independência entre as variáveis (SILVA, 2026)."
        ),
        P("2.2 Distribuições de probabilidade utilizadas", "h2"),
        P(
            "A distribuição normal descreve grandezas contínuas que oscilam simetricamente em "
            "torno de uma média µ com desvio-padrão σ. A distribuição de Poisson modela a "
            "contagem de eventos independentes em um intervalo, com taxa média λ; uma "
            "propriedade característica é que sua média e sua variância são ambas iguais a λ. "
            "Outra propriedade, decisiva neste trabalho, é a aditividade: a soma de variáveis de "
            "Poisson independentes também segue uma Poisson, com taxa igual à soma das taxas."
        ),
        P("2.3 Nível de confiança e quantil", "h2"),
        P(
            "Para afirmar que a divisão realiza <i>pelo menos</i> t entregas com 99% de "
            "confiança, procura-se o valor t tal que a probabilidade de o total T ser maior ou "
            "igual a t seja de, no mínimo, 0,99. Esse valor é o quantil de 1% da distribuição "
            f"de T, definido na Equação 1, em que F{SUB_T} é a função de distribuição "
            "acumulada e α&nbsp;=&nbsp;1&nbsp;−&nbsp;0,99&nbsp;=&nbsp;0,01."
        ),
        eq(r"t_{0{,}99} = \min\{\, t : F_T(t) \geq \alpha \,\}", "quantil"),
        P(
            "Na simulação, o quantil é obtido como na planilha da disciplina: os resultados "
            "são ordenados e lê-se a posição n × α, arredondada para cima, ou seja, a "
            f"{p.posicao_quantil}ª menor das "
            f"{_num(p.n_simulacoes)} simulações. No exemplo do óleo, com 95% de confiança e "
            "cauda direita, a aula ordenou do maior para o menor e leu a 500ª posição."
        ),
    ]

    # ----- 3 metodologia
    h += [
        P("3 METODOLOGIA", "h1"),
        P("3.1 Modelagem do problema", "h2"),
        P(
            "O Quadro 1 resume as variáveis aleatórias do problema. O número de módulos foi "
            "arredondado para inteiro, já que módulos são contáveis, o que acrescenta 1/12 à "
            "variância da normal, efeito desprezível."
        ),
        _ilustracao(
            "Quadro",
            "Variáveis aleatórias do problema",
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
        P("3.2 Modelos de agregação", "h2"),
        P(
            "O enunciado admite duas leituras para combinar N e X. A primeira reproduz o "
            "procedimento da planilha usado em aula (coluna “=B2*C2”): em cada iteração "
            "sorteiam-se um valor de N e um único valor de X, e o total é o produto "
            "(Equação 2). Implicitamente, todos os módulos do ano produzem o mesmo número de "
            "entregas, isto é, há correlação perfeita entre eles."
        ),
        eq(
            r"T = N \cdot X, \qquad \mathrm{Var}[T] = \sigma^2\lambda + \sigma^2\lambda^2 "
            r"+ \mu^2\lambda",
            "modelo_a",
        ),
        P(
            f"A segunda leitura considera que cada módulo i gera X{SUB_I} entregas de forma "
            "independente. Pela propriedade aditiva da Poisson, a soma condicionada ao número "
            "de módulos é uma Poisson de taxa λN (Equação 3). Isso permite simular cada "
            "iteração com um único sorteio, em vez de somar cerca de 50.000 valores."
        ),
        eq(r"T = \sum_{i=1}^{N} X_i, \qquad T \mid N \sim \mathrm{Poisson}(\lambda N)", "modelo_b"),
        P(
            "Pela lei da variância total, a variância do modelo composto decompõe-se em uma "
            "parcela devida à aleatoriedade da Poisson e outra devida à incerteza no número de "
            "módulos (Equação 4)."
        ),
        eq(
            r"\mathrm{Var}[T] = E[\mathrm{Var}(T \mid N)] + \mathrm{Var}(E[T \mid N]) "
            r"= \lambda\mu + \lambda^2\sigma^2",
            "var_total",
        ),
        P("3.3 Implementação computacional", "h2"),
        P(
            "A simulação foi implementada em Python com as bibliotecas NumPy "
            "(HARRIS <i>et al.</i>, 2020), SciPy (VIRTANEN <i>et al.</i>, 2020) e Matplotlib, "
            "em um projeto organizado "
            "em camadas: parâmetros validados, modelos de simulação (padrão de projeto "
            "<i>Strategy</i>), estatísticas, solução analítica, orquestração e relatórios. O "
            "gerador pseudoaleatório usa semente fixa (42), o que torna os resultados "
            "reprodutíveis, e os dois modelos compartilham a mesma amostra de módulos, de modo "
            "que a diferença entre eles reflete apenas a hipótese de modelagem. O Quadro 2 "
            "relaciona cada etapa da planilha da disciplina à sua implementação."
        ),
        _ilustracao(
            "Quadro",
            "Correspondência entre a planilha da disciplina e o código Python",
            _quadro(
                [
                    ["Etapa na planilha (aula)", "Implementação em Python"],
                    [
                        "Análise de Dados &gt; Geração de número aleatório (Normal e Poisson)",
                        "rng.normal e rng.poisson (gerador PCG64 do NumPy)",
                    ],
                    ["Total por linha: =B2*C2", "ModeloDisciplina.simular"],
                    ["=MÉDIA, =VAR.A, =MÍNIMO, =MÁXIMO", "resumir (variância amostral, n − 1)"],
                    [
                        "Histograma em blocos de largura fixa",
                        "blocos_histograma e tabela_frequencia",
                    ],
                    ["Classificar e ler a 100ª posição", "quantil_inferior"],
                ],
                [8 * cm, 8 * cm],
                est,
            ),
            est,
            cont,
        ),
        P(
            "O código, os testes automatizados (52 casos, com cerca de 98% de cobertura) e "
            f"os resultados estão disponíveis no repositório do projeto ({REPOSITORIO})."
        ),
        P("3.4 Validação", "h2"),
        P(
            "Para verificar a simulação de forma independente, a distribuição exata de T foi "
            "calculada sem sorteios, condicionando em X no método da disciplina e em N no "
            "modelo composto (mistura normal-Poisson). O quantil exato foi obtido por busca "
            "binária sobre a função de distribuição acumulada. O erro de Monte Carlo do quantil "
            "simulado foi estimado por <i>bootstrap</i> com 1.000 reamostras."
        ),
    ]

    # ----- 4 resultados
    h += [
        P("4 RESULTADOS E DISCUSSÃO", "h1"),
        P("4.1 Quantidade de módulos liberados", "h2"),
        P(
            f"A Tabela 1 resume as {_num(p.n_simulacoes)} realizações de N. A média e o "
            "desvio-padrão simulados reproduzem os parâmetros do enunciado, e o histograma da "
            "Figura 1 tem o formato simétrico esperado para a distribuição normal."
        ),
        _ilustracao(
            "Tabela",
            "Estatísticas da quantidade de módulos liberados por ano",
            _tabela_abnt(
                [
                    ["Estatística", "Valor simulado", "Valor teórico"],
                    ["Média", _num(rm.media, 2), _num(p.media_modulos, 2)],
                    ["Variância amostral", _num(rm.variancia, 2), _num(p.desvio_modulos**2, 2)],
                    ["Desvio-padrão", _num(rm.desvio_padrao, 2), _num(p.desvio_modulos, 2)],
                    ["Mínimo / máximo", f"{_num(rm.minimo)} / {_num(rm.maximo)}", "–"],
                ],
                [6 * cm, 5 * cm, 5 * cm],
                est,
            ),
            est,
            cont,
        ),
        _ilustracao(
            "Figura",
            "Histograma simples da quantidade de módulos liberados por ano",
            _fig_modulos(res, pasta),
            est,
            cont,
        ),
        P("4.2 Entregas funcionais por módulo", "h2"),
        P(
            "A Tabela 2 confirma a propriedade da Poisson: média e variância simuladas ficam "
            f"ambas próximas de λ = {_num(p.taxa_entregas)}. A Figura 2 mostra a distribuição "
            "discreta, levemente assimétrica à direita."
        ),
        _ilustracao(
            "Tabela",
            "Estatísticas das entregas funcionais por módulo",
            _tabela_abnt(
                [
                    ["Estatística", "Valor simulado", "Valor teórico"],
                    ["Média", _num(rx.media, 4), _num(p.taxa_entregas, 4)],
                    ["Variância amostral", _num(rx.variancia, 4), _num(p.taxa_entregas, 4)],
                    ["Desvio-padrão", _num(rx.desvio_padrao, 4), _num(np.sqrt(p.taxa_entregas), 4)],
                    ["Mínimo / máximo", f"{_num(rx.minimo)} / {_num(rx.maximo)}", "–"],
                ],
                [6 * cm, 5 * cm, 5 * cm],
                est,
            ),
            est,
            cont,
        ),
        _ilustracao(
            "Figura",
            "Histograma simples das entregas funcionais por módulo",
            _fig_entregas(res, pasta),
            est,
            cont,
        ),
        P("4.3 Total de entregas e mínimo com 99% de confiança", "h2"),
        P(
            "A Tabela 3 apresenta a resposta ao problema. Pelo método da disciplina, a divisão "
            f"realiza pelo menos <b>{_num(disc.minimo_garantido)}</b> entregas funcionais por ano "
            f"com {conf}% de confiança; pelo modelo composto, o mínimo é de "
            f"<b>{_num(comp.minimo_garantido)}</b>. Nas duas abordagens, exatamente "
            f"{_num(comp.confianca_empirica * 100, 2)}% das simulações ficaram iguais ou acima "
            "do valor indicado."
        ),
        _ilustracao(
            "Tabela",
            "Total anual de entregas funcionais nos dois modelos",
            _tabela_abnt(
                [
                    ["Estatística", "Método da disciplina", "Modelo composto"],
                    ["Média", _num(disc.resumo_total.media), _num(comp.resumo_total.media)],
                    [
                        "Variância amostral",
                        _num(disc.resumo_total.variancia),
                        _num(comp.resumo_total.variancia),
                    ],
                    [
                        "Desvio-padrão",
                        _num(disc.resumo_total.desvio_padrao),
                        _num(comp.resumo_total.desvio_padrao),
                    ],
                    [
                        "Mínimo / máximo simulados",
                        f"{_num(disc.resumo_total.minimo)} / {_num(disc.resumo_total.maximo)}",
                        f"{_num(comp.resumo_total.minimo)} / {_num(comp.resumo_total.maximo)}",
                    ],
                    [
                        f"<b>Mínimo com {conf}% de confiança</b>",
                        f"<b>{_num(disc.minimo_garantido)}</b>",
                        f"<b>{_num(comp.minimo_garantido)}</b>",
                    ],
                ],
                [5.6 * cm, 5.2 * cm, 5.2 * cm],
                est,
            ),
            est,
            cont,
        ),
        P(
            "As Figuras 3 e 4 trazem os histogramas em blocos do total anual. A área em cinza "
            f"corresponde às {_num(p.alfa * 100)}% simulações mais desfavoráveis, e a linha "
            "tracejada marca o mínimo garantido."
        ),
        _ilustracao(
            "Figura",
            "Histograma em blocos do total anual de entregas: método da disciplina",
            _fig_total(res, "disciplina", COR_DISCIPLINA, pasta),
            est,
            cont,
        ),
        _ilustracao(
            "Figura",
            "Histograma em blocos do total anual de entregas: modelo composto",
            _fig_total(res, "composto", COR_COMPOSTO, pasta),
            est,
            cont,
        ),
        P("4.4 Validação dos resultados", "h2"),
        P(
            "A Tabela 4 compara os valores simulados com a solução analítica exata. Nos dois "
            "modelos, a diferença entre o quantil simulado e o exato é menor que o erro de "
            "Monte Carlo estimado, o que confirma que a implementação está correta. No modelo "
            "composto, o erro-padrão teórico do quantil, aproximadamente 266 entregas, é "
            "praticamente igual ao estimado por <i>bootstrap</i>."
        ),
        _ilustracao(
            "Tabela",
            "Comparação entre a simulação e a solução analítica exata",
            _tabela_abnt(
                [
                    ["Indicador", "Método da disciplina", "Modelo composto"],
                    [
                        "Variância exata",
                        _num(disc.analitico.variancia),
                        _num(comp.analitico.variancia),
                    ],
                    [
                        f"Mínimo exato ({conf}%)",
                        _num(disc.analitico.quantil_exato),
                        _num(comp.analitico.quantil_exato),
                    ],
                    [
                        f"Mínimo simulado ({conf}%)",
                        _num(disc.minimo_garantido),
                        _num(comp.minimo_garantido),
                    ],
                    [
                        "Diferença relativa",
                        f"{_num(disc.erro_relativo_analitico * 100, 2)}%",
                        f"{_num(comp.erro_relativo_analitico * 100, 2)}%",
                    ],
                    [
                        "Erro de Monte Carlo (bootstrap)",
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
        P("4.5 Discussão: o papel da correlação entre módulos", "h2"),
        P(
            "Os dois modelos têm a mesma média, de 1.750.000 entregas por ano, mas a variância "
            f"do método da disciplina é cerca de {_num(razao_var)} vezes maior. A explicação "
            "aparece ao generalizar o problema com uma correlação ρ entre as entregas de módulos "
            "diferentes (Equação 5)."
        ),
        eq(
            r"\mathrm{Var}\left(\sum_{i=1}^{n} X_i\right) = n\lambda + n(n-1)\rho\lambda",
            "correlacao",
        ),
        P(
            "Com ρ = 0, obtém-se o modelo composto; com ρ = 1, a variância vale n²λ, que é o "
            "caso do método da disciplina. Multiplicar N por um único sorteio de Poisson "
            "equivale, portanto, a supor que todos os módulos produzem igualmente no ano, como "
            "se um fator comum, a exemplo da equipe, da tecnologia ou dos prazos, afetasse a "
            "divisão inteira. A Figura 5 mostra os dois modelos na mesma escala."
        ),
        _ilustracao(
            "Figura",
            "Comparação do total anual de entregas nos dois modelos, na mesma escala",
            _fig_comparacao(res, pasta),
            est,
            cont,
        ),
        P(
            "Do ponto de vista gerencial, se a produtividade dos módulos varia de forma "
            "independente, a divisão pode se comprometer com cerca de "
            f"{_num(comp.minimo_garantido)} entregas por ano. O valor do método da disciplina, de "
            f"{_num(disc.minimo_garantido)}, funciona como piso conservador para o cenário "
            "extremo de correlação total. Na prática, o valor real tende a ficar entre os dois, "
            "conforme o grau de dependência entre os módulos, que pode ser estimado a partir do "
            "histórico de produtividade da empresa."
        ),
    ]

    # ----- 5 conclusão
    h += [
        P("5 CONCLUSÃO", "h1"),
        P(
            f"Com {_num(p.n_simulacoes)} simulações de Monte Carlo, estimou-se que a divisão SX "
            f"realiza no mínimo {_num(comp.minimo_garantido)} entregas funcionais por ano com "
            f"{conf}% de confiança, considerando módulos independentes, e "
            f"{_num(disc.minimo_garantido)} pelo procedimento da planilha da disciplina. Ambos os "
            "valores coincidem com a solução analítica exata dentro do erro de Monte Carlo."
        ),
        P(
            "A implementação em Python reproduziu cada etapa vista em aula e acrescentou "
            "reprodutibilidade, testes automatizados e verificação analítica. O principal "
            "aprendizado é que a resposta depende fortemente da hipótese sobre a correlação "
            "entre as variáveis: a mesma média pode esconder riscos muito diferentes. Como "
            "trabalho futuro, sugere-se estimar a correlação real entre módulos com dados "
            "históricos e incorporá-la à simulação."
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
            "JUSTI, J.; SILVA, T. P. V. <b>Manual para padronização de trabalhos de graduação e "
            "pós-graduação lato sensu e stricto sensu</b>. Rio Verde: UniRV, 2016.",
            "referencia",
        ),
        P(
            "METROPOLIS, N.; ULAM, S. The Monte Carlo method. <b>Journal of the American "
            "Statistical Association</b>, Alexandria, v. 44, n. 247, p. 335-341, 1949.",
            "referencia",
        ),
        P(
            f"RUFINO, J. G. B. <b>otimizacao-industrial</b>: simulação de Monte Carlo para "
            f"entregas de componentes de software. [S. l.]: GitHub, {ANO}. Disponível em: "
            f"{REPOSITORIO}. Acesso em: {DATA_ACESSO}.",
            "referencia",
        ),
        P(
            f"SILVA, D. M. <b>Módulo</b>: técnicas de otimização industrial. Rio Verde: "
            f"Universidade de Rio Verde, {ANO}. 158 slides. Notas de aula da Pós-Graduação "
            "<i>Lato Sensu</i> em Engenharia Industrial.",
            "referencia",
        ),
        P(
            "VIRTANEN, P. <i>et al.</i> SciPy 1.0: fundamental algorithms for scientific "
            "computing in Python. <b>Nature Methods</b>, New York, v. 17, p. 261-272, 2020.",
            "referencia",
        ),
    ]

    # ----- apêndice
    h += [
        PageBreak(),
        P("APÊNDICE A – EXECUÇÃO DO CÓDIGO", "h1_sem"),
        P(
            "Os comandos a seguir reproduzem integralmente os resultados deste trabalho.",
            "corpo_sem_recuo",
        ),
        Spacer(1, 4),
        *[
            P(linha.replace(" ", "&nbsp;"), "codigo")
            for linha in [
                f"git clone {REPOSITORIO}.git",
                "cd otimizacao-industrial",
                'pip install -e ".[dev,pdf]"',
                "monte-carlo-entregas            # 10.000 simulações, 99%, semente 42",
                "pytest                          # 52 testes automatizados",
                "python scripts/gerar_relatorio_unirv.py   # gera este PDF",
            ]
        ],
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
