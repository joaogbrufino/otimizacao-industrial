<p align="center">
  <img src="https://www.unirv.edu.br/icones2023/logo_24.png" alt="UniRV — Universidade de Rio Verde" width="280">
</p>

# Matemática Computacional — Simulação de Monte Carlo

[![CI](https://github.com/joaogbrufino/otimizacao-industrial/actions/workflows/ci.yml/badge.svg)](https://github.com/joaogbrufino/otimizacao-industrial/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

Trabalho da disciplina **Matemática Computacional** do curso de Bacharelado em
**Engenharia de Software** da Universidade de Rio Verde (UniRV). O repositório resolve, em
Python, o **último slide** do material de aula: *Simulação de Entrega de Componentes de
Software*.

> **Problema.** A divisão SX libera em média **50.000 módulos/ano** (Normal, σ = 200).
> Cada módulo gera entregas funcionais segundo uma **Poisson(λ = 35)** por ano. Qual a
> **quantidade mínima de entregas funcionais por ano com 99% de confiança**?
> Realize **10.000 simulações de Monte Carlo**.

## Resposta

| Abordagem | Hipótese | Mínimo com 99% (simulado) | Valor exato |
|-----------|----------|--------------------------:|------------:|
| **Modelo composto** `T = X₁ + … + X_N` | cada módulo produz de forma independente | **1.733.006** | 1.733.429 |
| Método da disciplina `T = N × X` | um sorteio de Poisson por iteração (como na planilha) | **1.102.662** | 1.099.582 |

**Com 99% de confiança, a divisão SX realiza pelo menos ≈ 1,733 milhão de entregas
funcionais por ano** (modelo composto, com módulos independentes). Replicando o
procedimento da planilha da aula, o piso é ≈ 1,10 milhão, porque esse método supõe que
todos os módulos produzem exatamente o mesmo número de entregas no ano (correlação
perfeita). A explicação matemática completa está em
[`docs/modelagem-matematica.md`](docs/modelagem-matematica.md).

Os dois valores simulados ficam dentro do erro de Monte Carlo da **solução analítica exata**,
também implementada, o que valida o código.

<p align="center">
  <img src="resultados/histograma_total_composto.png" width="49%" alt="Histograma do total - modelo composto">
  <img src="resultados/histograma_total_disciplina.png" width="49%" alt="Histograma do total - método da disciplina">
</p>

Relatório completo com médias, variâncias e histogramas de cada variável:
[`resultados/RESULTADOS.md`](resultados/RESULTADOS.md).

📄 **Trabalho em PDF (formatação ABNT):**
[`docs/relatorio/Relatorio_Monte_Carlo_UniRV.pdf`](docs/relatorio/Relatorio_Monte_Carlo_UniRV.pdf)

## Código principal

A resolução direta do exercício está em **[`exercicio.py`](exercicio.py)**: um arquivo curto
e comentado, que só depende do NumPy.

```bash
pip install numpy
python exercicio.py
```

O pacote em `src/otimizacao_industrial/` faz o mesmo cálculo, com os mesmos números, e
acrescenta histogramas, a solução analítica exata, testes e o relatório.

## Como executar o projeto completo

```bash
git clone https://github.com/joaogbrufino/otimizacao-industrial.git
cd otimizacao-industrial
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

monte-carlo-entregas                 # 10.000 simulações, 99%, semente 42 → ./resultados
python -m otimizacao_industrial --help

pip install -e ".[pdf]"              # dependência extra para o relatório
python scripts/gerar_relatorio_unirv.py   # gera o trabalho em PDF (ABNT)
```

Parâmetros disponíveis (todos opcionais):

| Opção | Padrão | Descrição |
|-------|-------:|-----------|
| `--simulacoes` | 10000 | número de iterações de Monte Carlo |
| `--confianca` | 0.99 | nível de confiança |
| `--media` / `--desvio` | 50000 / 200 | Normal dos módulos liberados por ano |
| `--taxa` | 35 | λ da Poisson (entregas por módulo por ano) |
| `--semente` | 42 | semente do gerador (reprodutibilidade) |
| `--bootstrap` | 1000 | reamostras para estimar o erro de Monte Carlo |
| `--saida` | `resultados` | diretório de saída |

Testes e qualidade:

```bash
pytest --cov=otimizacao_industrial   # 53 testes, ~98% de cobertura
ruff check . && ruff format --check .
```

## Estrutura

```
otimizacao-industrial/
├── exercicio.py                   # resolução direta e comentada do exercício
├── src/otimizacao_industrial/
│   ├── cli.py                     # interface de linha de comando
│   └── monte_carlo/
│       ├── parametros.py          # entrada validada e imutável (dataclass frozen)
│       ├── modelos.py             # estratégias de simulação (Strategy + Protocol)
│       ├── estatisticas.py        # MÉDIA, VAR.A, quantil, blocos, bootstrap
│       ├── analitico.py           # solução exata para validação
│       ├── simulacao.py           # orquestração (sem E/S)
│       └── relatorio.py           # histogramas, CSV, JSON e Markdown
├── tests/                         # pytest: unidade, propriedade e convergência
├── resultados/                    # saída da execução padrão (versionada)
├── scripts/
│   └── gerar_relatorio_unirv.py   # trabalho em PDF (capa, folha de rosto, ABNT)
├── docs/
│   ├── relatorio/                 # PDF do trabalho
│   ├── contexto-da-materia.md     # resumo da disciplina (PL, transportes, filas, MC)
│   └── modelagem-matematica.md    # derivações, comparação de modelos, erro MC
└── .github/workflows/ci.yml       # lint + testes + execução a cada push
```

## Decisões de engenharia de software

- **Separação de responsabilidades:** domínio (`modelos`, `estatisticas`, `analitico`),
  aplicação (`simulacao`) e apresentação (`relatorio`, `cli`) em camadas; só as duas últimas
  fazem E/S.
- **Padrão Strategy / aberto-fechado:** os modelos seguem o protocolo `ModeloEntregas`, e um
  novo modelo (por exemplo, com correlação `ρ` intermediária) entra sem alterar o
  orquestrador.
- **Objetos imutáveis e validados:** `ParametrosSimulacao` rejeita entradas inválidas na
  construção (*fail fast*).
- **Reprodutibilidade:** gerador `numpy.random.Generator` (PCG64) com semente explícita.
- **Números aleatórios comuns:** os dois modelos usam a mesma amostra de `N`, então a
  diferença entre eles reflete só a hipótese de modelagem.
- **Verificação independente:** cada resultado simulado é comparado com a solução analítica
  exata (lei da variância total + CDF da mistura Normal–Poisson).
- **Qualidade contínua:** `pytest` + `ruff` + GitHub Actions (Python 3.10 e 3.12).
- **Histórico legível:** commits no padrão [Conventional Commits](https://www.conventionalcommits.org/pt-br/)
  (`feat`, `fix`, `test`, `docs`, `ci`, `chore`).

## Correspondência com a planilha da aula

| Excel (aula) | Python (este projeto) |
|--------------|-----------------------|
| Análise de Dados → Geração de número aleatório (Normal / Poisson) | `rng.normal`, `rng.poisson` |
| `=B2*C2` | `ModeloDisciplina` |
| `=MÉDIA(...)`, `=VAR.A(...)` | `resumir()` (variância com `ddof=1`) |
| `=MÍNIMO`, `=MÁXIMO` + blocos de largura fixa | `blocos_histograma()` |
| Histograma (Bloco × Frequência) | `tabela_frequencia()` + `blocos_total_*.csv` |
| Classificar e ler a posição 100 de 10.000 | `quantil_inferior()` |

## Licença

MIT. Uso acadêmico.
