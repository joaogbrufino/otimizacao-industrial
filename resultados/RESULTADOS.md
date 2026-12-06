# Resultados — Simulação de Entrega de Componentes de Software

> Gerado por `monte-carlo-entregas` · 10.000 simulações ·
> semente 42 · confiança 99% (posição 100 da amostra ordenada).

## Resposta à gerência de produto

| Abordagem | Mínimo de entregas funcionais/ano com 99% de confiança |
|-----------|------------------------------:|
| Método da disciplina (`T = N × X`, como na planilha) | **1.102.662** |
| Modelo composto (módulos independentes) | **1.733.045** |

Com 99% de confiança, a divisão SX entrega **pelo menos 1.733.045
entregas funcionais por ano** quando cada módulo produz de forma independente (modelo
composto). Pelo procedimento da planilha usado em aula, que multiplica os módulos por um
único sorteio de Poisson, o mínimo é **1.102.662**. A diferença vem da
hipótese de correlação entre módulos — ver `docs/modelagem-matematica.md`.

## Quantidade de módulos liberados — N ~ Normal(50.000; 200)

| Média | Variância (VAR.A) | Desvio-padrão | Mínimo | Máximo |
|------:|------------------:|--------------:|-------:|-------:|
| 49.997,95 | 40.505,38 | 201,26 | 49.122 | 50.805 |

![Histograma dos módulos](histograma_modulos.png)

## Entregas por módulo — X ~ Poisson(35)

| Média | Variância (VAR.A) | Desvio-padrão | Mínimo | Máximo |
|------:|------------------:|--------------:|-------:|-------:|
| 35,0433 | 34,5781 | 5,8803 | 14 | 57 |

Na Poisson, média e variância coincidem (λ = 35); a simulação confirma.

![Histograma das entregas por módulo](histograma_entregas_por_modulo.png)

## Total de entregas funcionais por ano

| Modelo | Média | Variância (VAR.A) | Desvio-padrão | Mínimo (99%) | Erro MC (bootstrap) | Quantil exato | Desvio vs exato |
|--------|------:|------------------:|--------------:|-----------------:|--------------------:|--------------:|----------------:|
| Método da disciplina (T = N × X) | 1.752.080 | 86.442.187.152 | 294.011 | **1.102.662** | ± 8.266 | 1.099.582 | 0,28% |
| Modelo composto (T = ΣXᵢ, i = 1…N) | 1.749.926 | 50.986.654 | 7.140 | **1.733.045** | ± 271 | 1.733.429 | -0,02% |

O "quantil exato" é calculado sem simulação (ver `analitico.py`) e serve como prova real
de que o código está correto: o mínimo simulado fica dentro do erro de Monte Carlo.

![Histograma do total — método da disciplina](histograma_total_disciplina.png)

![Histograma do total — modelo composto](histograma_total_composto.png)

![Comparação dos modelos](comparacao_modelos.png)

## Arquivos

- `simulacoes.csv` — as 10.000 iterações (equivalente às colunas da planilha).
- `blocos_total_disciplina.csv`, `blocos_total_composto.csv` — tabelas Bloco × Frequência.
- `resumo.json` — todos os números deste relatório em formato estruturado.
