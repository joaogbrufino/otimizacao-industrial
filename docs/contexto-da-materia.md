# Contexto da disciplina — Técnicas de Otimização Industrial

> Módulo da Pós-Graduação em Engenharia Industrial — Universidade de Rio Verde (UniRV).
> Prof. Darlan Marques da Silva.

Este documento resume o conteúdo do material de aula (158 slides) para situar a tarefa
implementada neste repositório. A disciplina percorre quatro blocos, todos aplicados
originalmente em planilha (Excel + Solver + Análise de Dados).

---

## 1. Programação Linear (Solver)

Modelagem de problemas de mix de produção como

$$
\max \; Z = c^\top x \quad \text{s.a.} \quad A x \le b,\; x \ge 0
$$

resolvidos pelo método **LP Simplex** do Solver.

**Exemplo de aula** — dois produtos (P1, P2) com lucros unitários de R$ 80 e R$ 60, passando
por retificação, perfuração e polimento (retificação limitada a 160 h, 2 h/unidade para cada
produto). Solução ótima: **P1 = 60, P2 = 20, lucro de R$ 6.000**; a retificação fica
saturada (160 h de 160 h) e a perfuração com folga (100 h de 120 h).

Conceitos: função objetivo, variáveis de decisão, restrições, região de viabilidade,
utilização de recursos (UR = Σ aᵢⱼ·xⱼ).

## 2. Problema de Transportes

Rede bipartida origens → destinos com custos unitários nos arcos, disponibilidades (ofertas)
e necessidades (demandas); modelo equilibrado quando Σ oferta = Σ demanda.

$$
\min \sum_{i}\sum_{j} c_{ij} x_{ij} \quad \text{s.a.} \quad
\sum_j x_{ij} = a_i,\; \sum_i x_{ij} = b_j,\; x_{ij} \ge 0
$$

**Exemplo de aula** — 3 fazendas (F1, F2, F3) e 2 secadores (A1, A2) em Rio Verde/GO:

|             | A1  | A2  | Disponibilidade |
|-------------|-----|-----|-----------------|
| F1          | 1,0 | 1,2 | 100             |
| F2          | 2,4 | 2,0 | 150             |
| F3          | 2,5 | 1,9 | 50              |
| Necessidade | 210 | 90  |                 |

## 3. Problema de Designação

Caso particular do transporte com ofertas e demandas unitárias e variáveis binárias:
alocar 4 prestadores (I–IV) a 4 equipamentos (A–D) minimizando o custo semanal, com cada
prestador atendendo exatamente uma máquina.

## 4. Simulação

### 4.1 Teoria das Filas

Indicadores de um sistema de atendimento de servidor único (FIFO):

| Símbolo | Significado                          |
|---------|--------------------------------------|
| IC      | intervalo médio entre chegadas       |
| λ       | ritmo de chegada = 60 / IC (por hora)|
| TA      | tempo médio de atendimento           |
| µ       | ritmo de atendimento = 60 / TA       |
| TF      | tempo médio na fila                  |
| NF      | número médio na fila                 |
| ocios.  | % do tempo com o servidor vazio      |

Condição de estabilidade: **µ > λ**. Exemplo do tombador de grãos: IC = 3,1428 min,
λ ≈ 19,09/h, TA = 3,7142 min, µ ≈ 16,15/h, TF = 1,7142 min, NF = 0,4 e ociosidade de 13,33%.

### 4.2 Simulação de Monte Carlo

Fundamentos vistos em aula:

- Origem no Projeto Manhattan (Metropolis & Ulam, 1949).
- Escolha adequada das **distribuições de probabilidade** (binomial, uniforme, normal, Poisson).
- **Número de iterações**: "quanto mais melhor" — sugestão de 10.000.
- **Independência entre variáveis**: se não houver, a correlação deve ser modelada.
- Resultados lidos por **média, variância amostral (VAR.A), histogramas** e pelo
  **quantil da cauda** associado ao nível de confiança.

**Exemplo de aula (óleo lubrificante)** — 40 máquinas, cada uma operante com p = 0,8
(Binomial), consumindo Uniforme(400, 800) cm³/ano. O total é calculado como
`máquinas × óleo por máquina` (coluna `=B2*C2`), as 10.000 linhas são ordenadas e a
posição 500 (cauda direita de 5%) dá a compra com 95% de confiança: **≈ 25.794 cm³ (26 L)**.

Exercícios relacionados ao último slide:

- **Slides 155–156 (BRF — suínos)**: 50.000 matrizes ~ Normal(σ = 200) e
  Poisson(35) leitões/porca; mínimo anual com 99% de confiança.
- **Slide 157**: 50 computadores, p = 0,85, custo Uniforme(600, 850); reserva com 97,5%.
- **Slide 158 — tarefa deste repositório** (ver [`modelagem-matematica.md`](modelagem-matematica.md)).
