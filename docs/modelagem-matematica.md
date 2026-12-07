# Modelagem matemática — Simulação de Entrega de Componentes de Software

## 1. Enunciado (slide 158)

A divisão SX de engenharia de software libera, em média, **50.000 módulos de código por
ano**, com desvio-padrão de **200 módulos** (distribuição Normal). Cada módulo gera
**35 entregas funcionais por ano** segundo uma **Poisson**. A gerência quer a
**quantidade mínima de entregas funcionais por ano com 99% de confiança**, estimada por
**10.000 simulações de Monte Carlo**.

## 2. Variáveis aleatórias

| Variável | Significado | Distribuição |
|----------|-------------|--------------|
| `N` | módulos liberados no ano | `Normal(µ = 50.000, σ = 200)`, arredondada para inteiro |
| `X` | entregas de um módulo no ano | `Poisson(λ = 35)` → `E[X] = Var[X] = 35` |
| `T` | total de entregas no ano | depende de como `N` e `X` se combinam |

O arredondamento de `N` (módulos são contáveis) acrescenta `1/12` à variância
(`Var[N] = σ² + 1/12`), efeito desprezível, mas considerado na solução exata.

**Pergunta formal:** encontrar o maior `t` tal que `P(T ≥ t) ≥ 0,99`, ou seja, o
**quantil de 1%** de `T`:

$$
t_{0,99} = \min\{\, t : F_T(t) \ge 0{,}01 \,\}.
$$

Na simulação, isso é exatamente o procedimento da aula com o sinal invertido: ordenar as
10.000 simulações em ordem crescente e ler a **posição 100** (`⌈10.000 × 0,01⌉`). No exemplo
do óleo (95%, cauda direita) a aula ordenou do maior para o menor e leu a posição 500.

## 3. Modelo da disciplina — `T = N · X`

É a tradução direta da planilha da aula (coluna `=B2*C2`): em cada linha sorteia-se um `N`
e **um único** `X`, e o total é o produto. Com `N` e `X` independentes:

$$
E[T] = \mu\lambda = 1.750.000
$$

$$
\operatorname{Var}[T] = E[N^2]\,E[X^2] - (\mu\lambda)^2
= \sigma^2\lambda + \sigma^2\lambda^2 + \mu^2\lambda \approx 8{,}755\times10^{10}
\quad(\text{desvio} \approx 295.889)
$$

A distribuição acumulada exata é obtida condicionando em `X`:

$$
F_T(t) = P(X = 0) + \sum_{x \ge 1} P(X = x)\; P\!\left(N \le \left\lfloor t/x \right\rfloor\right)
$$

**Quantil exato de 1%: 1.099.582 entregas/ano.** Note que ele é praticamente
`50.000 × 22`, pois `22` é o quantil de 1% da `Poisson(35)`: a incerteza de `T` é dominada
por um único sorteio de `X` multiplicado por 50.000.

## 4. Modelo composto — `T = X₁ + X₂ + … + X_N`

O enunciado diz que **cada módulo** gera entregas segundo uma Poisson. Tratando os módulos
como independentes, o total é uma soma aleatória (processo de Poisson composto).

**Propriedade aditiva.** A função geradora de probabilidades da Poisson é
`G_X(s) = e^{λ(s−1)}`. Para `n` cópias independentes,
`G_{ΣXᵢ}(s) = [e^{λ(s−1)}]ⁿ = e^{nλ(s−1)}`, que é a geradora de uma `Poisson(nλ)`. Logo

$$
T \mid N = n \;\sim\; \text{Poisson}(\lambda n).
$$

Isso permite simular cada iteração com **um** sorteio de `Poisson(λN)` em vez de somar
≈ 50.000 sorteios (5 × 10⁸ números no total) — mesmo resultado em distribuição, testado em
`tests/test_modelos.py` com o teste de Kolmogorov–Smirnov.

**Lei da variância total:**

$$
E[T] = E\big[E[T\mid N]\big] = \lambda\mu = 1.750.000
$$

$$
\operatorname{Var}[T] = E\big[\operatorname{Var}(T\mid N)\big] + \operatorname{Var}\big(E[T\mid N]\big)
= \lambda\mu + \lambda^2\sigma^2 = 1.750.000 + 49.000.000 \approx 5{,}075\times10^{7}
$$

(desvio ≈ 7.124). A parcela `λ²σ² = 49 milhões` (incerteza no número de módulos) domina a
parcela `λµ = 1,75 milhão` (aleatoriedade da Poisson).

Distribuição exata (mistura Normal–Poisson):

$$
F_T(t) = \sum_n P(N = n)\; F_{\text{Poisson}}(t;\, \lambda n).
$$

**Quantil exato de 1%: 1.733.429 entregas/ano.** Pelo Teorema Central do Limite,
`T ≈ Normal(1.750.000; 7.124²)` e `1.750.000 − 2,3263 × 7.124 ≈ 1.733.427`, praticamente o
mesmo valor.

## 5. Por que os dois modelos diferem tanto?

Generalizando com uma correlação `ρ` entre as entregas de módulos diferentes:

$$
\operatorname{Var}\Big(\sum_{i=1}^{n} X_i\Big) = n\lambda + n(n-1)\rho\lambda.
$$

- `ρ = 0` (módulos independentes) → `nλ`: **modelo composto**.
- `ρ = 1` (todos os módulos produzem igual no ano) → `n²λ`: **modelo da disciplina**.

O método da planilha supõe, portanto, **correlação perfeita** entre os 50.000 módulos, o que
multiplica a variância por ≈ `n` (≈ 1.700 vezes) e torna a resposta muito mais
conservadora. A aula (slide 104) alerta exatamente para isso: *as variáveis são
independentes? Se não forem, incluir a correlação na simulação.*

| | Método da disciplina | Modelo composto |
|---|---:|---:|
| Hipótese entre módulos | correlação perfeita (`ρ = 1`) | independência (`ρ = 0`) |
| `E[T]` | 1.750.000 | 1.750.000 |
| Desvio-padrão de `T` | ≈ 295.889 | ≈ 7.124 |
| Mínimo com 99% (exato) | 1.099.582 | 1.733.429 |

**Leitura gerencial.** Se a produtividade dos módulos varia de forma independente, a
divisão pode se comprometer com cerca de **1,733 milhão** de entregas/ano com 99% de
confiança. O valor de **≈ 1,10 milhão** é o piso para o cenário extremo em que um fator
comum (equipe, tecnologia, prazos) afeta todos os módulos igualmente. Na realidade, o
valor fica entre os dois, conforme a correlação real.

## 6. Erro de Monte Carlo

Com `n = 10.000`, o erro-padrão assintótico do quantil amostral é

$$
\operatorname{EP}(\hat t_\alpha) \approx \frac{\sqrt{\alpha(1-\alpha)/n}}{f_T(t_\alpha)}.
$$

Para o modelo composto, `f_T(t_α) ≈ φ(2,326)/7.124 ≈ 3,74 × 10⁻⁶`, logo `EP ≈ 266`
entregas. O *bootstrap* do código estima ≈ 331, da mesma ordem de grandeza (o *bootstrap*
de quantis extremos é ruidoso). A diferença entre o valor simulado (1.733.006) e o exato
(1.733.429) é de 423 entregas, ≈ 1,6 EP: **dentro do esperado, a simulação está correta**.

## 7. Validação implementada

1. Momentos simulados × fórmulas fechadas (média e variância).
2. Quantil simulado × quantil exato (busca binária sobre a CDF exata).
3. Casos degenerados (`σ = 0`) × quantis da Poisson pura.
4. Atalho `Poisson(λN)` × soma força-bruta de Poissons (teste KS).
5. Convergência com 200.000 simulações (erro relativo < 0,1% no modelo composto).
