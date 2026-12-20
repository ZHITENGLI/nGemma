# How the scale replay works

[Overview](../README.md) · [Reproduction guide](reproduce.md) · [Article](https://zhitengli.github.io/blog/2026/gemma-4-hyperball/)

## 1. Measure an uncorrected radius

For an output-by-input projection $W \in \mathbb{R}^{m \times n}$, use the root mean square of its row lengths.

$$
r(W) = \frac{\lVert W\rVert_F}{\sqrt{m}} =
\sqrt{\frac{1}{m}\sum_{i=1}^{m}\lVert W_{i,:}\rVert_2^2}.
$$

This is a matrix statistic. Individual row lengths can vary widely. A projection group collects matrices multiplied by the same scalar in one layer of one model. Its observed radius is the median over those matrices. An expert bank contributes one gate matrix and one up matrix per expert before aggregation.

The test is $|r(W)/s_t - 1| \le 0.0005$. The prediction $s_t$ uses only the random stream and a position. Division by $r(W)$ itself would force the answer to be one and erase the residuals we want to measure.

## 2. Match positions across architectures

Reset the key to seed 42 at the start of each model. Layers and draw indices both start at zero. For stride $p$, local offset $j$ in layer $\ell$ consumes draw $p\ell+j$.

| Base | Layers | Draw order within a layer | Scalar groups |
|:--|--:|:--|--:|
| E2B | 35 | QKV · O · gate/up · down · PLE write-back | 175 |
| E4B | 42 | QKV · O · gate/up · down · PLE write-back | 210 |
| 12B | 48 | QKV · O · gate/up · down | 192 |
| 26B-A4B | 30 | QKV · O · expert gate/up · **router columns** · **expert down** · shared down · shared gate/up | 150 |
| 31B | 60 | QKV · O · gate/up · down | 240 |

**Bold** positions in 26B consume a key each but produce vectors. They advance the sequence without contributing a scalar group. PLE write-back is the **per_layer_projection** matrix.

In E4B, layer 1 uses draw 6 for O. In 31B, layer 1 uses draw 6 for gate/up. The three individual radii are 0.964546, 0.964328 and 0.964334. The 31B median is 0.964331. This example leads to two checks that require no assumption about the random generator.

* **Two models.** Take the four shared roles in E4B layers 1 through 41. For role $j$ in layer $\ell$, pair E4B index $5\ell+j$ with 31B index $4\ell+j$ or $5\ell+j$. The two rules agree in layer zero, so exclude it. There are $41\times 4=164$ anchors.
* **All five.** Restrict the same roles to layers 1 through 29. Skip the two vector offsets of 26B whenever the matched index would land on one. Use its shared MLP as the named counterpart. Both rules now have the same 84 anchors.

Compare the largest and smallest radius at each anchor. Within a spread of 0.0005, the counts are 3 versus 164 for the pair, and 0 versus 84 for all five. See [alignment](../ngemma/experiment.py).

## 3. Generate the multipliers

Split a partitionable Threefry2x32 key into two children. Child zero becomes the next key. Draw FP32 uniforms from child one. A vector draw uses consecutive counters under the same child.

For the standard normal CDF $\Phi$, define the truncated-normal quantile

$$
T_\delta(u) = \Phi^{-1}\left((1-u)\Phi(1-\delta)+u\Phi(1+\delta)\right).
$$

Use $\delta=0.05$ for scalar groups and router columns, and $\delta=0.02$ for expert down. This conditions a **standard normal** on a narrow interval around one. On E4B, the median absolute error in radius drops from 938 ppm for $0.95+0.10u$ to 1.58 ppm for $T_{0.05}(u)$.

There are two useful numerical implementations in [scales.py](../ngemma/scales.py).

* `quantile` uses Python’s standard normal CDF and inverse. Use it to understand the distribution. In the example above it gives 0.964549 to six decimal places.
* `radius` and `reciprocal` reproduce a calibrated FP32 calculation. The first interpolates in the error-function domain, approximates the logarithm with a piecewise polynomial, and evaluates the inverse error function with a Horner polynomial. The second uses a piecewise reciprocal estimate and a refinement step. Intermediate rounding matters. The example gives 0.9645484089851379 at this precision.

The CLI uses the second path. The coefficients are a numerical reconstruction. Multiple implementations could produce the same observed rounding. [The JAX check](../tools/check_jax.py) independently verifies the keys and uniforms up to the input of these maps.

## 4. Check additional tensors

The Q and K RMSNorm gain vectors are constant within each layer. Their schedule reuses the uniforms with a different index. Write $C=1/8$ for sliding attention and $C=1/16$ for full attention.

$$
q = 0.95 + (1.05-0.95)u,\qquad k \simeq C/q .
$$

The actual FP32 replay rounds the endpoints before subtracting, uses the calibrated reciprocal, then subtracts and adds one in FP32. See `qk_slots` and `Scales`. E2B shares KV from layer 15 onward and E4B from layer 24. Both reuse the latest source of the same attention type. For the other sizes, read every sixth layer before advancing to the next offset.

For 26B, one key per layer generates 2,816 router values, and another generates 128 expert values. The predicted gains are $32/T_{0.05}(u_j)$ and $1/T_{0.02}(u_e)$ at their respective draws. The archive stores one digest per model. It covers 430 layer-level Q/K scalars expanded over channels, plus 84,480 router and 3,840 expert entries across the family. A matching digest tests the entire ordered list. See [the byte order](reproduce.md#fingerprints).

## 5. Change coordinates

| Text weights | Transformation |
|:--|:--|
| QKV, shared gate/up, expert gate/up | Divide the projections by their group multiplier and multiply the corresponding pre-norm gain by it. |
| O, shared down, PLE write-back | Divide the matrix by its predicted multiplier. The following RMSNorm suppresses the common factor. |
| Q/K gains | Set the vectors to 1 and $C$ using the actual shared K source. |
| Router | For stored gain $g_j$, multiply column $j$ of the projection by $g_j/32$ and set its gain to 32. |
| Expert down | Multiply the output matrix of expert $e$ by its stored per-expert gain and set that gain to one. |

For a positive $s$, ignoring any learned affine gain, $\mathrm{RMSNorm}_\epsilon(sx)=\mathrm{RMSNorm}_{\epsilon/s^2}(x)$. This is why the output-side change is usually small and why it can still be measurable with a fixed $\epsilon$. The export leaves the original configuration intact. Finite-precision Q/K products and BF16 storage also affect outputs.

The [full transformation](../ngemma/checkpoint.py) leaves embeddings, skip scales, PLE input gates, vision and audio weights untouched. This experiment reconstructs a scale pattern. It cannot by itself determine when that pattern was introduced, or establish the exact training optimizer.
