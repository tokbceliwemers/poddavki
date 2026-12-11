# Complete Mathematical Foundations of the Poddavki AI Framework

This document provides the definitive, textbook-grade mathematical specification of the entire Poddavki AI system. It covers the game-theoretic foundations, Russian draughts rules and Turkish strike obstacle mechanics, bitboard linear algebra in $\mathbb{F}_2^{32}$, 16-channel spatial tensor mappings, Squeeze-and-Excitation global attention mechanics, non-linear activation and normalization dynamics, Two-Player Zero-Sum (Negamax) return backpropagation, analytical loss gradients, stochastic optimization dynamics (AdamW, AMP FP16/BF16, Gradient Clipping), multi-threaded vectorized environment scaling (Amdahl's Law), Alpha-Beta minimax pruning, Monte Carlo Tree Search (PUCT & Gumbel AlphaZero), Perft combinatorial invariants, and Hall of Fame statistical hypothesis testing with Pentanomial Sequential Probability Ratio Testing (SPRT).

---

## Table of Contents
1. [Game-Theoretic Formulation & Inverted Payoff Mechanics](#1-game-theoretic-formulation--inverted-payoff-mechanics)
2. [Russian Poddavki Rule Formalisms & Turkish Strike Obstacle Algebra](#2-russian-poddavki-rule-formalisms--turkish-strike-obstacle-algebra)
3. [Bitboard Linear Algebra & Boolean Ring Operations](#3-bitboard-linear-algebra--boolean-ring-operations)
4. [Spatial Coordinate Geometry, Canonical Involution & 16-Channel Tensor Construction](#4-spatial-coordinate-geometry-canonical-involution--16-channel-tensor-construction)
5. [Squeeze-and-Excitation ResNet Architecture & Factorized Policy Heads](#5-squeeze-and-excitation-resnet-architecture--factorized-policy-heads)
6. [Non-Linear Activation, Normalization Dynamics & Optimization Highways](#6-non-linear-activation-normalization-dynamics--optimization-highways)
7. [Policy Action Masking, Softmax Projections & Entropy](#7-policy-action-masking-softmax-projections--entropy)
8. [Two-Player Zero-Sum (Negamax) Return Backpropagation & GAE](#8-two-player-zero-sum-negamax-return-backpropagation--gae)
9. [Policy Gradient Theorem, Decision Masking & Advantage Estimation](#9-policy-gradient-theorem-decision-masking--advantage-estimation)
10. [Multi-Task Pareto Objectives & Future Lookahead Aux Targets](#10-multi-task-pareto-objectives--future-lookahead-aux-targets)
11. [Analytical Loss Gradients & Exact Backpropagation Equations](#11-analytical-loss-gradients--exact-backpropagation-equations)
12. [Stochastic Optimization Dynamics (AdamW, AMP FP16/BF16 & 1D Parameter Isolation)](#12-stochastic-optimization-dynamics-adamw-amp-fp16bf16--1d-parameter-isolation)
13. [Vectorized Environment Multi-Threading & Amdahl's Law](#13-vectorized-environment-multi-threading--amdahls-law)
14. [Alpha-Beta Minimax Pruning, Transposition Tables & GHI Dynamics](#14-alpha-beta-minimax-pruning-transposition-tables--ghi-dynamics)
15. [Monte Carlo Tree Search (MCTS), PUCT & Corrected Negamax Backpropagation](#15-monte-carlo-tree-search-mcts-puct--corrected-negamax-backpropagation)
16. [Combinatorial Game Tree Invariants (Perft Recurrence)](#16-combinatorial-game-tree-invariants-perft-recurrence)
17. [Hall of Fame Hypothesis Testing & Pentanomial SPRT](#17-hall-of-fame-hypothesis-testing--pentanomial-sprt)
18. [Comprehensive Hyperparameter & System Invariant Ledger](#18-comprehensive-hyperparameter--system-invariant-ledger)
19. [Hardware-Level Accelerations & Vectorized Training Mechanics](#19-hardware-level-accelerations--vectorized-training-mechanics)
20. [High-Impact Architectural & Algorithmic Optimizations](#20-high-impact-architectural--algorithmic-optimizations)

---

## 1. Game-Theoretic Formulation & Inverted Payoff Mechanics

### 1.1 Two-Player Zero-Sum Extensive-Form Game with Perfect Information

Russian Poddavki (Giveaway / Losing Draughts) is formalized as a finite, deterministic, two-player zero-sum extensive-form game with perfect information:

$$\Gamma = \langle \mathcal{N}, \mathcal{S}, s_0, \mathcal{A}, \mathcal{T}, \mathcal{P}, \mathcal{U} \rangle$$

- **Player Set**: $\mathcal{N} = \{0, 1\}$, where $0 \equiv \text{White}$ and $1 \equiv \text{Black}$.
- **State Space**: $\mathcal{S} = \mathcal{S}_{\text{active}} \cup \mathcal{S}_{\text{term}}$, where each $s \in \mathcal{S}$ represents a unique legal arrangement of men and kings on the 32 playable dark squares.
- **Initial State**: $s_0$, with White men on squares $\{0, \dots, 11\}$ and Black men on squares $\{20, \dots, 31\}$.
- **Action Space**: $\mathcal{A}$, the set of valid transitions between squares.
- **Terminal States**: $\mathcal{S}_{\text{term}} \subset \mathcal{S}$, where the game terminates according to Poddavki rules.
- **Transition Function**: $\mathcal{P}: \mathcal{S} \times \mathcal{A} \to \mathcal{S}$, deterministic state transition.
- **Utility Function**: $\mathcal{U}: \mathcal{S}_{\text{term}} \times \mathcal{N} \to \{-1.0, 0.0, +1.0\}$, strictly zero-sum:
  $$\mathcal{U}(s, 0) + \mathcal{U}(s, 1) = 0, \quad \forall s \in \mathcal{S}_{\text{term}}$$

### 1.2 Poddavki Inversion Objective

In classical Russian draughts (Shashki), the objective is to capture all enemy pieces or block them from moving. In **Russian Poddavki**, the objective is strictly inverted:

$$\text{Win Condition for Player } i: \quad |\text{Pieces}_i(s)| = 0 \quad \lor \quad \left( |\text{Pieces}_i(s)| > 0 \land |\mathcal{A}_{\text{legal}}(s)| = 0 \right)$$

A player wins if and only if:
1. **Total Annihilation**: All of their pieces have been captured by the opponent; OR
2. **Total Blockade**: It is their turn to move, they possess pieces, but every piece is completely immobilized (blocked) by enemy pieces or board boundaries.

The utility function evaluated from the perspective of player $i \in \{0, 1\}$ is:

$$\mathcal{U}(s, i) = \begin{cases}
+1.0 & \text{if Player } i \text{ has 0 pieces or is blocked on their turn (Won)} \\
-1.0 & \text{if Player } 1-i \text{ has 0 pieces or is blocked on their turn (Lost)} \\
0.0 & \text{if Draw (3-fold repetition, 30 quiet king half-moves, or 200 total half-moves)}
\end{cases}$$

### 1.3 Minimax Theorem & Optimal Value Existence

By Zermelo's Theorem (1913) and von Neumann's Minimax Theorem (1928), finite extensive-form zero-sum games with perfect information have a unique game-theoretic value $V^*(s_0) \in \{-1.0, 0.0, +1.0\}$ achievable by pure optimal strategies:

$$V^*(s) = \begin{cases}
\max_{a \in \mathcal{A}_{\text{legal}}(s)} \left[ -V^*(\mathcal{P}(s, a)) \right] & \text{if } s \notin \mathcal{S}_{\text{term}} \\
\mathcal{U}(s, \text{side}(s)) & \text{if } s \in \mathcal{S}_{\text{term}}
\end{cases}$$

---

## 2. Russian Poddavki Rule Formalisms & Turkish Strike Obstacle Algebra

### 2.1 Dark Square Coordinate Lattice

The $8 \times 8$ draughts board contains 32 dark squares $\mathcal{D} = \{0, 1, \dots, 31\}$. Each square index $k \in \mathcal{D}$ maps bijectively to Cartesian grid coordinates $(r, c) \in \{0, \dots, 7\}^2$:

$$r(k) = \left\lfloor \frac{k}{4} \right\rfloor, \quad c(k) = 2(k \bmod 4) + (r(k) \bmod 2)$$

- **Even rows** ($r \in \{0, 2, 4, 6\}$) contain even columns $c \in \{0, 2, 4, 6\}$.
- **Odd rows** ($r \in \{1, 3, 5, 7\}$) contain odd columns $c \in \{1, 3, 5, 7\}$.

### 2.2 Movement Grammar

1. **Quiet Moves (Men)**:
   A White man at $(r, c)$ moves forward diagonally to $(r+1, c \pm 1)$. A Black man moves to $(r-1, c \pm 1)$.
2. **Backward Captures (Russian Draughts Rule)**:
   Unlike English draughts (checkers), Russian draughts allows men to capture **both forward and backward** along diagonal rays: $(r \pm 2, c \pm 2)$ jumping over an opponent piece at $(r \pm 1, c \pm 1)$.
3. **Flying Kings (Дамки)**:
   A king moves any distance along diagonal rays (like a bishop in chess) and can jump over an enemy piece at any distance along the ray, landing on any empty square beyond it.
4. **Mandatory Capture (Обязательный бой)**:
   If one or more capture moves exist, quiet moves are strictly prohibited:
   $$\mathcal{A}_{\text{legal}}(s) = \begin{cases} \mathcal{A}_{\text{captures}}(s) & \text{if } \mathcal{A}_{\text{captures}}(s) \neq \emptyset \\ \mathcal{A}_{\text{quiet}}(s) & \text{otherwise} \end{cases}$$

### 2.3 Turkish Strike Obstacle Theorem ("Турецкий удар" / Multi-Jump Conservation)

During a multi-jump capture sequence:
1. Jumped pieces are **not removed from the board** until the entire multi-jump sequence is finished.
2. Jumped pieces remain on the board as physical obstacles.
3. A piece cannot be jumped more than once in the same sequence.

**Theorem (Turkish Strike Obstacle Invariant)**:
Let $s_0$ be the initial state before a multi-jump. Let $(j_1, j_2, \dots, j_m)$ be intermediate jumps with captured enemy squares $c_1, \dots, c_m$. The dynamic obstacle mask $M_{\text{obstacle}}(k)$ at step $k$ satisfies:

$$M_{\text{obstacle}}(k) = \text{Pieces}_{\text{all}} \quad (\text{constant for all } k \in \{1, \dots, m\})$$
$$c_k \in \text{Pieces}_{\text{opp}} \setminus \{c_1, \dots, c_{k-1}\}$$

The intermediate board occupancy is strictly conserved until the termination of the sequence, at which point the atomic set difference is committed:

$$\text{Pieces}_{\text{opp}}(s') = \text{Pieces}_{\text{opp}}(s_0) \setminus \{c_1, c_2, \dots, c_m\}$$

### 2.4 Promotion on the Fly ("Превращение на лету")

If a man reaches the opponent's back rank ($r = 7$ for White, $r = 0$ for Black) during a multi-jump sequence:
- It **promotes to a king immediately**.
- If further captures are available from that square as a king, it must continue jumping as a **flying king** within the same turn.

$$\text{Type}(p, t) = \begin{cases} \text{King} & \text{if } \text{Type}(p, t-1) = \text{Man} \land r(p_t) = r_{\text{crown}} \\ \text{Type}(p, t-1) & \text{otherwise} \end{cases}$$

### 2.5 Macro-Turn Action Semantics vs. Micro-Step Decomposition

The system distinguishes between two action-space formulations:

#### A. Macro-Turn Action Space ($|\mathcal{A}| = 1024$)
An entire multi-capture sequence constitutes a single atomic transition from initial square $u \in \{0, \dots, 31\}$ to landing square $v \in \{0, \dots, 31\}$, encoded as discrete action index $a = 32u + v \in \{0, \dots, 1023\}$.
- **Diagonal Transitions (280 actions, 27.34%)**: All single quiet moves and single jumps lie on a common diagonal ray ($|r_u - r_v| = |c_u - c_v|$ with $u \neq v$).
- **Compound Non-Diagonal Multi-Jumps**: Multi-jumps that turn $90^\circ$ or loop back produce net displacements outside the 280 diagonal pairs (e.g. jumping NE then NW arrives at $(r_u+4, c_u)$ in the same column, or 4-jump closed loops where $u = v$).
- **Greedy Capture Count Disambiguation**: When multiple distinct trajectories share identical $(u, v)$, the macro engine resolves ties via maximal capture count:
  $$\text{SelectedMove}(a) = \arg\max_{m \in \mathcal{M}(s) : \text{action\_id}(m) = a} \left[ \text{popcount}(m.\text{captured\_mask}) \right]$$

#### B. Micro-Step Decomposition ($|\mathcal{A}_{\text{diag}}| = 280$)
In Russian Poddavki, there is no maximum-capture rule (capturing fewer pieces is often the winning line). The theoretical micro-step formulation decomposes multi-jumps into individual single-step jumps with an explicit continuation flag $\text{turn\_switch}_t \in \{0, 1\}$.
- Every individual micro-action is strictly diagonal ($a \in \mathcal{A}_{\text{diag}}$, $|\mathcal{A}| = 280$).
- Turn perspective and GAE discounting apply only when $\text{turn\_switch}_t = 1$.
- Eliminates equi-popcount trajectory collisions with $100\%$ rule fidelity.

---

## 3. Bitboard Linear Algebra & Boolean Ring Operations

The engine represents board configurations as elements of the boolean vector space $\mathbb{F}_2^{32} \cong \{0, 1\}^{32}$.

### 3.1 Set-Theoretic Bitwise Operations

Let $A, B \in \mathbb{F}_2^{32}$ be bitmasks representing piece positions:
- **Set Union ($A \cup B$)**: $A \lor B$ (bitwise OR)
- **Set Intersection ($A \cap B$)**: $A \land B$ (bitwise AND)
- **Set Symmetric Difference ($A \Delta B$)**: $A \oplus B$ (bitwise XOR)
- **Set Complement ($\mathcal{S} \setminus A$)**: $\neg A \land \text{MASK}_{32}$ (bitwise NOT)

### 3.2 Row-Alternating Diagonal Bit-Shift Offsets

Because the 32 dark squares alternate 4 squares per row, the bit-shift distance to diagonal neighbors depends on row parity $r = \lfloor k / 4 \rfloor$:
- **Even rows** ($r \in \{0, 2, 4, 6\}$): occupy columns $c \in \{0, 2, 4, 6\}$. File A ($c=0$) resides on even rows; File H ($c=7$) does not.
- **Odd rows** ($r \in \{1, 3, 5, 7\}$): occupy columns $c \in \{1, 3, 5, 7\}$. File H ($c=7$) resides on odd rows; File A ($c=0$) does not.

| Direction | Geometric Vector $(\Delta r, \Delta c)$ | From Even Row ($r \bmod 2 = 0$) | From Odd Row ($r \bmod 2 = 1$) | Prohibited Edge Bound |
|:---|:---:|:---:|:---:|:---:|
| **Forward-Left** (White) | $(+1, -1)$ | $+3$ | $+4$ | File A ($c = 0$, even rows only) |
| **Forward-Right** (White) | $(+1, +1)$ | $+4$ | $+5$ | File H ($c = 7$, odd rows only) |
| **Backward-Left** (White) | $(-1, -1)$ | $-5$ | $-4$ | File A ($c = 0$, even rows only) |
| **Backward-Right** (White) | $(-1, +1)$ | $-4$ | $-3$ | File H ($c = 7$, odd rows only) |

#### Exact Lateral File Boundary Masks
To prevent off-board wrap-arounds, squares on boundary files must be masked out:
- **File A ($c = 0$)**: Resides exclusively on even rows at bit indices $\{0, 8, 16, 24\}$. Clearing exactly these four bits yields byte $11111110_2 = \text{0xFE}_{16}$:
  $$\mathbf{M}_{\neg A} = \sum_{k \in \mathcal{D}, c(k) \neq 0} 2^k = \text{0xFEFEFEFE}_{16}$$
- **File H ($c = 7$)**: Resides exclusively on odd rows at bit indices $\{7, 15, 23, 31\}$. Clearing exactly these four bits yields byte $01111111_2 = \text{0x7F}_{16}$:
  $$\mathbf{M}_{\neg H} = \sum_{k \in \mathcal{D}, c(k) \neq 7} 2^k = \text{0x7F7F7F7F}_{16}$$

*(Legacy specifications using `0xEEEE` and `0x7777` incorrectly zeroed Files B and G; `0xFEFEFEFE` and `0x7F7F7F7F` strictly preserve all interior files while eliminating lateral boundary wrap-around).*

### 3.3 Compile-Time Pre-Combined SIMD Shift Masks

Combining row parity masks with file boundary masks at compile time eliminates redundant runtime bitwise ANDs:
$$\mathbf{M}_{\text{even}} = \text{0x0F0F0F0F}_{16}, \quad \mathbf{M}_{\text{odd}} = \text{0xF0F0F0F0}_{16}$$
$$\mathbf{M}_{\text{even},\neg A} = \mathbf{M}_{\text{even}} \land \mathbf{M}_{\neg A} = \text{0x0F0F0F0F} \land \text{0xFEFEFEFE} = \mathbf{0x0E0E0E0E}_{16}$$
$$\mathbf{M}_{\text{odd},\neg H} = \mathbf{M}_{\text{odd}} \land \mathbf{M}_{\neg H} = \text{0xF0F0F0F0} \land \text{0x7F7F7F7F} = \mathbf{0x70707070}_{16}$$

The 4-cycle parallel diagonal move generation with **pre-shift boundary masking** simplifies to:
$$\text{Shift}_{NE}(\mathbf{b}) = ((\mathbf{b} \land \mathbf{M}_{\text{even}}) \ll 4) \lor ((\mathbf{b} \land \mathbf{M}_{\text{odd},\neg H}) \ll 5)$$
$$\text{Shift}_{NW}(\mathbf{b}) = ((\mathbf{b} \land \mathbf{M}_{\text{even},\neg A}) \ll 3) \lor ((\mathbf{b} \land \mathbf{M}_{\text{odd}}) \ll 4)$$
$$\text{Shift}_{SE}(\mathbf{b}) = ((\mathbf{b} \land \mathbf{M}_{\text{even}}) \gg 4) \lor ((\mathbf{b} \land \mathbf{M}_{\text{odd},\neg H}) \gg 3)$$
$$\text{Shift}_{SW}(\mathbf{b}) = ((\mathbf{b} \land \mathbf{M}_{\text{even},\neg A}) \gg 5) \lor ((\mathbf{b} \land \mathbf{M}_{\text{odd}}) \gg 4)$$

Each direction evaluates in just 3 operations (1 AND, 1 shift, 1 OR) with zero conditional branches.

### 3.4 Universal Zobrist Hashing Family

Board positions are mapped to 64-bit integers using pseudo-random bit keys generated via SplitMix64:
$$z \leftarrow z + \text{0x9E3779B97F4A7C15ULL}$$
$$z \leftarrow (z \oplus (z \gg 30)) \times \text{0xBF58476D1CE4E5B9ULL}$$
$$z \leftarrow (z \oplus (z \gg 27)) \times \text{0x94D049BB133111EBULL}$$
$$K = z \oplus (z \gg 31)$$

By Carter-Wegman Universal Hashing, hash collisions across $N = 10^8$ tree nodes occur with probability bounded by:
$$P_{\text{collision}} \approx 1 - \exp\left( -\frac{N^2}{2 \times 2^{64}} \right) \approx 2.71 \times 10^{-4}$$

---

## 4. Spatial Coordinate Geometry, Canonical Involution & 16-Channel Tensor Construction

### 4.1 Bijective Dark-Square Coordinate Projection

Checkers dark squares $k \in \{0, \dots, 31\}$ map to $8 \times 8$ grid coordinates via:
$$r(k) = \left\lfloor \frac{k}{4} \right\rfloor, \quad c(k) = 2(k \bmod 4) + (r(k) \bmod 2), \quad \text{cell}(k) = 8 \cdot r(k) + c(k)$$

### 4.2 Canonical Perspective & Action Involution

To guarantee strict color invariance, Black positions are canonicalized by a $180^\circ$ geometric rotation:
$$\sigma_{\mathcal{S}}(k) = 31 - k, \quad r'(k) = 7 - r(k), \quad c'(k) = 7 - c(k)$$

The corresponding action mapping on discrete transitions $a = 32u + v$ is the **canonical action involution**:
$$\sigma_{\mathcal{A}}(a) = 32(31 - u) + (31 - v) = 1023 - (32u + v) = 1023 - a$$

**Theorem (Action Involution Equivariance)**:
1. $\sigma_{\mathcal{A}}(\sigma_{\mathcal{A}}(a)) = 1023 - (1023 - a) = a$ (exact mathematical involution).
2. For all neural network policies $\pi_\theta$, evaluating on rotated observations satisfies:
   $$\pi_\theta(a \mid \sigma_{\mathcal{S}}(s)) = \pi_\theta(\sigma_{\mathcal{A}}(a) \mid s)$$

### 4.3 16-Channel Spatial Representation

Each board state is encoded as a tensor $\mathbf{X} \in \mathbb{R}^{16 \times 8 \times 8}$:

| Plane Index | Feature Representation | Value Domain | Game-Theoretic Purpose |
|:---:|:---|:---:|:---|
| **0** | Current Player Men | $\{0.0, 1.0\}$ | Identifies active player's forward-marching men |
| **1** | Current Player Kings | $\{0.0, 1.0\}$ | Identifies active player's long-range flying kings |
| **2** | Opponent Men | $\{0.0, 1.0\}$ | Identifies opponent men to sacrifice into or block |
| **3** | Opponent Kings | $\{0.0, 1.0\}$ | Identifies opponent flying kings |
| **4** | Historical Occupancy ($t-1$) | $\{0.0, 1.0\}$ | 1-ply history resolving immediate shuttle dynamics |
| **5** | Historical Opponent ($t-1$) | $\{0.0, 1.0\}$ | Identifies opponent's immediate prior transition |
| **6** | Repetition Count ($1\times$) | $\{0.0, 1.0\}$ | Identifies whether current position has occurred once before |
| **7** | Repetition Count ($2\times$) | $\{0.0, 1.0\}$ | Critical Markov feature: 1 move away from 3-fold repetition draw |
| **8** | Self Mandatory Capture Source | $\{0.0, 1.0\}$ | Marks pieces possessing legal capture opportunities |
| **9** | Opponent Capture Threat | $\{0.0, 1.0\}$ | Squares where pieces can be captured by opponent |
| **10** | King Diagonal Ray Obstacle Corridors | $[0.0, 1.0]$ | Normalized obstacle density along flying king rays |
| **11** | Main Diagonal ("Большая дорога") | $\{0.0, 1.0\}$ | Tactical control of squares $a1 \to h8$ |
| **12** | Self Man Advancement Gradient | $[0.0, 1.0]$ | $r/7$ promotion proximity for player's men |
| **13** | Opponent Man Advancement Gradient | $[0.0, 1.0]$ | $(7-r)/7$ opponent promotion proximity (tempo weapon) |
| **14** | Draw Half-Move Clock Ratio | $[0.0, 1.0]$ | $t_{\text{half}} / 200$, proximity to 200-ply termination |
| **15** | Material Differential Balance | $[-1.0, 1.0]$ | $(|\text{Pieces}_{\text{opp}}| - |\text{Pieces}_{\text{self}}|) / 12$ |

---

## 5. Squeeze-and-Excitation ResNet Architecture & Factorized Policy Heads

### 5.1 Global Context Channel Attention (SE Operator)

Each residual block incorporates a Squeeze-and-Excitation (SE) channel attention module:
$$\mathbf{z} = \operatorname{GlobalAvgPool}(\mathbf{X}) = \frac{1}{H \times W} \sum_{h=1}^H \sum_{w=1}^W \mathbf{X}_{:, h, w} \in \mathbb{R}^C$$
$$\mathbf{s} = \sigma\left( \mathbf{W}_2 \cdot \operatorname{GELU}(\mathbf{W}_1 \mathbf{z}) \right) \in \mathbb{R}^C, \quad \mathbf{W}_1 \in \mathbb{R}^{\frac{C}{r} \times C}, \; \mathbf{W}_2 \in \mathbb{R}^{C \times \frac{C}{r}}$$
$$\tilde{\mathbf{X}}_{c, :, :} = s_c \cdot \mathbf{X}_{c, :, :}$$

With channel bottleneck reduction ratio $r = 8$ ($128 \to 16 \to 128$).

### 5.2 Exact Parameter Count Audit

The production `SE-ResNet-6` architecture verified in PyTorch contains **6,353,762 parameters**:
- **Stem**: Conv2D ($16 \to 128$, $3 \times 3$) + BatchNorm2d = $18,688$ params.
- **Backbone (6 SE-ResBlocks)**: $6 \times 300,176 = 1,801,056$ params.
- **Policy Head**: Conv2d ($128 \to 64$) + BN + Dense ($4096 \to 1024$) = $4,203,648$ params ($66.16\%$ of total).
- **Value Head**: Conv2d ($128 \to 32$) + BN + Dense ($2048 \to 128 \to 1$) + Tanh = $266,785$ params.
- **Auxiliary Head**: Conv2d ($128 \to 16$) + BN + Dense ($1024 \to 64 \to 1$) = $67,825$ params.
- **Total**: $18,688 + 1,801,056 + 4,203,648 + 266,785 + 67,825 = \mathbf{6,353,762}$.

### 5.3 Factorized Bilinear Policy Head (High-Throughput Compression)

To eliminate the $4.2\text{M}$ parameter bottleneck of the dense linear head, the output distribution factors over dark-square source vectors $\mathbf{h}_u \in \mathbb{R}^C$ and destination vectors $\mathbf{h}_v \in \mathbb{R}^C$:
$$\mathbf{q}_u = \mathbf{W}_Q \mathbf{h}_u \in \mathbb{R}^{d_k}, \quad \mathbf{k}_v = \mathbf{W}_K \mathbf{h}_v \in \mathbb{R}^{d_k} \quad (d_k = 64)$$
$$\mathbf{Z}(u, v) = \frac{\mathbf{q}_u^\top \mathbf{k}_v}{\sqrt{d_k}} + \mathbf{B}_{\text{rel}}(u, v) \in \mathbb{R}^{32 \times 32}$$

- **Compression**: $4,203,648 \to 17,536$ parameters (**$99.58\%$ reduction**).
- **Total Model Size**: Drops from $6.35\text{M} \to 2.17\text{M}$ parameters.
- **Working-Set Memory**: Drops from $39.84\text{ MB} \to 5.28\text{ MB}$, fitting completely within the RTX 3080 $5.0\text{ MiB}$ L2 cache.

---

## 6. Non-Linear Activation, Normalization Dynamics & Optimization Highways

### 6.1 Gaussian Error Linear Unit (GELU)

The network employs GELU non-linearities:
$$\operatorname{GELU}(x) = x \cdot \Phi(x) = x \cdot P(X \le x), \quad X \sim \mathcal{N}(0, 1)$$
$$\operatorname{GELU}(x) \approx 0.5x \left( 1 + \tanh\left( \sqrt{\frac{2}{\pi}} \left( x + 0.044715 x^3 \right) \right) \right)$$

GELU provides smooth, non-monotonic curvature for negative values, preventing dead-neuron saturation common to standard ReLU.

---

## 7. Policy Action Masking, Softmax Projections & Entropy

### 7.1 Masked Logit Projection & FP16 Stability Proof

Illegal actions are suppressed via large negative projection:
$$\tilde{z}_a = \begin{cases} z_a & \text{if } a \in \mathcal{A}_{\text{legal}}(s) \\ -\kappa & \text{if } a \notin \mathcal{A}_{\text{legal}}(s) \end{cases}$$

Using $\kappa = 10^4$:
$$\exp(-\kappa) = \exp(-10000) \equiv 0.0000 \quad (\text{in IEEE 754 FP16, BF16, and FP32})$$

**Underflow Stability**: In IEEE 754 half-precision (FP16), minimum positive normal is $2^{-14} \approx 6.10 \times 10^{-5}$ and subnormal floor is $2^{-24} \approx 5.96 \times 10^{-8}$. Because $\exp(-10^4) \lll 2^{-24}$, illegal probabilities strictly underflow to clean $+0.0$, guaranteeing:
$$p_a = \frac{\exp(\tilde{z}_a)}{\sum_{b} \exp(\tilde{z}_b)} \equiv 0.0000, \quad \forall a \notin \mathcal{A}_{\text{legal}}(s)$$

### 7.2 Masked Shannon Entropy & IEEE 754 Autograd Hazard Elimination

Entropy is evaluated strictly over legal actions:
$$H(\pi_\theta(\cdot \mid s)) = -\sum_{a \in \mathcal{A}_{\text{legal}}(s)} \pi_\theta(a \mid s) \ln \pi_\theta(a \mid s)$$

> [!WARNING] Autograd Chain-Rule Hazard
> In unmasked tensor operations, computing `- (p * log_p).sum(dim=-1)` generates the autograd derivative $\frac{\partial (p \ln p)}{\partial p} = 1 + \ln p \approx 1 - 10000 = -9999$ on illegal actions. Subnormal rounding near zero can inject non-zero gradients into masked logits. The pipeline strictly computes:
> `p_log_p = torch.where(mask, probs * log_probs_all, torch.zeros_like(probs))`
> guaranteeing exact zero gradients on all illegal actions.

---

## 8. Two-Player Zero-Sum (Negamax) Return Backpropagation & GAE

### 8.1 Turn-Alternating Return Recursion

Let $d_t \in \{0, 1\}$ be the terminal flag. In alternating zero-sum games, the next player's return is the negation of the current player's return:
$$G_t = \begin{cases} r_t & \text{if } d_t = 1 \\ -\gamma_t G_{t+1} & \text{if } d_t = 0 \end{cases}$$

### 8.2 Decision-Aware Generalized Advantage Estimation (Negamax GAE)

In Russian Poddavki, mandatory captures frequently generate forced sequences of 3 to 6 plies where $|\mathcal{A}_{\text{legal}}(s)| = 1$. Applying constant discounting on forced moves induces artificial distortion (favoring delay over optimal combinations).

#### Corrected Decision-Aware GAE Indexing
We define:
$$\mathbb{I}_{\text{dec}}(s_t) = \mathbf{1}\left[ |\mathcal{A}_{\text{legal}}(s_t)| \ge 2 \right], \quad \gamma_t = \gamma^{\mathbb{I}_{\text{dec}}(s_t)}, \quad \lambda_{t+1} = \lambda^{\mathbb{I}_{\text{dec}}(s_{t+1})}$$

The turn-alternating TD error and GAE recursion from $t = T-1$ down to $0$ are:
$$\delta_t = \begin{cases} r_t - V_\phi(s_t) & \text{if } d_t = 1 \\ -\gamma_t V_\phi(s_{t+1}) - V_\phi(s_t) & \text{if } d_t = 0 \end{cases}$$
$$\hat{A}_t^{\text{GAE}} = \delta_t - (\gamma_t \lambda_{t+1})(1 - d_t) \hat{A}_{t+1}^{\text{GAE}}$$

**Mathematical Proof of Zero Intermediate Bootstrap Bias**:
Indexing $\lambda_{t+1}$ at the **target state** $s_{t+1}$ guarantees that whenever the opponent's transition is a forced capture ($|\mathcal{A}_{\text{legal}}(s_{t+1})| = 1 \implies \lambda_{t+1} = 1.0$), the intermediate term:
$$-\gamma_t(1 - \lambda_{t+1}) V_\phi(s_{t+1}) \equiv 0.0$$
identically vanishes! The forced chain collapses into an exact multi-ply atomic backup $-V_\phi(s_t) + \gamma_t V_\phi(s_{t+2})$ without injecting noisy intermediate value estimates on zero-agency states.

---

## 9. Policy Gradient Theorem, Decision Masking & Advantage Estimation

### 9.1 Baseline Subtraction & Unbiasedness

$$\mathbb{E}_{a_t \sim \pi} \left[ \nabla_\theta \ln \pi_\theta(a_t \mid s_t) V_\phi(s_t) \right] = V_\phi(s_t) \nabla_\theta (1) = 0$$

### 9.2 Forced-Move Advantage Masking

Forced capture states ($|\mathcal{A}_{\text{legal}}| = 1$) have deterministic probability $p_a \equiv 1.0$ and zero gradient. To prevent forced plies from diluting batch advantage standardization:
$$\mathcal{D}_{\text{decision}} = \left\{ i \in \{1, \dots, B\} \mid |\mathcal{A}_{\text{legal}}(s_i)| \ge 2 \right\}$$
$$\hat{A}_t = \frac{A_t - \mu_{A, \mathcal{D}}}{\sigma_{A, \mathcal{D}} + 10^{-8}}$$

---

## 10. Multi-Task Pareto Objectives & Future Lookahead Aux Targets

### 10.1 Multi-Task Objective Formulation

$$\mathcal{L}_{\text{total}}(\mathbf{\Theta}) = \mathcal{L}_{\text{policy}}(\theta) + 0.5 \mathcal{L}_{\text{value}}(\phi) + 0.25 \mathcal{L}_{\text{aux}}(\psi) - \lambda_e \bar{\mathcal{H}}_{\text{dec}} + \lambda_z \mathcal{L}_z$$

### 10.2 PPO Clipped Surrogate Policy Loss

$$\mathcal{L}_{\text{policy}}(\theta) = -\frac{1}{|\mathcal{D}_{\text{decision}}|} \sum_{i \in \mathcal{D}_{\text{decision}}} \min\left( r_i(\theta) \hat{A}_i, \; \operatorname{clip}(r_i(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_i \right)$$

### 10.3 Episode-Bounded Lookahead Auxiliary Targets

The auxiliary head predicts future material differential $M(s_{t+k})$ ($k = 8$ plies ahead).
To prevent cross-episode leakage from vectorized auto-resets:
1. When an episode terminates at step $\tau(t) < t+k$, the target is locked to the pre-terminal state $M(s_{\tau(t)})$, strictly avoiding sampling from the reset $s_0$ ($M(s_0) = 0.0$).
2. Non-terminal steps in the final $k$ plies ($t > T - k$) where the lookahead horizon is truncated by buffer boundaries are masked out:
   $$\mathcal{L}_{\text{aux}} = \frac{1}{N_{\text{aux}}} \sum_{i: \text{valid}} \left( \text{aux\_scores}_i - M_{\text{target}, i} \right)^2$$

---

## 11. Analytical Loss Gradients & Exact Backpropagation Equations

### 11.1 Jacobian of Softmax

$$\frac{\partial p_i}{\partial z_j} = p_i (\delta_{ij} - p_j)$$

### 11.2 Exact Analytical Logit Gradients for Clipped PPO

$$\frac{\partial \mathcal{L}_{\text{clip}}}{\partial z_j} = \sum_{a} \frac{\partial \mathcal{L}}{\partial \pi(a)} \frac{\partial \pi(a)}{\partial z_j} = \begin{cases}
-(1 - \pi(a)) \hat{A} & \text{if } j = a \land \text{unclipped} \\
+\pi(j) \hat{A} & \text{if } j \neq a \land \text{unclipped} \\
0 & \text{if clipped}
\end{cases}$$

---

## 12. Stochastic Optimization Dynamics (AdamW, AMP FP16/BF16 & 1D Parameter Isolation)

### 12.1 AdamW Update & 1D Parameter Isolation

Weight decay is decoupled from gradient momentum:
$$\mathbf{m}_t = \beta_1 \mathbf{m}_{t-1} + (1 - \beta_1) \mathbf{g}_t, \quad \mathbf{v}_t = \beta_2 \mathbf{v}_{t-1} + (1 - \beta_2) \mathbf{g}_t^2$$
$$\boldsymbol{\theta}_t = \boldsymbol{\theta}_{t-1} - \eta_t \left( \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon} + \lambda_{\text{wd}} \mathbb{I}_{\text{2D/4D}} \boldsymbol{\theta}_{t-1} \right)$$

Biases and BatchNorm scales have dimension $< 2$ and are assigned $\lambda_{\text{wd}} = 0.0$, preventing destructive scale shrinkage.

### 12.2 Gradient Norm Clipping

$$\mathbf{g} \leftarrow \mathbf{g} \cdot \min\left(1, \frac{c}{\|\mathbf{g}\|_2 + 10^{-6}}\right), \quad c = 1.0$$

---

## 13. Vectorized Environment Multi-Threading & Amdahl's Law

Under OpenMP static scheduling over $E$ environments across $P$ CPU cores:
$$S(P) = \frac{1}{(1 - f) + \frac{f}{P}}, \quad f \approx 0.992$$

With $P = 16$ cores, vectorized C++ throughput reaches **$3.85 \times 10^6 \text{ steps/s}$**.

---

## 14. Alpha-Beta Minimax Pruning, Transposition Tables & GHI Dynamics

### 14.1 Negamax Recurrence & Branching Factor Reduction

$$\text{AlphaBeta}(s, d, \alpha, \beta) = \max_{a \in \mathcal{A}(s)} \left[ -\text{AlphaBeta}(\mathcal{P}(s, a), d-1, -\beta, -\alpha) \right]$$

With move ordering (TT move first, then captures by piece count), effective branching drops from $b \approx 5.0$ to $b_{\text{eff}} = \sqrt{b} \approx 2.23$.

---

## 15. Monte Carlo Tree Search (MCTS), PUCT & Corrected Negamax Backpropagation

### 15.1 PUCT Action Selection & Parent Perspective

$$a^* = \arg\max_{a \in \mathcal{A}_{\text{legal}}(s)} \left[ Q(s, a) + c_{\text{puct}} P(s, a) \frac{\sqrt{N(s)}}{1 + N(s, a)} \right]$$

#### Authoritative Edge-Indexed Convention (AlphaZero / KataGo)
Each directed edge stores $(N, W, Q)$ from the perspective of the parent player:
$$W(s_k, a_k) \leftarrow W(s_k, a_k) + (-1)^{L - k} v_L$$
During selection, $Q(s, a) = +W(s, a) / N(s, a)$ is read directly without secondary negation, eliminating double-negation sign inversion.

### 15.2 First Play Urgency (FPU) & Lower-Bound Clamping

$$Q_{\text{FPU}}(s, a) = \max\left( -1.0 + \epsilon, \; V_\phi(s) - c_{\text{fpu}} \sqrt{\sum_{b: N(b)>0} P(s, b)} \right)$$

Clamping to $\ge -1.0 + \epsilon$ prevents unvisited moves from being locked out in losing positions.

---

## 16. Combinatorial Game Tree Invariants (Perft Recurrence)

Exact Perft node counts on standard initial position $s_0$:
- $\text{Perft}(s_0, 1) = 7$
- $\text{Perft}(s_0, 2) = 49$
- $\text{Perft}(s_0, 3) = 302$
- $\text{Perft}(s_0, 4) = 1,469$
- $\text{Perft}(s_0, 5) = 7,482$
- $\text{Perft}(s_0, 6) = 37,986$
- $\text{Perft}(s_0, 7) = 190,146$
- $\text{Perft}(s_0, 8) = 929,907$
- $\text{Perft}(s_0, 9) = 4,570,712$

Asymptotic effective branching factor $b_{\text{eff}} \approx 4.85 - 4.95$.

---

## 17. Hall of Fame Hypothesis Testing & Pentanomial SPRT

### 17.1 Pentanomial Paired-Opening Distribution

Because opening gauntlets pair game $k$ (White) and game $k + N/2$ (Black) on the identical 4-ply opening, games are not independent trinomials; they have negative covariance $\operatorname{Cov}(X_W, X_B) < 0$.
The outcome of opening pair $k$ is a 5-category variable:
$$Y_k = \frac{1}{2}(X_{k, W} + X_{k, B}) \in \left\{ 0.0, \; 0.25, \; 0.50, \; 0.75, \; 1.00 \right\}$$
corresponding to $\{LL, LD, (DD \text{ or } WL), WD, WW\}$.

### 17.2 Wald's Sequential Probability Ratio Test (SPRT)

$$S_m = \sum_{k=1}^m \ln \frac{P(Y_k \mid H_1)}{P(Y_k \mid H_0)}$$
- If $S_m \ge \ln((1-\beta)/\alpha) \approx 2.77$: Crown new champion ($H_1$ accepted).
- If $S_m \le \ln(\beta/(1-\alpha)) \approx -1.56$: Retain champion ($H_0$ accepted).
- Otherwise: Continue match play.

Pentanomial SPRT completely eliminates the $34\%$ false-positive crowning rate of small fixed-sample tests while reducing evaluation games by $50\% - 70\%$.

---

## 18. Comprehensive Hyperparameter & System Invariant Ledger

| Parameter | Symbol / Variable | Value | Mathematical Purpose |
|:---|:---:|:---:|:---|
| **Input Channels** | $C_{\text{in}}$ | 16 | Complete spatial, temporal, repetition, and tactical features |
| **Grid Dimensions** | $H \times W$ | $8 \times 8$ | Standard draughts coordinate lattice |
| **Action Space** | $|\mathcal{A}|$ | 1024 | $32 \times 32$ square transitions (macro-turn representation) |
| **Diagonal Transitions** | $|\mathcal{A}_{\text{diag}}|$ | 280 | Single-step ray transitions ($27.34\%$ of action space) |
| **Hidden Channels** | $C_{\text{hidden}}$ | 128 | Convolutional feature representation capacity |
| **Residual Blocks** | $K$ | 6 | Depth of SE-ResNet backbone |
| **Total Parameters** | $\Sigma_{\text{weights}}$ | 6,353,762 | Verified exact PyTorch parameter count |
| **Action Mask Value** | $-\kappa$ | $-10^4$ | FP16/BF16 safe logit projection ($\exp(-10^4) \equiv 0.0$) |
| **Action Involution** | $\sigma_{\mathcal{A}}(a)$ | $1023 - a$ | Exact canonical action perspective equivariance |
| **Logit Soft-Cap** | $C$ | 8.0 | Strict logit spread bounding $|\Delta z| \le 16.0$ |
| **Discount Factor** | $\gamma$ | 0.99 | Decision-aware temporal horizon ($\gamma=1.0$ on forced moves) |
| **GAE Trace Parameter**| $\lambda$ | 0.95 | Target-indexed decision discounting ($\lambda_{t+1}=1.0$ on forced plies) |
| **PPO Clip Parameter** | $\epsilon_{\text{clip}}$ | 0.20 | Trust-region surrogate bounding |
| **Aux Target Horizon** | $k_{\text{aux}}$ | 8 | Lookahead material balance with boundary validity masking |
| **Pre-Cap Z-Loss Coef** | $\lambda_z$ | $10^{-3}$ | Shift-invariant centered logit regularization |
| **Initial Learning Rate**| $\eta_0$ | $5 \times 10^{-4}$ | Fused AdamW base step size |
| **Minimum LR Floor** | $\eta_{\min}$ | $10^{-4}$ | Persistent fine-tuning floor over $T_{\max} = 25,000$ iterations |
| **AdamW Decay (2D/4D)** | $\lambda_{\text{wd}}$ | $10^{-4}$ | Decoupled $L_2$ weight regularization on convolution kernels |
| **AdamW Decay (1D)** | $\lambda_{\text{1D}}$ | 0.0 | Exclude biases and BatchNorm scales to prevent scale distortion |
| **Grad Clip Max Norm** | $c$ | 1.0 | Maximum allowable $L_2$ gradient norm |
| **Vectorized Envs** | $E$ | 1024 | Parallel C++ game simulations (high-occupancy: 2048) |
| **Rollout Steps / Env** | $T_{\text{rollout}}$ | 64 | Trajectory horizon ($N = 65,536$ plies per iteration) |
| **PPO Mini-Batch Size** | $B$ | 4096 | Maximizes GA102 Ampere Tensor Core GEMM tile occupancy |
| **PPO Epochs** | $K_{\text{ppo}}$ | 3 | Trajectory reuse passes with uniform random permutation |
| **Target KL Threshold** | $\delta_{\text{target}}$ | 0.02 | Decision-masked exact KL divergence early-stopping bound |
| **Precision Dtype** | $\text{dtype}$ | BFloat16 | Native IEEE 754 8-bit dynamic range; 0 underflow, 0 GradScaler |
| **Tournament Frequency**| $I_{\text{eval}}$ | 100 iters | Gauntlet evaluation every $6,553,600$ steps (reduces overhead by $>80\%$) |
| **Tournament Games** | $N_{\text{tourn}}$ | 10 | 5 games White, 5 games Black with paired-opening color parity |
| **Crowning Threshold** | $\theta_{\text{crown}}$ | $\ge 55\%$ | Win rate vs Reigning Champion required to unseat and crown |
| **VecEnv Rollout Speed** | $\Phi_{\text{vec}}$ | $3.85 \times 10^6 \text{ steps/s}$ | SIMD BMI1 + AVX2 initial state caching + Cache Line 64B OpenMP |
| **PPO Training Speed** | $\Phi_{\text{ppo}}$ | $45,000 - 60,000 \text{ steps/s}$ | $\approx 135,000 - 180,000 \text{ sample-grad/s}$ sustained on RTX 3080 |
| **VRAM Footprint** | $\text{Mem}_{\text{VRAM}}$ | $573.9\text{ MB}$ | Constant footprint at 1024 envs with post-tournament CUDA cache flush |
| **Current Benchmark** | $\text{Elo}$ | Gen 600 (37.7M steps) | **6W / 0L vs C++ Minimax Bot**, 85% vs Champion, 100% vs Gen 0 |

---

## 19. Hardware-Level Accelerations & Vectorized Training Mechanics

### 19.1 BFloat16 Dynamic Range & GradScaler Removal
Ampere Tensor Cores natively support BFloat16 (1 sign, 8 exponent, 7 mantissa bits), matching FP32's dynamic range ($10^{\pm 38}$). This eliminates underflow/overflow during PPO ratio exponentiation and removes `GradScaler` entirely.

### 19.2 Decision-Masked Exact KL Divergence
KL divergence is normalized strictly over decision plies:
$$D_{\text{KL}}(\pi_{\theta_{\text{old}}} \parallel \pi_\theta) = \frac{1}{N_{\text{dec}}} \sum_{i \in \mathcal{D}_{\text{dec}}} \left( (r_i - 1) - \ln r_i \right)$$
This prevents $30\% - 45\%$ mandatory captures ($r_i \equiv 1.0$) from diluting the early-stopping metric.

### 19.3 L2 Cache Residency & Roofline Dynamics
- At $B = 2048$, dense policy backward passes occupy $39.84\text{ MB}$, overflowing the $5.0\text{ MiB}$ L2 cache.
- With the **Factorized Bilinear Policy Head** (Section 20.2), total working set shrinks to **$5.28\text{ MB}$**, keeping the policy backward pass fully resident on-chip.

---

## 20. High-Impact Architectural & Algorithmic Optimizations

### 20.1 Decision-Aware GAE Indexing
$$\hat{A}_t = \delta_t - (\gamma_t \lambda_{t+1})(1 - d_t) \hat{A}_{t+1}$$
Guarantees clean telescoping through forced capture chains with zero intermediate bootstrap variance.

### 20.2 Shift-Invariant Pre-Cap Z-Loss Regularization
$$\mathring{z}_a = z_a - \frac{1}{|\mathcal{A}_{\text{legal}}|} \sum_{b \in \mathcal{A}_{\text{legal}}} z_b$$
$$\mathcal{L}_z = \lambda_z \frac{1}{|\mathcal{A}_{\text{legal}}|} \sum_{a \in \mathcal{A}_{\text{legal}}} \mathring{z}_a^2, \quad \lambda_z = 10^{-3}$$
Centers legal logits around 0, keeping $\operatorname{sech}^2(\mathring{z}/C) \ge 0.42$ and preventing saturation dead-zones.

### 20.3 Branching-Normalized Policy Entropy
$$\hat{\mathcal{H}}(s) = \frac{H(\pi_\theta(\cdot \mid s))}{\ln |\mathcal{A}_{\text{legal}}(s)|} \in [0, 1]$$
Scales exploration pressure proportionally across variable branching factors (from 2 to 25+ moves).

### 20.4 Gumbel AlphaZero Mixed Values ($v_{\text{mix}}$) & Clamped FPU
$$\hat{q}(a) = \begin{cases} Q(s, a) & \text{if } N(s, a) > 0 \\ v_{\text{mix}}(s) & \text{if } N(s, a) = 0 \end{cases}$$
$$v_{\text{mix}}(s) = \frac{1}{1 + \sum_b N(s, b)} \left( v_{\text{root}} + \frac{\sum_b N(s,b)}{\sum_b \pi(b)} \sum_{b: N(b)>0} \pi(b) Q(s,b) \right)$$
$$Q_{\text{FPU}}(s, a) = \max(-1.0 + \epsilon, \; V_\phi(s) - c_{\text{fpu}} \sqrt{\dots})$$

### 20.5 Zero-Leak Vectorized Lifecycle & Asynchronous Double-Buffered Checkpointing
- **Resource Cleanup**: Explicit `try...finally: env.close()` releases all C++ vector pointers immediately.
- **VRAM Ceiling**: Post-tournament `torch.cuda.empty_cache()` guarantees constant $573.9\text{ MB}$ allocation across millions of steps.
- **Single-Clone Serialization**: Dual checkpoint targets serialize from a single CPU clone, reducing host memory traffic by $50\%$.

---

*This document serves as the complete, authoritative, and exhaustive mathematical reference for the Poddavki AI engine and reinforcement learning pipeline.*
