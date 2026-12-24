---
title: "Token-Dedup MoE All-to-All & Co-Activation Expert Placement"
authors: "Pretraining Infra Survey (Source: Primus PR #1367)"
affiliations: "AMD ROCm Primus · Megatron-Core · MI300X"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/AMD-AGI/Primus/pull/1367"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P2 unnoticed fact (+ P5 root-cause detective: dual blindness to rank co-location in MoE All-to-All)
mcguffin: "co-located rank deduplication"
villain: rank-blind dispatch duplication plus arbitrary contiguous expert-to-rank placement
bar: preserve exact dropless top-k routing math and global-id torch_dist checkpoint compatibility
pain: 8.00 All-to-All rows/token and 3509 ms/step (30% of 11375 ms step) on Qwen3-30B-A3B (8xMI300X)
suitors: token dropping / forced balancing (dies: alters routing math), dedup alone with contiguous placement (dies: plateaus at 5.34 rows/token because co-selected experts span ranks)
dark: reordering weights per rank breaks checkpoints and EP resharding, while keeping contiguous order caps dedup at 5.34 rows/token
turn: captured Qwen3-30B-A3B routes show strong co-activation structure; KL partition + dedup cuts A2A rows 8.00 -> 5.34 -> 4.50 (-44%) while keeping loss identical to ~1e-5 (measured in PR #1367)
tags: ❶ Deduplicate wire rows per (token, EP rank)  ❷ KL-partition captured co-activation graphs  ❸ Decouple slot-space dispatch from global-id checkpoints
release: 4.50 A2A rows/token (-44%), 2322 ms A2A/step (-34%), 10695 ms step (-6.0%) on Qwen3-30B-A3B (8xMI300X)
url: https://github.com/AMD-AGI/Primus/pull/1367
-->

# MoE All-to-All traffic scales with top-K expert fan-out
%% beat: hook
![MoE All-to-All: top-K router -> dispatch A2A -> expert GEMMs -> combine A2A](figures/d2_01_hook_a2a.png){right 55%}
- Top-K routing sends each token to K experts
- Stock `MoEAlltoAllTokenDispatcher` sends K rows/token
- Communication hits **30%** of Qwen3-30B-A3B step time

# Stock All-to-All ships 8.00 wire rows per token at top-8
%% beat: stakes
%% big: 30%
%% sub: of step time (3509 ms / 11375 ms) spent in All-to-All on Qwen3-30B-A3B (8xMI300X)
%% source: AMD Primus PR #1367 (Qwen3-30B-A3B, 48L, 128 experts, top-8, TP1 EP8, BF16)

# Running example: 4 tokens, top-3 routing across 4 EP ranks
%% beat: background
![Toy: T0-T3 top-3 routes over E0-E7 contiguously placed on R0-R3](figures/d2_02_bg_toy.png){full}
<!-- notes: 这是全篇沿用的运行示例：4 个 token T0 到 T3，从 8 个专家 E0 到 E7 中做 top-3 路由，专家按连续编号均匀分布在 4 个 EP rank R0 到 R3 上。可以看到 T0 同时选中了 R0 上的 E0 和 E1，而 T0 和 T1 都同时选中了跨 rank 的 E0 与 E4。后续所有改进都在这 4 个 token 上展开。 -->

# Stock All-to-All copies the same token vector per expert slot
%% beat: background
![Stock All-to-All sends T0 twice to R0 for E0 and E1](figures/d2_03_bg_stock_a2a.png){right 55%}
- `T0` selects `E0` and `E1` (both on `R0`)
- Stock dispatch sends **two** `[1, H]` rows to `R0`
- Combine sends **two** rows back to `T0`
<!-- notes: 看默认 All-to-All 分发器如何处理 T0。因为 T0 选中的 E0 和 E1 都住在同一个节点 R0 上，但分发器只按全局专家索引拆分，结果把完全相同的 H 维隐藏状态向量复制成两份发往 R0，反向和 combine 阶段也要各自传输两次，平白浪费了一倍的互联带宽。 -->

# Token dropping and forced balancing distort model routing
%% beat: suitor
![Suitor 1: capping per-rank tokens or forcing balance alters top-k routing](figures/d2_04_suitor_drop.png){right 55%}
- Capacity caps drop overflowed tokens
- Forced load balancing changes expert scores
- !!Violates exact top-k math!! and still duplicates hits
<!-- notes: 第一个已有做法是通过容量因子丢弃超额 token 或强制均衡路由，强行限制每个 rank 接收的负荷。但这样做直接改变了模型的前向数学语义，牺牲收敛质量；而且在剩下的合法路由里，只要同 rank 多命中依然存在，重复发送隐藏向量的现象还是没有消除。 -->

# Token dedup alone plateaus when co-selected experts sit apart
%% beat: suitor
![Suitor 2: dedup sends 1 row per (token, rank) but E0 and E4 sit on R0 and R2](figures/d2_05_suitor_dedup_only.png){right 55%}
- `moe_token_dedup` cuts `T0` from 3 to 2 rows (`R0`, `R2`)
- `T1` (`E0, E2, E4`) still sends **3 rows** (`R0, R1, R2`)
- On Qwen3-30B-A3B, dedup stalls at `5.34 rows/token`
<!-- notes: 第二个已有方案是单独开启 token 去重：每个 (token, 目标 EP rank) 只传一行。在玩具例子上，T0 从 3 行降到 2 行；但 T1 选了 E0、E2 和 E4，它们分别住在 R0、R1、R2 上，所以去重后仍要发 3 行。在 Qwen3-30B-A3B 实测中，单独去重只把每 token 行数压到 5.34 行就停滞了。 -->

# Villain: rank-blind dispatch and arbitrary contiguous expert IDs
%% beat: villain
![Villain: dispatcher ignores shared rank and contiguous ID order splits co-active pairs](figures/d2_06_villain.png){full}
> Neither RCCL nor router math is broken: ==rank-blind dispatch & placement== split co-active pairs
<!-- notes: 结构性根因有两点叠加：第一，分发器只认专家编号不认目标 rank，把同一张卡的多个命中当成独立通信；第二，训练框架默认按 0 到 E-1 的连续编号把专家切给各张卡，把模型学出的强共激活专家对（例如 E0 和 E4）拆散在不同 rank 上，导致去重无从下手。 -->

# Reordering breaks checkpoints; fixed IDs cap dedup at 5.34 rows
%% beat: dark
![Dark moment: (a) permuting weights breaks checkpoints/EP (b) fixed IDs cap dedup](figures/d2_07_dark_dilemma.png){full}
<!-- notes: 这造成了直接的工程两难。看左图面板 a，如果把权重和路由 ID 按放置顺序永久重排，局部同址变多了，但跨 EP 并行度恢复或加载旧 checkpoint 时权重全乱套。看右图面板 b，如果死守连续编号，checkpoint 兼容了，可跨卡共激活专家对依然分离，去重效果被锁死在 5.34 行。 -->

# Measured fact: co-activation placement cuts wire rows 8.00 → 4.50
%% beat: observation
![Qwen3-30B-A3B 8xMI300X: wire rows drop 8.00 -> 5.34 -> 4.50 and A2A time -34%](figures/d2_chart_a2a_rows.png){right 55%}
- Real Qwen3 routes show strong layerwise co-selection
- Dedup alone: `8.00 → 5.34` rows (`-33%`), `2409 ms`
- Dedup + KL placement: `4.50` rows (`-44%`), `2322 ms` (`-34%`)
<!-- notes: 这是 PR #1367 在 8 张 MI300X 上对 Qwen3-30B-A3B 的实测数据。左侧柱状图显示，真实路由存在显著的层内专家共激活结构：开启去重后每 token 通信行数从 8.00 降到 5.34，叠加基于共激活矩阵的离线放置后进一步降到 4.50（总降幅 44%），右侧对应的 All-to-All 通信耗时同步下降了 34%。 -->

# Insight: co-locate co-active experts, deduplicate per rank, key by global ID
%% beat: insight
![Before: stock 3 rows/token vs Ours: swap E1<->E4 + dedup -> 2 rows/token](figures/d2_08_insight.png){full}
> ==Co-located rank deduplication== keeps `torch_dist` checkpoints portable via slot-space mapping
<!-- notes: 核心洞察把去重与放置拧成一股绳：先统计各层路由的共激活矩阵并做图划分，把常一起被选中的专家（如图中把 E4 换到 R0 与 E0 做邻居）放到同一 EP rank；运行时把全局 ID 映到连续 slot 空间再按 (token, rank) 去重，同时保留全局专家 ID 作为分布式 checkpoint 的键。 -->

# Three challenges to realize co-located rank deduplication
%% beat: challenges
- ❶ Cut wire rows in dispatch & combine without extra metadata A2A → ==Triton Dedup Wire==
- ❷ Pack co-selected experts onto shared ranks (and nodes) → ==KL Co-Activation Partition==
- ❸ Keep Megatron `torch_dist` checkpoints portable across placements → ==Slot/Global Decoupling==

# Offline KL placement + online Triton dedup architecture in Primus
%% beat: overview
![Overview: CMOE_CAPTURE -> build_expert_placement.py (2) -> placement.json (3) -> Dedup Dispatcher (1)](figures/d2_09_overview.png){full}
<!-- notes: 这是 Primus 中的完整双阶段系统总览。上方离线阶段先用 CMOE_CAPTURE=1 采集若干步路由分片，运行 build_expert_placement.py 做 KL 图划分（挑战 2）生成 placement.json。下方在线训练阶段由 PrimusDedupAlltoAllTokenDispatcher 在前向和反向中执行对齐打包、去重 All-to-All、本地展开及去重归约（挑战 1），并与全局 checkpoint 补丁（挑战 3）无缝衔接。 -->

# ❶ Stock dispatch & combine send duplicate rows per rank hit
%% beat: quest
![Quest 1 problem: T0 sends two H-dim rows to R0 in dispatch and receives two back in combine](figures/d2_10_q1_problem.png){full}
<!-- notes: 回到运行示例细看挑战一。当 T0 同时命中 R0 的 E0 和 E1 时，通信冗余在正向和反向对称发生：dispatch 阶段把相同的 H 维激活向量发往 R0 两次；专家计算完成后，combine 阶段又把两个专家输出分别通过 All-to-All 传回 T0 所在卡再求和。 -->

# ❶ Strawman: dropping rows without inline metadata stalls RCCL
%% beat: strawman
![Strawman: dropping duplicate rows leaves receiver blind and unaligned 16,392B rows stall RCCL](figures/d2_11_q1_straw.png){full}
<!-- notes: 朴素去重方案有两个暗礁。第一，如果只发一行隐藏向量而不带路由元数据，接收端 R0 就不知道该送给 E0、E1 还是两者都要，而额外开一次元数据 All-to-All 又会增加同步延迟。第二，如果在 hidden=8192、topk=2 的 BF16 行尾直接拼接索引和权重，16,392 字节的非 16 字节对齐载荷会严重拖慢 RCCL 集合通信。 -->

# ❶ Triton pack, 16B-aligned wire, local expand & combine reduce
%% beat: mechanism
![Dedup step 1: Triton _pack_token_dedup with 16B-aligned inline metadata](figures/d2_12_q1_mech_s1.png){full}
--
![Dedup step 2: single All-to-All and local receiver expand to E0 and E1](figures/d2_12_q1_mech_s2.png){full}
--
![Dedup step 3: local reduce before combine All-to-All](figures/d2_12_q1_mech_s3.png){full}
> `dedup_payload_width` packs `[hidden | local_ids | probs]` to 16B alignment; zero extra A2A
<!-- notes: 逐步看挑战一的 Triton 去重链路。第一步，_pack_token_dedup_kernel 把每个 (token, rank) 的隐藏向量、本地专家 ID 和概率打包进同一行，并向上对齐到 16 字节边界（如 hidden=8192/topk=2 时正好利用对齐填充空间）。第二步，单次 All-to-All 送达后，接收端在本地展开复制给 E0 和 E1。第三步，combine 前先在 R0 本地把 E0 与 E1 输出求和，只回传一行，可选开启 weighted_combine 在归约核内直接乘权。 -->

# ❷ Contiguous ID blocks split strongly co-activated experts
%% beat: quest
![Quest 2 problem: captured co-activation matrix shows E0-E4 affinity split across R0 and R2](figures/d2_13_q2_problem.png){full}
<!-- notes: 看挑战二的放置问题。如果把真实训练中捕获的路由统计成对称共激活计数矩阵 C[e1, e2]，会发现像 (E0, E4) 和 (E2, E6) 这样的专家对经常被同一个 token 同时选中。但在默认的连续分块下，E0 在 R0 而 E4 在 R2，每次共选仍被迫跨 rank 通信，使得去重在 Qwen3 上止步于 5.34 行。 -->

# ❷ Capture routes with `CMOE_CAPTURE=1` and KL-partition per layer
%% beat: mechanism
![Placement step 1: capture shards and build winner-first co-activation matrix](figures/d2_14_q2_mech_s1.png){full}
--
![Placement step 2: kl_partition swaps pairs to maximize intra-rank and intra-node weight](figures/d2_14_q2_mech_s2.png){full}
> Offline CPU `kl_partition` balances `E/EP` slots per rank and supports `--nodes` hierarchy
<!-- notes: 第一步展示离线采集：设环境变量 CMOE_CAPTURE=1 后，各 rank 在指定迭代窗口导出路由分片 iter_*_mb*_rank*.pt，工具按概率降序累加出每层的共激活矩阵 C[M, E, E]。第二步运行纯 CPU 的 Kernighan-Lin 平衡划分：先将对角线置零防止自计数干扰，再用 3*E 步贪心交换不断最大化同 rank 内部边权；多机时加 --nodes 参数先划节点组再划节点内 rank，把昂贵的跨机网卡流量降到最低。 -->

# ❸ Reordering local experts breaks slot-indexed checkpoints
%% beat: quest
![Quest 3 problem: changing R0 slot 1 from E1 to E4 mismatches weights in slot-indexed checkpoints](figures/d2_15_q3_problem.png){full}
<!-- notes: 看挑战三的工程兼容性。在我们的玩具例子里，KL 划分把 R0 的 1 号本地槽位从原来的 E1 换成了 E4。如果直接按本地槽位编号保存和加载权重，重启换放置或从常规连续放置的预训练 checkpoint 续训时，原本属于 E1 的参数就会张冠李戴地加载进 E4，导致模型权重彻底错乱。 -->

# ❸ Dispatch in slot space, checkpoint in global expert-ID space
%% beat: mechanism
![Compatibility step 1: permute routing map into rank-major slot space for upstream split](figures/d2_16_q3_mech_s1.png){full}
--
![Compatibility step 2: key torch_dist checkpoints by placed global expert ID](figures/d2_16_q3_mech_s2.png){full}
> Zero edits to `third_party/Megatron-LM`; any `placement.json` loads any `torch_dist` checkpoint
<!-- notes: 挑战三通过运行时补丁解耦了两套坐标系。第一步前向分发时，PrimusAlltoAllTokenDispatcher 把路由器输出的全局专家 ID（如 E4）按 placement.json 重映射到连续 slot 空间（R0 的 1 号槽），从而直接复用 Megatron 上游的切分通信逻辑而无需改动 third_party 代码。第二步存储加载时，expert_placement_checkpoint_patches 把 TEGroupedMLP 与 SequentialMLP 的 torch_dist 专家轴重新绑定回全局专家 ID，因此任意放置方案都能无缝互载权重（仅换放置时需设 no_load_optim: true）。 -->

# Putting it together on our 4-token, 4-rank running example
%% beat: together
![Putting it together: KL placement (2,3) + Triton dedup (1) cuts 12 wire rows to 9](figures/d2_17_together.png){full}
<!-- notes: 把三项机制合到一起走一遍运行示例。4 个 token 在默认方案下需要发送 12 行通信载荷；经过机制 2 的 KL 划分把 E4 移到 R0 并由机制 3 保持全局权重映射，再经机制 1 在发送端按 (token, rank) 对齐打包去重、接收端本地展开与归约后，总通信行数降至 9 行，且前反向数学计算与全局路由结果完全不变。 -->

# Evaluation: Qwen3-30B-A3B pretraining on 8×MI300X
%% beat: setup
- **Setup**: 8×MI300X, `rocm/primus:v26.8`, MCore v0.19.2
- **Model**: Qwen3-30B-A3B (48L, 128 exp, top-8, EP8, seq 4096)
- **Run**: 2000-iter ckpt; 3×30 iters (mean 11–30)
- **Q1** A2A volume · **Q2** Step time · **Q3** Loss parity

# Cut A2A rows by 44% and step time by 6.0% on Qwen3-30B-A3B
%% beat: result
![Qwen3-30B-A3B mean step time: 11375 -> 10767 (-5.3%) -> 10695 ms (-6.0%)](figures/d2_chart_steptime.png){right 60%}
- ❶ Dedup: `11375 → 10767 ms` (**-5.3%**)
- ❶+❷+❸ Dedup+KL: `10695 ± 6 ms` (**-6.0%**)
- Wire rows: `8.00 → 5.34 → 4.50` (**-44%**)
> Exact top-k parity: loss matches baseline to `~1e-5`

# Breakdown: ❶ cuts A2A to 21%, ❷+❸ cut rows to 4.50
%% beat: breakdown
![Step time breakdown: A2A drops 3509 -> 2409 -> 2322 ms](figures/d2_chart_breakdown.png){right 60%}
- ❶ Dedup cuts A2A `3509 → 2409 ms` (`-31%`)
- ❷+❸ KL cuts rows `5.34 → 4.50` (`2322 ms`, `-34%`)
- Variance drops `±61 / ±56 ms → ±6 ms`
> ROCm MCore base: `8.0 → 5.3 → 4.5` rows, `-4.9% to -5.9%` step

# Exact convergence (~1e-5); scope & multi-node boundaries
%% beat: overhead
![Scope and constraints: 41 GPU + 34 CPU tests, dropless alltoall ETP=1, no_load_optim caveat](figures/d2_18_overhead_limits.png){right 55%}
- `41` GPU + `34` CPU tests pass; loss `~1e-5`
- Needs `alltoall`, dropless, `ETP=1`, no CUDA graphs
- New placement requires `no_load_optim: true`
- **Not measured**: multi-node (`--nodes > 1`) RDMA

# Summary
%% beat: summary
- Stock MoE All-to-All sent **8.00 rows/token** (`30%` of Qwen3-30B-A3B step time on 8×MI300X)
- ==Co-located rank deduplication==: ❶ Triton 16B-aligned dedup, ❷ offline KL placement, ❸ global-id ckpts
- Result: **-44% A2A rows** (`8.00 → 4.50`), **-34% A2A time**, **-6.0% step time** (`11375 → 10695 ms`)
- `github.com/AMD-AGI/Primus/pull/1367` · Thanks! Questions?
%% qr: https://github.com/AMD-AGI/Primus/pull/1367
