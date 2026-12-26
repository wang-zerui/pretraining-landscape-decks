---
title: "Cached GEMM-Swizzled Scales for Primary MXFP8/NVFP4 Weights"
authors: "Pretraining Infra Survey (Source: TransformerEngine PR #3831)"
affiliations: "NVIDIA TransformerEngine · Blackwell MXFP8 & NVFP4"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/TransformerEngine/pull/3831"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P2 unnoticed fact (+ P5 scale-layout split without primary-weight workspace caching)
mcguffin: "detached swizzle workspace with device-side noop refresh"
villain: uncached scale-layout split (primary weights keep compact scales, so forward and dgrad GEMMs re-swizzle static scales on every microbatch, while CUDA graphs freeze host flags)
bar: preserve compact primary scales for optimizer/comm/checkpointing AND support CUDA graph replay without requantizing weights
pain: up to 117.6 us (2.19%) in 8-expert MXFP8 GroupedTensor and 3.34% in NVFP4 Linear wasted per 4-microbatch interval
suitors: mutate primary scales in place (dies: breaks optimizer, dequant, checkpoint), re-swizzle per GEMM (dies: repeats identical work on mb1..mb3, up to 117.6 us), host-branched weight cache (dies: CUDA graph ignores Python is_first_microbatch)
dark: keeping primary compact forces per-GEMM swizzle; overwriting breaks optimizer/checkpoint; host caching breaks CUDA graphs
turn: weight values and compact scales stay constant across all microbatches inside a step, and skip_fp8_weight_update_tensor already exists as a device-side flag (measured: -2.19% / -117.6 us on MXFP8 GroupedTensor, -3.34% on NVFP4 Linear)
tags: ❶ Detach payload into scale workspaces  ❷ Refresh out buffers via device noop flag  ❸ Guard FSDP, compiled ops, and scale ownership
release: -3.34% NVFP4 Linear (graph), -2.33% NVFP4 GroupedLinear (graph), -2.19% (-117.6 us) MXFP8 single GroupedTensor (eager) over 4-microbatch intervals
url: https://github.com/NVIDIA/TransformerEngine/pull/3831
-->

# Primary MXFP8/NVFP4 weights eliminate per-step weight casts
%% beat: hook
![Primary quantized training step: quantized_model_init weights run 4 microbatches then optimizer update](figures/d1_01_hook.png){right 55%}
- `quantized_model_init` stores weights in MXFP8 or NVFP4
- Avoids BF16-to-FP8 weight casts across microbatches
- Runs `Linear`, `LayerNormMLP`, and `GroupedLinear`

# Up to 117.6 us wasted re-swizzling static scales per 4 microbatches
%% beat: stakes
%% big: 117.6 us
%% sub: wasted per 4-microbatch MXFP8 interval (-3.34% NVFP4 Linear, -2.19% GroupedTensor)
%% source: NVIDIA/TransformerEngine PR #3831 (head 19fc185ec5 vs base 42e2b392c7)

# Primary weights stay compact while Blackwell GEMMs need swizzled scales
%% beat: background
![Primary compact row-major scales vs Blackwell 128x4 GEMM-swizzled scale layout](figures/d1_02_bg_scales.png){full}
> Optimizer, FSDP comm, and checkpoints require compact scales; Tensor Cores require swizzled scales
<!-- notes: 这是 TransformerEngine 中量化主权重面临的布局分裂。左侧是通过 quantized_model_init 创建的主权重，它的量化数据保持不变，但缩放因子必须维持紧凑的行主序布局，供优化器更新、通信、反量化和检查点保存使用。右侧是 Blackwell Tensor Core GEMM 所需的交错 128x4 排布缩放因子。因此每次执行前向和输入梯度反传前，都必须完成一次紧凑到交错的 swizzle 转换。 -->

# Three primary quantized weights carry the running example
%% beat: background
![Running example: W_lin (8192x8192 MXFP8), W_grp (8-expert GroupedLinear), W_nv4 (CUDA Graph NVFP4)](figures/d1_03_toy_weights.png){full}
<!-- notes: 本讲全程沿用来自 PR #3831 基准测试的三个具体主权重张量。左侧 W_lin 是 8192x8192 的 MXFP8 线性层主权重，在 4 个微批次中只有 mb0 的 is_first_microbatch 为 True。中间 W_grp 是 8 专家 GroupedLinear 权重，覆盖按专家切分与单个 GroupedTensor 打包路径。右侧 W_nv4 是启用 CUDA Graph 的 7168x4096 2D NVFP4 权重，依靠设备端标志控制刷新。 -->

# Suitor 1: Swizzling primary weights in-place breaks optimizer and ckpt
%% beat: suitor
![Mutating primary scales in-place breaks optimizer updates, dequantization, and checkpoints](figures/d1_04_suitor_inplace.png){right 55%}
- Overwrites compact `scale_inv` on primary tensor
- Breaks optimizer updates, dequant, and checkpoints
- Violates primary weight layout ownership
<!-- notes: 第一个直观想法是把主权重的缩放因子直接原地重排成 GEMM 交错格式。但图中红色分支表明这会立刻破坏所有下游消费者：优化器步进、张量反量化以及检查点导出都假定主权重维持紧凑的行主序缩放因子。一旦原地覆盖，训练状态与权重持久化的契约就会被打破，因此主权重自身的布局绝对不能直接修改。 -->

# Suitor 2: Uncached GEMM swizzle repeats identical work across microbatches
%% beat: suitor
![Uncached per-GEMM swizzle repeats identical scale conversion on mb1, mb2, and mb3](figures/d1_05_suitor_gemm.png){right 55%}
- `quantize_weight` returns `(tensor, None)` for `QuantizedTensor`
- Re-swizzles `W_lin` and `W_grp` on `mb1..mb3`
- Wastes up to `117.6 us` per 4-microbatch interval
<!-- notes: 第二个方案是维持现状，让算子在每次 GEMM 前现算 swizzle。可以看到在原有实现中，quantize_weight 遇到已量化的主权重就直接返回原始张量和 None，完全没有复用工作区。这就导致虽然 mb0 到 mb3 期间权重数值和紧凑缩放因子纹丝不动，但 mb1、mb2、mb3 的前向与反传 GEMM 仍重复执行完全相同的布局重排，8 专家场景下白白浪费高达 117.6 微秒。 -->

# Suitor 3: Host-branched caching fails under CUDA graph replay
%% beat: suitor
![Host-branched cache in CUDA graph ignores Python is_first_microbatch flag during replay](figures/d1_06_suitor_graph.png){right 55%}
- Graph capture freezes Python `if is_first_microbatch:`
- Replay `mb1..mb3` ignores host flag updates
- New tensor allocations break captured pointer addresses
<!-- notes: 第三个方案是套用普通 BF16 权重的宿主分支缓存逻辑。但看 W_nv4 的情况：在 CUDA Graph 捕获阶段，Python 侧的 is_first_microbatch 条件已经被录死成静态指令流，重放 mb1 到 mb3 时宿主分支根本不会重新求值。如果每次分配新缓冲区会破坏图内固定显存指针，不重新刷新又会让权重更新后的微批次读到过期缩放因子。 -->

# Villain: Scale-layout split without primary-weight workspace caching
%% beat: villain
![Villain: quantize_weight bypasses caching for QuantizedTensor, forcing 4x swizzle across microbatches](figures/d1_07_villain.png){full}
> Neither GEMM speed nor quantization fails: ==uncached layout conversion== repeats static work
<!-- notes: 真正的结构性根因，是缩放因子布局分裂与主权重工作区缺失的叠加。主权重为了服务优化器和检查点必须保留紧凑缩放因子，这本身合理；但原有 quantize_weight 路径把“已量化权重”等同于“无需工作区”，直接跳过缓存。结果同一组静态缩放因子在四微批次窗口内被反复重排，将紧凑布局与计算布局之间的转换成本放大了四倍。 -->

# Compact scales vs zero re-swizzle vs CUDA graphs seems impossible
%% beat: dark
![Dark moment: (a) keep compact scales -> re-swizzle every mb (b) overwrite or host cache -> breaks optimizer or graphs](figures/d1_08_dark.png){full}
<!-- notes: 这形成了三难困局。看左侧面板 a，若保留主权重紧凑缩放因子且不建缓存，多专家模型在每个微批次都要承受重复 swizzle 开销。看右侧面板 b，若直接原地改写或强行分配新工作区，要么破坏优化器与检查点状态，要么在 CUDA Graph 重放中因为 Python 控制流冻结和指针变动而失效。 -->

# Grouped MXFP8 intervals lose 35–118 us re-swizzling static scales
%% beat: observation
![Elapsed time saved per 4-microbatch MXFP8 interval across Linear and GroupedLinear paths](figures/d1_chart_grouped_saved.png){right 60%}
- Weight scales stay constant across `mb0..mb3`
- Single `GroupedTensor` loses `78.5–117.6 us` per 4 mbs
- Device flag `skip_fp8_weight_update` already exists
<!-- notes: 这张实测柱状图量化了消除重复 swizzle 后每 4 个微批次节省的耗时。浅蓝和深蓝分别对应 1024 与 8192 token。可以看到从单层 Linear 的 30.5 到 49.3 微秒，到 8 专家打包 GroupedTensor 的 78.5 和 117.6 微秒，问题规模随专家数与张量打包方式显著放大，而权重数值在单步内其实恒定不变，且 TE 已有设备端跳过标志。 -->

# Insight: Detach payload into scale workspaces with device noop
%% beat: insight
![Existing uncached primary path vs Ours detached workspace sharing payload with device noop refresh](figures/d1_09_insight.png){full}
> ==Detached swizzle workspace== shares weight bytes, isolates scales, and gates refresh on GPU
<!-- notes: 基于这一事实，核心洞察非常清晰。左侧旧路径直接把主权重送进每次 GEMM，导致四次重复重排。右侧新设计引入分离式缩放因子工作区：通过 detach 零拷贝共享主权重的 FP8 或 FP4 数据体，仅额外持有独立的 swizzled 缩放因子缓冲区；在微批次 0 刷新并缓存，在后续微批次复用，且在 CUDA Graph 中通过设备端 noop 标志跳过写入。 -->

# Three challenges to cache swizzled scales safely
%% beat: challenges
- ❶ Cache swizzled scales without copying quantized weights → ==Detached Workspaces==
- ❷ Toggle refresh dynamically inside captured CUDA graphs → ==Device `noop` Swizzle==
- ❸ Protect `torch.compile`, FSDP, and NVFP4 backward → ==Scope & Metadata Guards==

# TE primary-weight swizzle caching spans modules, helpers, and C++
%% beat: overview
![Overview: Module guards -> Workspace Manager -> C++ CUDA noop swizzle kernels](figures/d1_10_overview.png){full}
<!-- notes: 这是 PR #3831 的整体系统架构，由左向右串联三个模块。最左侧 ❸ 是 Python 模块层的范围与别名守卫，覆盖 Linear、LayerNormLinear、LayerNormMLP 与 GroupedLinear，负责放行合规主权重。中间 ❶ 是工作区管理器，通过两个新辅助函数创建和复用分离式工作区。最右侧 ❷ 是新增的 C++/CUDA noop 原语，支持写入外部缓冲区与设备端条件跳过。 -->

# ❶ Naive caching clones quantized payloads across every expert
%% beat: quest
![Quest 1 problem: naive caching duplicates large FP8/FP4 weight payloads across 8 experts](figures/d1_11_q1_problem.png){full}
<!-- notes: 先看挑战一的矛盾。如果套用传统缓存思路把整个主权重复制一份用于计算，对于 W_grp 这样包含 8 个 7168x4096 专家的 MoE 层，会在显存中额外驻留一份完整的量化权重副本。但实际上需要改变布局的仅仅是体积很小的缩放因子 scale_inv，量化权重数据本身在计算前完全不需要改动。 -->

# ❶ Detached workspaces alias payload and own swizzled scales
%% beat: mechanism
![Workspace build step 1: primary weight with payload and compact scales](figures/d1_12_q1_mech_s1.png){full}
--
![Workspace build step 2: detach payload into workspace with new swizzled scale buffer](figures/d1_12_q1_mech_s2.png){full}
--
![Workspace build step 3: batch 8 experts via multi_tensor_swizzle or grouped_swizzle](figures/d1_12_q1_mech_s3.png){full}
> `get_quantized_weight_workspaces` & `get_group_quantized_weight_workspace` zero-copy weight data
<!-- notes: 逐步看工作区机制的构建。第一步是原始主权重，包含量化数据和紧凑缩放因子。第二步蓝色部分展示创建工作区：调用 tensor.detach() 构造分离对象，零拷贝指向同一份 rowwise 和 columnwise 数据，仅分配新的 swizzled 缩放因子缓冲区并保留原权重不变。第三步绿色部分展示复用与批处理：W_grp 的 8 个专家通过 multi_tensor_swizzle 一次批处理刷新，且通过底层指针比对自动检测权重是否被替换。 -->

# ❷ CUDA graphs ignore host `is_first_microbatch` on replay
%% beat: quest
![Quest 2 problem: CUDA graph capture freezes host is_first_microbatch branch](figures/d1_13_q2_problem.png){full}
<!-- notes: 再看挑战二，聚焦 W_nv4 的 CUDA Graph 执行。在常规训练中，微批次 0 传入 is_first_microbatch=True，后续微批次传入 False。但在 CUDA Graph 捕获后，Python 控制流不再运行，图重放要么把 swizzle 核函数写死在每一步里，要么因为重新分配输出张量而使图内保存的显存地址失效，无法兼顾性能与正确性。 -->

# ❷ Caller-owned `out` and device `noop` control refresh on GPU
%% beat: mechanism
![Noop swizzle build step 1: pre-allocated out buffer and 1-float device noop tensor](figures/d1_14_q2_mech_s1.png){full}
--
![Noop swizzle build step 2: CUDA kernel checks swizzle_is_noop(noop) and writes out](figures/d1_14_q2_mech_s2.png){full}
--
![Noop swizzle build step 3: mb0 sets noop=0 to refresh; mb1..3 set noop=1 to early-exit](figures/d1_14_q2_mech_s3.png){full}
> `nvte_multi_tensor_swizzle_scaling_factors_noop` & `nvte_swizzle_grouped_scaling_factors_noop`
<!-- notes: 第一步准备固定地址：预分配工作区的 out 缓冲区，并复用已有的单浮点设备端标志 skip_fp8_weight_update_tensor 作为 noop 参数。第二步蓝色部分展示新 C++ 与 CUDA 接口：扩展原有 swizzle 核函数接收 out 与 noop，入口处通过 swizzle_is_noop 判断 noop[0] 是否等于 1.0f。第三步绿色部分展示动态控制：重放 mb0 时置为 0.0 完成刷新，重放 mb1 到 mb3 时置为 1.0 直接核内早退，指针与图拓扑全程零变动。 -->

# ❸ Compiled ops, FSDP, and NVFP4 backward reject blind caching
%% beat: quest
![Quest 3 problem: torch.compile custom-op aliasing, NVFP4 missing columnwise data, and split metadata mismatch](figures/d1_15_q3_problem.png){full}
<!-- notes: 第三个挑战来自复杂训练环境中的三类边界条件。第一，torch.compile 的 custom op 不允许返回与输入共享底层显存的别名工作区；第二，如果个别 NVFP4 权重未保存 columnwise 数据，反传阶段需要紧凑缩放因子来物化转置数据，不能使用 swizzled 视图；第三，GroupedTensor 切分后的子张量先前会错误依赖 quantizer 配置标志而非实际布局。 -->

# ❸ Scope guards and binding-owned flags keep state consistent
%% beat: mechanism
![Ownership build step 1: admission guards skip compiled ops, FSDP, and colwise-less NVFP4](figures/d1_16_q3_mech_s1.png){full}
--
![Ownership build step 2: swizzle bindings set _with_gemm_swizzled_scales and split inherits real state](figures/d1_16_q3_mech_s2.png){full}
> Swizzle bindings set `_with_gemm_swizzled_scales` directly; primary `optimize_for_gemm` stays untouched
<!-- notes: 第一步展示模块入口处的准入守卫：当检测到 use_compiled_op、FSDP 分布式参数标记或调试量化器时主动关闭主权重缓存，确保语义绝对安全。第二步展示布局所有权的精确归属：只有 swizzle 绑定函数本身负责把目标张量的 _with_gemm_swizzled_scales 置为 True，切分张量直接继承分组张量的真实标志，同时完全不修改主量化器的 optimize_for_gemm 状态。 -->

# Putting it together across `W_lin`, `W_grp`, and `W_nv4`
%% beat: together
![End-to-end microbatch flow across W_lin eager, W_grp 8 experts, and W_nv4 CUDA graph](figures/d1_17_together.png){full}
<!-- notes: 将三大机制合在一起观察三条路径的端到端运行。第一行 W_lin 在 mb0 创建分离工作区并完成 swizzle，mb1 到 mb3 零开销复用，优化器始终看到未动过的紧凑缩放因子。第二行 W_grp 通过多张量或分组内核一次完成 8 专家刷新与复用。第三行 W_nv4 在图中固定写入 out，依赖设备端 noop 标志在重放间自由切换刷新与跳过。 -->

# Evaluation: 4-microbatch MXFP8 and NVFP4 benchmarks
%% beat: setup
- **Comparison**: PR #3831 head `19fc185ec5` vs base `42e2b392c7` (elapsed 4-mb median, `fuse_wgrad_accumulation=False`)
- **Workloads**: MXFP8 (`Linear 8192->8192`, 8-exp `GroupedLinear 7168->4096`), NVFP4 (`Linear 7168->4096`, 2-exp `GroupedLinear`)
- **Q1** MXFP8 speedups · **Q2** NVFP4 & 1D/2D graph gains · **Q3** Memory & scope boundaries

# MXFP8 single `GroupedTensor` saves up to 2.19% (117.6 us)
%% beat: result
![MXFP8 4-microbatch time saved (%) across Linear and GroupedLinear eager vs graph modes](figures/d1_chart_mxfp8.png){right 60%}
- Single `GroupedTensor`: saves `2.19%` (`78.5 us` @ 1024 tok), `1.90%` (`117.6 us` @ 8192 tok) eager; `1.69%` / `1.21%` graph
- Per-expert `GroupedTensor`: saves `0.80–1.12%` (`38.8–55.9 us`)
- `Linear 8192->8192`: saves `1.79%` (`30.5 us`) eager @ 1024 tok

# NVFP4 CUDA graphs save 3.34% on Linear and 2.15–2.33% on MoE
%% beat: breakdown
![NVFP4 CUDA graph 4-microbatch savings across Linear 2D and GroupedLinear 1D/2D](figures/d1_chart_nvfp4.png){right 60%}
- `Linear` NVFP4 2D (256 tok, graph): `537.01 -> 519.09 us` (`-3.34%`)
- `GroupedLinear` per-expert (512 tok, graph): `-2.27%` (1D), `-2.33%` (2D)
- `GroupedLinear` single `GroupedTensor`: `-2.15%` (1D), `-2.18%` (2D)
> Device-side `noop` caching captures consistent ~2.2–3.3% NVFP4 graph gains without recapture

# Overhead & boundaries: extra scale buffers, FSDP & compiled ops excluded
%% beat: overhead
- **Memory cost**: allocates separate swizzled `scale_inv` buffer(s) per cached primary weight
- **Explicit fallbacks**: FSDP / `is_fsdp2` / `is_distributed_weight`, `torch.compile` custom-ops, and NVFP4 without columnwise data
- **Not disclosed**: isolated swizzle-kernel microbenchmark, exact HBM byte delta, end-to-end multi-node LLM step time

# Summary
%% beat: summary
- Primary MXFP8/NVFP4 weights re-swizzled static scales every microbatch (`~117.6 us` lost/4-mb)
- ==Detached swizzle workspace==: ❶ zero-copy payload alias, ❷ `out` + GPU `noop` refresh, ❸ FSDP/compiled guards
- Result: **-3.34%** NVFP4 Linear, **-2.33%** NVFP4 GroupedLinear, **-2.19%** (`-117.6 us`) MXFP8 GroupedTensor
- `github.com/NVIDIA/TransformerEngine/pull/3831` · Thanks! Questions?
%% qr: https://github.com/NVIDIA/TransformerEngine/pull/3831
