---
title: "Multi-Read RMSNorm & Passthrough Gradient Fan-In (MCore + TE)"
authors: "Pretraining Infra Survey (MCore PR #9522 + TE PR #4067)"
affiliations: "NVIDIA Megatron-Core · TransformerEngine"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/NVIDIA/Megatron-LM/pull/9522"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 10
---

<!-- story:
plot: P1 conventional wisdom indicted (+ P5 root-cause detective: consumer-blind autograd fan-out emits extra [T, H] add kernels before RMSNorm/dgrad)
mcguffin: "autograd-native gradient fan-in"
villain: consumer-blind PyTorch autograd fan-out summing multi-reader gradients via extra [T, H] add kernels
bar: preserve exact PyTorch autograd ordering and recompute safety while eliminating extra [T, H] backward adds
pain: up to 2 extra [T, H] elementwise add kernels per MoE layer + 1 per TE residual branch (wall-clock speedup not measured yet)
suitors: default PyTorch autograd fan-out (dies: emits 1-2 extra [T, H] add kernels + HBM traffic per layer), out-of-band buffer hooks from early TE #3898 (dies: bypasses autograd tracking and complicates recompute/aliasing)
dark: standard autograd forces extra [T, H] adds; mutating shared buffers out-of-band breaks autograd ordering and storage safety
turn: returning storage-aliased views (multi_read_rmsnorm) or passthrough input (TE return_input=True) lets autograd itself route per-consumer gradients directly into RMSNorm backward and dgrad GEMM epilogues (verified by unit/determinism tests; runtime not measured yet)
tags: ❶ Aliasing multi-read RMSNorm (MCore moe_fuse_input_grad)  ❷ Passthrough return_input in TE Linear & LayerNormLinear  ❸ Autograd-safe guards & non-bitwise rounding boundaries
release: eliminates up to 2 [T, H] backward adds per MoE layer (1 with shared_expert_overlap) + residual add in TE norm/dgrad epilogue; latency/throughput not measured yet
url: https://github.com/NVIDIA/Megatron-LM/pull/9522
-->

# Multi-consumer tensors dominate MoE and residual blocks
%% beat: hook
![Multi-consumer fan-out of Pre-MLP RMSNorm Y to Dispatch, Router, and Shared Expert FC1](figures/d2_01_hook.png){right 55%}
- Pre-MLP `RMSNorm` feeds **Dispatch**, **Router**, and **Shared FC1**
- Attention / MLA projections also share inputs with residual skips
- Standard autograd adds every extra consumer edge separately

# Up to 2 extra activation adds run per MoE layer
%% beat: stakes
%% big: 2 adds/layer
%% sub: extra [tokens, hidden] elementwise backward adds per MoE layer (+1 per TE residual); wall-clock latency NOT measured yet in #9522/#4067
%% source: NVIDIA/Megatron-LM PR #9522 + NVIDIA/TransformerEngine PR #4067 (analytical count)

# Running example: MoE pre-MLP norm and TE residual fan-in
%% beat: background
![Toy: MCore MoE pre-MLP RMSNorm feeding R0 Dispatch, R1 Router, R2 Shared FC1 + TE Linear/LayerNormLinear residual](figures/d2_02_bg_toy.png){full}
<!-- notes: 这是全篇的运行示例，对应两个典型多消费者场景。左侧是 Megatron-Core MoE 层：输入 X 先经过 pre_mlp_layernorm 生成激活 Y，再同时喂给 R0 令牌分发、R1 路由门控 GEMM 和 R2 共享专家 FC1，同时 X 还有旁路残差连接。右侧是 TransformerEngine 场景：输入 inp 同时喂给 te.Linear 或 te.LayerNormLinear 以及残差或并行投影分支。 -->

# Default autograd inserts serial [T, H] add kernels
%% beat: suitor
![Suitor 1: Default PyTorch autograd runs serial elementwise add kernels on g0, g1, g2 before norm backward](figures/d2_03_suitor_autograd.png){right 55%}
- Autograd emits `Add #1 (g0+g1)` then `Add #2 (+g2)`
- Writes `[T, H]` sums to HBM before `rmsnorm_bwd` re-reads them
- !!2 extra [T, H] kernels!! per shared-expert MoE layer
<!-- notes: 第一个已有做法是依赖 PyTorch autograd 的默认扇出汇总。因为 Y 是单一的张量输出，autograd 在反向传播时必须先等 R0、R1、R2 的梯度 g0、g1、g2 全部算出，再依次发射两次逐元素加法核，把中间和写入显存，最后 RMSNorm 反向内核又得重新把总梯度读回片上。 -->

# Out-of-band buffer hooks risk breaking autograd order
%% beat: suitor
![Suitor 2: Out-of-band shared buffer mutation (early #3898 design) bypasses PyTorch autograd graph](figures/d2_04_suitor_oob.png){right 55%}
- Early TE `#3898` draft wrote into an external `accum_target()`
- Bypasses PyTorch autograd tensor-version & dependency tracking
- !!Complicates recompute & compile!! — replaced in TE `#4067`
<!-- notes: 第二个曾尝试的做法是 TE #3898 的早期草稿方案：在前向给层挂载外部缓冲钩子，反向由各消费者直接往共享缓冲区累加。但这绕开了 PyTorch autograd 的依赖图和版本校验，一旦遇到激活重计算、局部反向传播或存储别名，极易出现竞态或非法原地修改，最终被 TE #4067 推翻重写。 -->

# Villain: consumer-blind autograd fan-out before fused kernels
%% beat: villain
![Villain: Autograd sums fan-out edges externally before norm backward and dgrad GEMM](figures/d2_05_villain.png){full}
> Neither CUDA nor PyTorch is broken: ==consumer-blind autograd fan-out== ignores that norm backward and dgrad GEMM already read/write `[T, H]`
<!-- notes: 结构性根因在于消费者盲目的扇出设计。PyTorch autograd 认为前向只产出一个张量，所以必须在进入生产者反向之前把多条边加成一个总梯度；然而无论是后继的 RMSNorm 反向内核还是线性层的 dgrad GEMM，本身就要完整读写每个 [T, H] 元素，外部单独累加纯粹多了一次无意义的显存往返。 -->

# Standard autograd adds HBM traffic; OOB breaks safety
%% beat: dark
![Dark moment: (a) standard autograd forces extra adds vs (b) out-of-band mutation breaks autograd tracking](figures/d2_06_dark.png){full}
<!-- notes: 这形成了工程上的两难困境。如左图所示，老老实实只返回一个输出走标准 autograd，就会在每一层 MoE 和残差连接上平白多出 1 到 2 次全局 [T, H] 加法核；如右图所示，若为了省掉加法而强行在 autograd 图外共享并原地修改梯度缓冲，又会破坏反向拓扑排序与重计算安全性。 -->

# Insight: return aliasing/passthrough views to autograd
%% beat: insight
![Before/after: single-output autograd fan-out vs aliasing multi-read and passthrough return_input](figures/d2_07_insight.png){full}
> **Autograd-native gradient fan-in**: return one storage-aliased view per consumer in forward so autograd delivers separate gradients directly into RMSNorm backward and dgrad GEMM
<!-- notes: 核心洞察非常巧妙：完全不必绕开 autograd！只要前向把同一块底层显存包装成多个独立视图分别交给不同消费者（或在 TE 层中开启 return_input=True 透传输入），PyTorch autograd 就会把每个视图视作独立输出，在反向时合法地将每条分支的梯度分别传回生产者内核，在现有计算内部一次完成累加。 -->

# Three mechanisms realize autograd-native fan-in safely
%% beat: challenges
- ❶ **MCore multi_read_rmsnorm** — alias `Y` per MoE reader (`2|3`) and fuse `g0+g1+g2+res` in Triton
- ❷ **TE return_input=True** — passthrough `inp` into `general_gemm(..., C)` and `tex.rmsnorm_bwd_add`
- ❸ **Config & runtime guards** — reject unsafe recompute/overlap and bound `[T, H]` lifetime
<!-- notes: 基于这一洞察，MCore #9522 与 TE #4067 联合实现了三个机制：第一，MCore 的 multi_read_rmsnorm 在前向返回零拷贝别名视图，并在单一持久化 Triton 核内把多路 MoE 梯度与残差一次求和；第二，TE 的 Linear 和 LayerNormLinear 通过 return_input=True 将残差梯度直接送入 dgrad GEMM 尾声或 rmsnorm_bwd_add；第三，通过严格的配置校验与回退守卫保证安全。 -->

# MCore #9522 + TE #4067 co-designed fan-in overview
%% beat: overview
![Architecture overview of MCore #9522 multi-read RMSNorm, TE #4067 return_input=True, and safety guards](figures/d2_08_overview.png){full}
<!-- notes: 这是 MCore #9522 与 TE #4067 的整体协同架构图。左侧是 MCore 在 TransformerConfig 中新增的 moe_fuse_input_grad 开关，通过 _MultiReadRMSNorm 和 Triton 反向核覆盖 MoE 输入与残差；中间是 TE 在 Linear 与 LayerNormLinear 新增的 return_input=True 接口，分别对接 gemm.cpp 的 C 张量累加与 rmsnorm_bwd_add；右侧则是双端的配置拒绝器与安全回退机制。 -->

# ❶ Pre-MLP norm fan-out emits 2 adds before norm backward
%% beat: quest
![Quest 1 problem: pre_mlp_layernorm feeds Dispatch, Router, and Shared FC1](figures/d2_09_q1_problem.png){right 55%}
- With `moe_fuse_input_grad=True`, `_moe_input_multi_read_num_reads()` checks layer eligibility
- Returns `3` readers (Dispatch, Router, Shared) or `2` (overlap / no shared)
- Eliminates up to `2` `[T, H]` adds plus `fused_residual_rmsnorm` add
<!-- notes: 深入第一个机制：MCore 的 pre_mlp_layernorm 扇入优化。当开启 moe_fuse_input_grad 后，层初始化时通过 _moe_input_multi_read_num_reads 判断读取数：若有共享专家且未与分发重叠，则返回 3 个视图分别给分发、路由和共享专家；否则返回 2 个视图。这样可以消掉最多 2 次 MoE 梯度加法以及 1 次残差加法。 -->

# ❶ _MultiReadRMSNorm aliases Y and fuses FP32 backward sum
%% beat: mechanism
![d2_10_q1_mech step 1](figures/d2_10_q1_mech_s1.png){full}
--
![d2_10_q1_mech step 2](figures/d2_10_q1_mech_s2.png){full}
--
![d2_10_q1_mech step 3](figures/d2_10_q1_mech_s3.png){full}
<!-- notes: 分三步看 _MultiReadRMSNorm 的工作原理。第一步前向：_rmsnorm_fwd_kernel 仅计算并写出一份归一化张量 Y，随后通过 y.view(x.shape) 生成 2 或 3 个共享同一 data_ptr 的视图（若开启 return_residual 则追加 X 视图），分别传给 MoELayer 的 dispatch、router_input 和 shared_expert_input。第二步：反向传播时 PyTorch autograd 不做任何外部加法，直接把 g0、g1、g2 以及残差梯度分别送进 _MultiReadRMSNorm.backward。第三步：单个持久化 Triton 核 _rmsnorm_bwd_multi_read_kernel 按 min(rows, 2*SMs) 网格循环处理行块，在 FP32 寄存器里累加 g0+g1[+g2]，算出 dx 后若 HAS_RES 为真直接加上残差梯度写回，并按固定顺序归约 dw_partial 保证权重梯度确定性。 -->

# ❷ TE Linear & LayerNormLinear miss external branch grads
%% beat: quest
![Quest 2 problem: te.Linear dgrad and te.LayerNormLinear ignore parallel branch gradients](figures/d2_11_q2_problem.png){right 55%}
- In TE `#4067`, `te.Linear` & `te.LayerNormLinear` add `return_input=False`
- Without it, autograd adds residual/sibling grads externally in HBM
- Both modules need autograd-owned inputs inside `backward_impl`
<!-- notes: 进入第二个机制：TransformerEngine PR #4067。当一个张量同时输入给 te.Linear 或 te.LayerNormLinear 以及残差分支（或其他并行投影）时，默认情况下 TE 算子不知道外部分支的存在，导致 autograd 必须在 GEMM 或 RMSNorm 反向结束之后，再额外发射一次显存加法来合并外部梯度。 -->

# ❷ return_input=True folds grads into GEMM C & rmsnorm_bwd_add
%% beat: mechanism
![d2_12_q2_mech step 1](figures/d2_12_q2_mech_s1.png){full}
--
![d2_12_q2_mech step 2](figures/d2_12_q2_mech_s2.png){full}
<!-- notes: 看 TE #4067 的两步实现。第一步前向：当开启 return_input=True 时，_Linear.forward 与 _LayerNormLinear.forward 将输入 inp 作为最后一个输出返回；调用方把其余分支接到这个返回值上，PyTorch autograd 就会在反向时自动将所有外部消费者的梯度打包成 grad_returned_input 传给本层的 backward。第二步反向：在 te.Linear 中，底层 gemm.cpp 新增参数 C，通过 general_gemm(..., accumulate=True, C=grad_returned_input) 在 dgrad GEMM 尾声直接计算 D = alpha*op(A)op(B) + beta*C；在 te.LayerNormLinear 中，则直接调用 tex.rmsnorm_bwd_add 将 grad_returned_input 融合进 RMSNorm 反向内核。 -->

# ❸ Recompute, overlap & cuDNN versions constrain fan-in
%% beat: quest
![Quest 3 problem: recompute, overlap, cuDNN versions, and memory lifetime constrain fan-in](figures/d2_12b_q3_problem.png){right 55%}
- Recompute (`full`/`moe`/`layernorm`), `mHC`, and EP overlap change norm ownership
- `cuDNN < 9.21` with wtype zero-gamma lacks `rmsnorm_bwd_add` parity
- Up to `2` extra `[T, H]` grad slots stay live until norm backward
<!-- notes: 进入第三个机制：安全约束与边界。在复杂训练配置下，全量或选择性重计算、mHC、megakernel 以及 EP 通信重叠会接管或拆分前归一化流程；同时在 cuDNN 9.21 以下且使用权重精度 zero-centered gamma 时无法对齐 TE 内核；此外，MoE 反向期间最多会有 2 个额外的 [T, H] 梯度槽位保持存活直到 norm 反向执行完毕。 -->

# ❸ Guards block unsafe recompute & fall back cleanly
%% beat: mechanism
![d2_13_q3_mech step 1](figures/d2_13_q3_mech_s1.png){full}
--
![d2_13_q3_mech step 2](figures/d2_13_q3_mech_s2.png){full}
<!-- notes: 看双端的安全守卫如何分两步化解风险。第一步在 MCore 侧：_validate_moe_fuse_input_grad 在配置初始化时即拒绝不兼容的重计算、卸载、mHC 与 EP 重叠组合，并显式文档化单次 FP32 求和与多次舍入的末位差异。第二步在 TE 侧：遇到列并行 TP、Userbuffers 重叠、量化 dgrad 或自定义 recipe 时，dgrad GEMM 自动回退为常规加法；遇到 torch.compile 则回退到 eager 以保持 autograd 透传。 -->

# Putting it together: zero external fan-in adds in backward
%% beat: together
![Putting it together: TE attention residual and MCore MoE pre-MLP backward with zero external add kernels](figures/d2_14_together.png){full}
<!-- notes: 将两大 PR 合并到同一个 Transformer 层的反向传播链路中：在注意力或投影块中，TE LayerNormLinear 与 Linear 通过 return_input=True 把残差分支梯度直接折叠进 rmsnorm_bwd_add 与 dgrad GEMM 尾声；进入 MoE 块后，MCore 的 _MultiReadRMSNorm 把分发、路由和共享专家的三路梯度连同残差一起折叠进单一持久化 Triton 内核，全程在两处多消费者汇合点彻底消除了外部 [T, H] 加法核。 -->

# Verification: unit & determinism pass (latency not measured yet)
%% beat: eval_setup
- **MCore #9522 tests**: `test_fused_multi_read_rmsnorm.py`, `test_moe_fuse_input_grad.py`, determinism `manifest.py`
- **TE #4067 tests**: `test_numerics.py`, `test_sanity.py`, distributed `run_numerics.py`
- **Status**: Functional & numerical parity verified; **wall-clock latency/throughput NOT measured yet**
<!-- notes: 说明验证与测试现状：MCore #9522 提供了独立多读 RMSNorm 单元测试、完整 MoE TransformerLayer 对比测试以及确定性 manifest 校验；TE #4067 通过了单机与分布式数值精度及健全性测试。但必须如实指出：两篇 PR 均未公开端到端或单算子的毫秒级耗时与吞吐加速测试数据。 -->

# Analytical savings: 1-2 adds cut per layer (not timed)
%% beat: result
![Analytical backward add savings table across MoE+shared, MoE-only, and TE Linear/LayerNormLinear](figures/d2_15_matrix.png){full}
<!-- notes: 这张表总结了可验证的分析级收益与边界。开启完整 MoE 共享专家时每层减少 2 次 [T, H] 梯度加法与对应 HBM 读写（重叠或无共享专家时减少 1 次），再叠加残差融合；在 TE Linear 和 LayerNormLinear 上每条外部多读边减少 1 次加法核。同时在图表底部再次明确标注：真实 GPU 延迟与吞吐加速比尚待后续基准测试验证。 -->

# Summary: autograd-native fan-in folds backward adds cleanly
%% beat: summary
- **Insight**: Return aliased / passthrough views so autograd routes grads into norm & GEMM backward
- ❶ MCore `moe_fuse_input_grad` (`2|3` views) · ❷ TE `return_input=True` (`GEMM C` & `rmsnorm_bwd_add`) · ❸ Safe guards
- **Status**: Cuts up to `2` `[T, H]` adds/MoE layer analytically; **speedup NOT measured yet**
- **Code**: `https://github.com/NVIDIA/Megatron-LM/pull/9522` · `NVIDIA/TransformerEngine#4067`
<!-- notes: 总结全篇：MCore #9522 与 TE #4067 提出了一种完全原生的 PyTorch autograd 梯度扇入机制，通过前向返回零拷贝别名视图或 passthrough 输入，在不破坏反向拓扑和重计算语义的前提下，将多消费者 [T, H] 梯度求和直接折叠进持久化 Triton RMSNorm 反向、rmsnorm_bwd_add 与 dgrad GEMM 尾声中；分析上每层可消除最多 2 次 MoE 扇入加法和残差加法，真实集群加速比尚待进一步评测。 -->
