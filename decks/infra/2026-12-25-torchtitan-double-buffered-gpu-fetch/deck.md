---
title: "Fixed-Size Double-Buffered GPU-Direct RDMA Weight Sync"
authors: "Pretraining Infra Survey (Source: TorchTitan PRs #6237 & #6656)"
affiliations: "PyTorch TorchTitan · NIXL RDMA · Blackwell GB300"
venue: "Industrial Pretraining Infra Landscape (2026)"
url: "github.com/pytorch/torchtitan/pull/6656"
theme: light
font: FreeSans
accent: "#1F4E79"
problem: "#C00000"
good: "#2E7D32"
page_numbers: true
minutes: 12
---

<!-- story:
plot: P2 unnoticed fact (+ P5 root-cause detective: neither RDMA bandwidth nor FSDP all-gather is the bottleneck, but host-memory prefetch and group-sized staging)
mcguffin: "fixed-size chunked GPU-direct double buffering"
villain: group-coupled and host-pinned transport (cpu_prefetch pins full 27B in host RAM = 80.75 GiB RSS; naive gpu_fetch sizes staging by max(load_group) = unbounded 2 x 12-48 GiB)
bar: zero-host-copy RL weight sync (0 ms blocking step time) within strict GPU HBM headroom beside vLLM's 197.92 GiB KV cache
pain: 80.75 GiB generator Peak RSS (1.53-1.62 s steady pull) in cpu_prefetch, or 3.6-4.1 s blocking pull in per-group gpu_fetch (#6147)
suitors: cpu_prefetch (dies: 80.75 GiB Peak RSS on 27B, 1.53-1.62 s pull), per-group sync gpu_fetch #6147 (dies: 3.6-4.1 s blocking pull), group-sized double-buffered gpu_fetch #6237 (dies: 4.74 GiB staging on 27B, 2 x 12-48 GiB OOM on Qwen3.8 NGramTable)
dark: need GPU-direct RDMA overlap (<1.3 s), minimal host RSS (~6 GiB), AND bounded 2 GiB GPU staging even when one NGramTable group is 12-48 GiB
turn: DoubleBufferedReader decouples RDMA chunks from FSDP load groups — flattening reads and splitting tensors between row_nbytes slices across fixed 1 GiB buffers lets RDMA read(c_{i+1}) overlap copy_out(c_i) and trigger FSDP all-gather at each group end (measured on GB300 Qwen3.5-27B in #6656)
tags: ❶ Bypass host RAM via GPU-direct RDMA  ❷ Split reads into fixed 1 GiB chunks  ❸ Overlap RDMA chunks with copy-out & FSDP AG
release: generator Peak RSS 80.75 -> 6.07 GiB (13.3x), GPU staging bounded at 2.00 GiB (2 x 1 GiB), steady pull 1.53-1.62 s -> 1.21-1.31 s (164-178 GB/s, 0 ms blocking) on GB300 Qwen3.5-27B
url: https://github.com/pytorch/torchtitan/pull/6656
-->

# On-policy RL weight sync updates generators every step
%% beat: hook
![On-policy RL weight sync pipeline from FSDP2 trainer over NIXL RDMA to 4 generators](figures/d2_01_hook_rl_sync.png){right 55%}
- Trainer syncs full state dict to 4 vLLM/SGLang generators
- Generator GPU HBM is already packed with `197.92 GiB` KV cache
- Weight sync must stay non-blocking without exhausting RAM or HBM
<!-- notes: 在异步强化学习训练中，训练节点每一步更新权重后都要通过 NIXL RDMA 把完整模型参数同步到多个推理生成器上。由于生成器的显存几乎已被接近 198 GiB 的 KV 缓存占满，权重同步既不能阻塞训练步，也不能在主机内存或显存里制造巨大的额外拷贝。 -->

# Host-pinned prefetch consumes 80.8 GiB RSS per generator
%% beat: stakes
%% big: 80.8 GiB
%% sub: generator Peak RSS in cpu_prefetch on Qwen3.5-27B (1.53-1.62 s steady pull)
%% source: PyTorch TorchTitan PRs #6237 & #6656 (GB300 OFN, 4 generators, 6 steps)

# `ModelStateDictTransport` stages trainer shards and runs FSDP loads
%% beat: background
![ModelStateDictTransport pipeline: trainer stage, RDMA read plan, and generator group unpack plus FSDP all_gather](figures/d2_02_bg_transport.png){full}
> One-sided RDMA reads pull pieces ordered by load groups (`FSDP` → `persistent` → `buffers`)
<!-- notes: 这是 TorchTitan 权重传输层的三阶段结构。左侧训练端将本地分片转换并拷贝进已注册的发送缓冲区；中间生成器在初始化时按加载组顺序规划好单边 RDMA 读取计划；右侧数据落地后按片解包进本地分片，并在每组最后一片拷完后触发 FSDP all_gather 恢复完整权重。 -->

# Running example: `g0=0.5G`, `g1=2.4G`, `g2=0.1G` plus strided shards
%% beat: background
![Running example: load groups g0 0.5 GiB, g1 2.4 GiB, g2 0.1 GiB, NGramTable 12-48 GiB, and row_nbytes split rules](figures/d2_03_toy_groups.png){full}
<!-- notes: 全篇围绕这个具体示例展开。生成器依次加载三组张量：0.5 GiB 的 g0、2.4 GiB 的超大组 g1 和 0.1 GiB 的 g2；在生产级 Qwen3.8-Flash-Next 中，持久化的 NGramTable 单组可达 12 到 48 GiB。右侧展示了切分规则：连续张量以单个元素为单位，而跨步的行并行分片必须以第一维切片 row_nbytes 为边界。 -->

# `cpu_prefetch` pins a full model copy in host memory
%% beat: suitor
![Suitor 1: cpu_prefetch pins full 27B model in host RAM at 80.75 GiB Peak RSS](figures/d2_04_suitor_cpu.png){right 55%}
- Reads entire state dict into pinned host prefetch buffers
- Costs `80.75 GiB` Peak RSS per 27B generator rank
- Extra host-to-GPU copy limits pull to `1.53–1.62 s`
<!-- notes: 第一个基线是主分支上的 cpu_prefetch 模式。它先通过 RDMA 把整套参数拉进生成器主机端的锁页内存池，再逐组拷回 GPU。对 27B 模型而言，每个生成器进程峰值主机内存高达 80.75 GiB，且多经一次主机内存中转，稳态拉取耗时 1.53 到 1.62 秒。 -->

# Naive per-group `gpu_fetch` stalls 3.6–4.1 s per pull
%% beat: suitor
![Suitor 2: PR #6147 per-group synchronous GPU allocation, RDMA registration, and wait](figures/d2_05_suitor_sync_gpu.png){right 55%}
- Allocates and registers fresh GPU storage per FSDP group
- Waits for each group before starting the next RDMA read
- Serialization stretches a 27B pull to `3.6–4.1 s`
<!-- notes: 第二个基线是早期闭源尝试 #6147：虽然直接读进 GPU 消除了主机内存，但每遇到一个 FSDP 组都现场分配并注册新的显存、发起同步读取再等待拷入。由于 RDMA 注册和传输完全串行，27B 模型的单次同步被拉长到 3.6 至 4.1 秒，无法满足需求。 -->

# Group-sized double buffering (`#6237`) hits 4.74–96 GiB staging
%% beat: suitor
![Suitor 3: PR #6237 double buffers sized by max load group reach 4.74 GiB on 27B and OOM on NGramTable](figures/d2_06_suitor_group_buf.png){right 55%}
- Overlaps RDMA read of `group i+1` with GPU load of `i`
- Cuts RSS to `6.24 GiB` and steady pull to `1.06–1.21 s`
- Staging = `2 x max(group)`: `4.74 GiB` (27B), `24–96 GiB` (`NGramTable`)
<!-- notes: 第三个对比对象是叠加底座 PR #6237。它用 A/B 双缓冲重叠下一组的 RDMA 读取和当前组的 GPU 拷贝，一举把主机 RSS 压到 6.24 GiB、拉取缩到 1.06 至 1.21 秒。但它按最大加载组分配两个缓冲区，在 27B 上占 4.74 GiB，遇到 12 至 48 GiB 的 NGramTable 直接暴涨到 24 至 96 GiB 导致显存溢出。 -->

# Coupling RDMA buffers to load groups traps host or GPU memory
%% beat: villain
![Villain: 1-to-1 coupling between logical FSDP load groups and physical RDMA staging buffers](figures/d2_07_villain_coupling.png){full}
> FSDP `all_gather` needs a whole group, but RDMA only needs a fixed byte pipe
<!-- notes: 根因在于逻辑同步单位与物理传输缓冲区的强绑定。FSDP 的 all_gather 确实需要完整的一组参数才能执行，但 RDMA 网络读取和 DMA 拷入完全不需要按组分配整块显存。把 12 至 48 GiB 的逻辑组大小直接映射成双份物理缓冲区，是造成显存不可控膨胀的本质缺陷。 -->

# Sizing by `max(group)` OOMs KV cache; capping breaks `g1`
%% beat: dark
![Dark moment: (a) group-sized staging OOMs NGramTable (b) fixed cap without splitting rejects g1](figures/d2_08_dark_dilemma.png){full}
<!-- notes: 由此陷入左右为难的困境。看面板 a，如果缓冲区继续按最大加载组分配，虽然保留了重叠加速，但遇到 NGramTable 就会侵占 vLLM 的 198 GiB KV 缓存空间导致 OOM。看面板 b，若把单块缓冲区硬性封顶在 1 GiB 却不做跨缓冲切分，2.4 GiB 的 g1 根本装不进去，只能退回耗费 81 GiB 主机内存的旧方案。 -->

# GB300 numbers: host RSS drops 13x, but `#6237` needs 4.74 GiB
%% beat: observation
![GB300 measurements: cpu_prefetch 80.75 GiB RSS vs #6237 6.24 GiB RSS and 4.74 GiB GPU staging](figures/d2_chart_baseline_mem.png){right 60%}
- `cpu_prefetch` burns `80.75 GiB` host RSS at `133–141 GB/s`
- `#6237` drops RSS to `6.24 GiB` and lifts rate to `174–184 GB/s`
- Yet `#6237` holds `4.74 GiB` (`2 x max_group`) on 27B alone
<!-- notes: 这是 GB300 上的实测对照。左侧柱状图显示直接读入 GPU 将生成器主机内存从 80.75 GiB 暴降至 6.24 GiB，聚合速率也从 133-141 GB/s 提升到 174-184 GB/s。但右侧提示了隐患：即便在 27B 模型上，按组分配的双缓冲已占用 4.74 GiB 显存，对更大单组完全没有上限保护。 -->

# Insight: decouple RDMA chunks from FSDP groups at `2 x 1 GiB`
%% beat: insight
![Existing #6237 group-sized 2x2.4 GiB buffers vs Ours #6656 fixed 2x1 GiB chunk-streamed reader](figures/d2_09_insight.png){full}
> ==Fixed-size chunked GPU-direct double buffering== streams any model through `2.00 GiB`
<!-- notes: 核心洞察在对比图中一目了然。左侧旧方案必须为最大组准备两份 2.4 GiB 缓冲；右侧新方案引入 DoubleBufferedReader，将所有组平铺成连续读取流并切成 1 GiB 的固定块 c0、c1、c2，允许块跨越组边界并按行安全切分大张量，用恒定 2.00 GiB 显存跑满全部流水线重叠。 -->

# Three challenges for bounded-memory GPU-direct weight sync
%% beat: challenges
- ❶ Eliminate `80.75 GiB` host RSS without touching vLLM KV cache → ==Pass-Scoped GPU Staging==
- ❷ Fit `2.4–48 GiB` groups & strided shards into `1 GiB` buffers → ==Row-Safe Chunk Packer==
- ❸ Overlap cross-group chunks and isolate RDMA timeouts → ==Ping-Pong Cursor & Fence==

# `DoubleBufferedReader` sits beneath `ModelStateDictTransport`
%% beat: overview
![Overview: ModelStateDictTransport read_into feeding DoubleBufferedReader two 1 GiB ping-pong buffers](figures/d2_10_overview.png){full}
<!-- notes: 这是完整架构图。左侧训练端把分片放进远端缓冲区；中间是完全不感知加载组的独立组件 DoubleBufferedReader，由块规划器将所有读取按 16 字节对齐、按行字节数安全切分并排入 1 GiB 乒乓缓冲区 A 和 B；右侧生成器在每个组最后一片拷完后立即触发 FSDP all_gather，实现零主机拷贝的流水同步。 -->

# ❶ Host prefetch wastes 81 GiB; persistent GPU staging steals KV cache
%% beat: quest
![Quest 1 problem: cpu_prefetch 80.75 GiB RSS vs vLLM 197.92 GiB KV cache HBM headroom](figures/d2_11_q1_problem.png){full}
<!-- notes: 来看挑战一：一方面，cpu_prefetch 占用 80.75 GiB 主机锁页内存且依赖 TorchStore；另一方面，生成器 GPU 上有 197.92 GiB KV 缓存和 53 GiB 模型权重，空闲余量很窄，且缓存分配器可能把未完成的 CUDA 核显存直接复用，导致 RDMA 写入与计算发生竞争。 -->

# ❶ `_allocate` and `_release_completed_buffers` scope staging to a load
%% beat: mechanism
![Pass-scoped staging step 1: _allocate two buffers on chunk 0 and sync stream before RDMA](figures/d2_12_q1_mech_s1.png){full}
--
![Pass-scoped staging step 2: _release_completed_buffers waits on copied event and unregisters after last group](figures/d2_12_q1_mech_s2.png){full}
> Zero host prefetch buffers; `2.00 GiB` staging exists only during the weight load pass
<!-- notes: 看机制一的两步构建。第一步，仅在加载第 0 块时调用 _allocate 申请并注册两个 uint8 缓冲，随后执行一次当前流同步，确保缓存分配器交出的显存上没有任何未完成的核函数再开放 RDMA 写入。第二步，全部块拷入本地分片后，等待 copied 事件并立即注销与释放缓冲，推理生成期间不占一丝多余显存。 -->

# ❷ `g1` exceeds `1 GiB` and strided shards forbid mid-row splits
%% beat: quest
![Quest 2 problem: 2.4 GiB g1 exceeds 1 GiB buffer and row-parallel FSDP TP shards require dim-0 splits](figures/d2_13_q2_problem.png){full}
<!-- notes: 再看挑战二的两个难题。左侧 g1 大小 2.4 GiB（生产级 NGramTable 更达 12 至 48 GiB），根本装不进 1 GiB 缓冲；右侧若权重是 FSDP 切分第 0 维、TP 切分第 1 维的行并行分片，其在远端缓冲区是按第一维切片打包的跨步张量，若在行中间切块拷贝会直接破坏内存布局。 -->

# ❷ Strawman: flushing chunks at every group boundary fragments RDMA
%% beat: strawman
![Quest 2 strawman: aligning chunks to g0, g1, g2 boundaries produces 5 underfilled chunks](figures/d2_14_q2_straw.png){full}
<!-- notes: 一个朴素折中是每遇到一个 FSDP 组边界就结束当前块并开启新块。在我们的示例中，这会把 3.0 GiB 数据拆成 5 个不满的块（g0 半空、g1 留 0.6 GiB 尾巴、g2 只有 0.1 GiB），不仅强迫 DoubleBufferedReader 感知并耦合组概念，还会生成过多细碎的 RDMA 批次拖慢传输。 -->

# ❷ `DoubleBufferedReader` packs flat reads by `row_nbytes` across groups
%% beat: mechanism
![Chunk packer step 1: flat list of RemoteRead descriptors across g0, g1, g2](figures/d2_15_q2_mech_s1.png){full}
--
![Chunk packer step 2: row-safe packing with 16-byte alignment and _Part slicing](figures/d2_15_q2_mech_s2.png){full}
--
![Chunk packer step 3: 3 packed 1 GiB chunks c0, c1, c2 spanning group boundaries](figures/d2_15_q2_mech_s3.png){full}
> Splits any tensor at `row_nbytes` boundaries (`out.narrow(0, first_row, num_rows)`); bit-exact (`rtol=0, atol=0`)
<!-- notes: 机制二通过三步实现组无关的定长分块。第一步，将 g0、g1、g2 展平为统一顺序的 RemoteRead 列表，连续张量 row_nbytes 等于元素字节，跨步张量等于第一维切片大小。第二步，按 16 字节对齐依次装填 1 GiB 块，若读段剩余空间不足整块就按 row_nbytes 整行切分成多个 _Part。第三步，示例被紧凑打成 c0、c1、c2 整整三个 1 GiB 块。 -->

# ❸ Async copies race RDMA buffer reuse and timeouts leave reads live
%% beat: quest
![Quest 3 problem: non_blocking copy_ races next RDMA overwrite and timeout crash risks use-after-free](figures/d2_16_q3_problem.png){full}
<!-- notes: 看挑战三的两大并发与容错风险。左框显示 GPU 拷贝使用 non_blocking=True 在计算流上异步执行，如果未等拷完就往同一块缓冲区发起下一轮跨步 RDMA 写，就会覆写尚未读出的权重。右框指出由于一个块可以横跨两次 read_into 调用，且一旦超时底层 NIC 可能仍在写入，直接注销显存会导致非法访问崩溃。 -->

# ❸ Ping-pong `_land` overlaps next chunk and `_failed` fences cleanup
%% beat: mechanism
![Ping-pong step 1: _land waits current chunk, launches next chunk into alternate buffer, syncs copied event](figures/d2_17_q3_mech_s1.png){full}
--
![Ping-pong step 2: key-based cursor pauses at group boundary for all_gather and _failed pins buffers on error](figures/d2_17_q3_mech_s2.png){full}
> Next chunk's RDMA read stays in flight across `read_into` calls while FSDP `all_gather` runs
<!-- notes: 机制三用双步状态机解决上述问题。第一步，_land(c_i) 在等待当前块到达后立即启动下一块 c_{i+1} 读入交替缓冲区，而在重用某块缓冲前先同步其上一次记录的 copied 事件确保拷贝完成。第二步，read(outputs) 在遇到下一组的 key 时立即返回，让当前组马上做 FSDP all_gather，而下一块的 RDMA 仍在后台飞行；一旦发生异常则置 _failed=True 并保持内存注册直到关停清空。 -->

# Putting it together: `c0`–`c2` stream `g0`, `g1`, `g2` through `2 x 1 GiB`
%% beat: together
![End-to-end timeline showing RDMA chunks c0-c2 into A/B, async copy-out, FSDP all_gather, and 2 GiB staging](figures/d2_18_together.png){full}
<!-- notes: 整条流水线在运行示例上的时序一目了然。RDMA 通道连续把 c0、c1、c2 写入缓冲 A、B、A；在 c1 传输期间，GPU 复制流已经把 A 中的 g0 和 g1a 拷出，g0 随即完成 FSDP all_gather；接着 c2 传输与 g1b 拷贝重叠，最后 g1c 和 g2 拷完后立即释放全部缓冲，峰值主机 RSS 仅 6.07 GiB。 -->

# Evaluation: GB300 Qwen3.5-27B DAPO-Math
%% beat: setup
- **Cluster**: GB300 (OFN), Qwen3.5-27B, DAPO-Math, full sync, 4 generators, 6 steps
- **Baselines**: `main` (`cpu_prefetch`) vs `#6237` (group-buf `gpu_fetch`) vs `#6656` (`2 x 1 GiB`)
- **Q1** RSS & pull latency · **Q2** Staging & KV cache · **Q3** Chunking cost & limits

# Peak RSS drops 13.3x and pull speeds up 1.25x
%% beat: result
![GB300 Qwen3.5-27B: generator Peak RSS drops from 80.75 to 6.07 GiB and steady pull from 1.53-1.62s to 1.21-1.31s](figures/d2_chart_rss_pull.png){right 60%}
- ❶ Peak RSS: `80.75 → 6.07 GiB` (**13.3x**)
- ❷+❸ Pull time: `1.53–1.62 s → 1.21–1.31 s` (**1.25x**)
- **0 ms** blocking pull (trainer stage `0.11–0.16 s`)
> Full-step tok/s (`8.7–9.6k`) reflects `33–139 s` rollout variance (`fwd_bwd 30–37 s`)

# Breakdown: `2.00 GiB` staging keeps KV cache intact
%% beat: breakdown
![GB300 generator GPU memory: staging drops from 4.74 to 2.00 GiB and PyTorch allocated peak from 57.62 to 54.89 GiB](figures/d2_chart_staging_mem.png){right 60%}
- ❷ Staging drops `4.74 → 2.00 GiB` (`2 x 1 GiB` for **every** model)
- PyTorch allocated peak drops `57.62 → 54.89 GiB` (`-2.7 GiB`)
- vLLM KV cache stays untouched at `197.92 GiB` (`256.47 GiB` device peak)

# Staging cap costs ~4% rate; quantized sync excluded
%% beat: overhead
![4-generator effective RDMA rate: main 133-141 GB/s, #6656 164-178 GB/s, #6237 174-184 GB/s](figures/d2_chart_tradeoff.png){right 60%}
- Rate: `133–141 → 164–178 GB/s` (`#6237` unbounded: `174–184 GB/s`)
- Bit-exact transfer (`rtol=0, atol=0`), `0.14 s` init push
- **Boundaries**: quantized params unsupported; `row_nbytes <= 1 GiB`; timeout requires restart

# Summary
%% beat: summary
- `cpu_prefetch` pinned `80.75 GiB` RAM; group `gpu_fetch` risked `24–96 GiB` OOM
- ==Fixed-size chunked GPU-direct double buffering==: ❶ pass staging, ❷ `row_nbytes` 1G packer, ❸ ping-pong + fence
- Result: **13.3x** lower RSS (`6.07 GiB`), **2.00 GiB** staging, **1.21–1.31 s** pull (**0 ms** blocking)
- `github.com/pytorch/torchtitan/pull/6656` · Thanks! Questions?
%% qr: https://github.com/pytorch/torchtitan/pull/6656
