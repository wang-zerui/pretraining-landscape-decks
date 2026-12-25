# Fixed-size double-buffered GPU-direct RDMA weight sync (TorchTitan gpu_fetch + DoubleBufferedReader)

URL: https://app.notion.com/p/44195647fb2a81549cb1d871c4df1dda?pvs=204

Here is the result of "fetch" for the Page with URL https://app.notion.com/p/44195647fb2a81549cb1d871c4df1dda as of 2026-12-25T18:37:09.224Z:
<page url="https://app.notion.com/p/44195647fb2a81549cb1d871c4df1dda">
<ancestor-path>
<parent-data-source url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" name="🏗️ Industrial Pretraining Architecture & Infra Tech Landscape (2026)"/>
<ancestor-2-database url="https://app.notion.com/p/76eec04f21284f68b8fa4d54ff512573" title=""/>
</ancestor-path>
<properties>
{"Category":"Memory & Offload Scheduling","Core Mechanism":"ModelStateDictTransport (connect\\_generator\\_gpu, read\\_into) and DoubleBufferedReader (\\_double\\_buffered\\_[reader.py](http://reader.py)) stream RL weights directly from trainer staging into generator GPU shards using two fixed 1 GiB (Config.gpu\\_staging\\_nbytes) RDMA-registered uint8 buffers instead of pinning weights in host RAM (cpu\\_prefetch) or allocating 2 x max(load\\_group) staging (#6237). Reads carry row\\_nbytes (dtype.itemsize or r.nbytes // r.shape\\[0\\] for strided row-parallel FSDP+TP shards) so oversized reads split safely along dim 0 into 16B-aligned \\_Part slices (out.narrow). Pass-scoped \\_allocate() syncs current\\_stream() before RDMA, \\_land() ping-pongs chunks with buffer.copied CUDA Event sync, read(outputs) pauses at group boundaries for FSDP all\\_gather while the next chunk stays in flight, and \\_failed preserves registration until transport shutdown.","Granularity":"Technique","Impact / Measured Results":"On GB300 (OFN) Qwen3.5-27B DAPO-Math (4 generators, 6 steps, expandable segments): gpu\\_fetch #6656 reduces generator Peak RSS by 13.3x (derived) vs cpu\\_prefetch (80.75 GiB -> 6.07 GiB; #6237 6.24/6.08 GiB) while cutting GPU staging memory from 4.74 GiB (#6237) to fixed 2.00 GiB (PyTorch alloc peak excl. 197.92 GiB KV cache 57.62 -> 54.89 GiB; device peak 259.20 -> 256.47 GiB) and avoiding 2 x 12-48 GiB OOM on Qwen3.8-Flash-Next NGramTable. Steady pulls (2-7, slowest gen) drop from 3.6-4.1 s (naive #6147) and 1.53-1.62 s (cpu\\_prefetch) to 1.06-1.21 s (#6237) and 1.21-1.31 s (#6656, 1.25x derived midpoint speedup over cpu\\_prefetch; 164-178 GB/s 4-gen rate; 0 ms blocking pull; trainer blocking 111-167 ms). Full-step mean tok/s 8.5k -> 8.2k (#6237) and 9.6k -> 8.7k (#6656) amid 33-139 s rollout variance. Not disclosed: quantized weight sync, >4 generator multi-node scaling, and stacked delta-sync (#6799/#6803).","Layer":"Training Infra","Maturity":"Open-source available","Reference":"https://github.com/pytorch/torchtitan/pull/6656","Source":["TorchTitan"],"Technique":"Fixed-size double-buffered GPU-direct RDMA weight sync (TorchTitan gpu\\_fetch + DoubleBufferedReader)","url":"https://app.notion.com/p/44195647fb2a81549cb1d871c4df1dda"}
</properties>
<iconMetadata>null</iconMetadata>
<content>
## Core idea

PyTorch TorchTitan PRs #6237 and #6656 replace host-memory weight prefetching (<code>cpu_prefetch</code>) in on-policy RL <code>ModelStateDictTransport</code> with a direct GPU-RDMA streaming transport backed by <code>DoubleBufferedReader</code> (<code>torchtitan/rl/transport/_double_buffered_reader.py</code>). Instead of pinning a full copy of the model weights in generator host RAM (consuming <code>80.75 GiB</code> RSS on Qwen3.5-27B) or sizing GPU RDMA staging buffers to the largest logical FSDP <code>load_group</code> (<code>2 x max(load_group)</code> in <code>#6237</code>, which hits <code>4.74 GiB</code> on 27B and explodes to <code>2 x 12-48 GiB</code> on Qwen3.8-Flash-Next <code>NGramTable</code> groups), <code>#6656</code> decouples physical RDMA chunking from logical <code>load_groups</code> using two fixed <code>1 GiB</code> (<code>Config.gpu_staging_nbytes = 1 * 1024 * 1024 * 1024</code>) GPU <code>uint8</code> staging buffers.

Specifically:

1. <b>Pass-scoped GPU registration</b>: <code>DoubleBufferedReader._allocate()</code> allocates and RDMA-registers two <code>1 GiB</code> GPU buffers on chunk 0, synchronizes <code>current_stream()</code> before RDMA writes to prevent caching-allocator races, and releases/unregisters them via <code>_release_completed_buffers()</code> once the final chunk's <code>copy_</code> completes—leaving <code>0 GiB</code> staging occupied during vLLM/SGLang rollout generation alongside <code>197.92 GiB</code> KV cache.
2. <b>Row-safe 16B-aligned chunk splitting</b>: <code>connect_generator_gpu</code> flattens <code>load_groups</code> into <code>RemoteRead</code>s tagged with <code>row_nbytes</code> (<code>dtype.itemsize</code> for contiguous tensors, <code>r.nbytes // r.shape[0]</code> for strided row-parallel FSDP <code>Shard(0)</code> + TP <code>Shard(1)</code> shards). The packer aligns each <code>_Part</code> to <code>_ALIGNMENT = 16</code> bytes and splits oversized reads between <code>row_nbytes</code> boundaries via <code>out.narrow(0, first_row, num_rows)</code> without splitting any strided row.
3. <b>Cross-group ping-pong overlap & timeout safety</b>: <code>_land(chunk)</code> waits for chunk <code>i</code>'s <code>_work</code> and launches <code>_start(chunk+1)</code> on <code>buf[(chunk+1)%2]</code> after <code>buffer.copied.synchronize()</code>; <code>read(outputs)</code> yields cleanly whenever <code>read.key not in outputs</code>, letting <code>read_into</code> trigger FSDP <code>all_gather</code> on the completed group while the next RDMA chunk remains in flight. On timeout (<code>min_read_bytes_per_s = 100e6</code>, <code>_READ_TIMEOUT_BASE_S = 60 s</code>) or error, <code>_failed = True</code> keeps buffers registered until transport shutdown drains RDMA.

## Impact & evaluation boundaries

<b>GB300 (OFN) Qwen3.5-27B DAPO-Math benchmarks</b> (4 generators, 6 steps, full weight sync, expandable segments):

- <b>vs Naive sync GPU </b><b><code>#6147</code></b>: <code>3.6–4.1 s</code> per 27B pull -> <code>1.21–1.31 s</code> steady pulls in <code>#6656</code>.
- <b>vs </b><b><code>main</code></b><b> (</b><b><code>f02b24fc</code></b><b>, </b><b><code>cpu_prefetch</code></b><b>) in </b><b><code>#6237</code></b>:
  - Generator Peak RSS: <code>80.75 GiB -> 6.24 GiB</code> (<code>12.9x</code>, derived); trainer RSS <code>17.04 -> 16.97 GiB</code>.
  - Steady weight pulls (pulls 2–7, slowest gen): <code>1.53–1.62 s -> 1.06–1.21 s</code> (fastest gen <code>1.33–1.45 -> 0.87–1.00 s</code>); first pull <code>1.46 -> 1.38 s</code>; 4-gen aggregate rate <code>133–141 -> 178–202 GB/s</code> (<code>56–57 -> 45–62 GB/s</code> per gen).
  - Blocking pull time: <code>0 s -> 0 s</code>; trainer blocking time: <code>112–139 ms -> 111–142 ms</code> (<code>0.11–0.14 s</code>).
  - Generator GPU KV cache: <code>197.92 GiB</code> unchanged; PyTorch alloc peak (excl. KV): <code>52.89 -> 57.62 GiB</code> (<code>4.74 GiB</code> staging = <code>2 x max load group</code>); device peak <code>254.45 -> 259.20 GiB</code>.
  - Full-step throughput: <code>8.5k -> 8.2k</code> mean tok/s (<code>forward_backward 28.8–43.8 s -> 30.6–42.0 s</code>, rollout <code>35–132 s</code>).
- <b>Side-by-side </b><b><code>#6656</code></b><b> (</b><b><code>f5231fff</code></b><b>) vs </b><b><code>#6237</code></b><b> (</b><b><code>a79d205f</code></b><b>)</b>:
  - Staging buffer memory: <code>4.74 GiB -> 2.00 GiB</code> (<code>2 x 1 GiB</code> fixed, <code>-2.74 GiB</code>); PyTorch alloc peak <code>57.62 -> 54.89 GiB</code> (<code>-2.7 GiB</code>); device used peak <code>259.20 -> 256.47 GiB</code>.
  - Generator Peak RSS: <code>6.08 -> 6.07 GiB</code> (<code>13.3x</code> reduction vs <code>80.75 GiB</code> <code>cpu_prefetch</code>, derived); KV cache <code>197.92 GiB</code> unchanged.
  - Steady pulls (2–7, slowest gen): <code>1.17–1.24 s -> 1.21–1.31 s</code> (fastest <code>0.90–1.10 -> 0.99–1.16 s</code>; first pull <code>1.34 -> 1.32 s</code>); effective 4-gen rate <code>174–184 -> 164–178 GB/s</code> (<code>44–60 -> 41–54 GB/s</code> per gen); derived midpoint speedup vs <code>cpu_prefetch</code> <code>1.575 / 1.26 = 1.25x</code>.
  - Blocking pull <code>0</code>; trainer blocking <code>111–139 -> 111–167 ms</code> (<code>0.10–0.13 -> 0.11–0.16 s</code>); full-step tok/s <code>9.6k -> 8.7k</code> (<code>forward_backward 30.2–37.4 -> 32.6–37.2 s</code>, rollout <code>33–139 s</code>).

<b>Not disclosed / boundaries</b>:

- Quantized parameter transport support is explicitly deferred/rejected in <code>#6656</code>.
- Multi-node scaling beyond 4 generators and delta-sync numbers (<code>#6799</code>/<code>#6803</code> stacked on top) are not measured here.
- A single tensor with <code>row_nbytes > gpu_staging_nbytes</code> (<code>1 GiB</code>) raises <code>ValueError</code>.

## Public resources

- Primary PRs: [pytorch/torchtitan#6656](https://github.com/pytorch/torchtitan/pull/6656) (merged 2026-12-16, commit <code>d51aa52</code>) and [pytorch/torchtitan#6237](https://github.com/pytorch/torchtitan/pull/6237) (merged 2026-12-16, commit <code>4161f73</code>)
- Architecture doc & implementation: <code>torchtitan/rl/transport/MODEL_STATE_DICT_TRANSPORT.md</code>, <code>torchtitan/rl/transport/model_state_dict.py</code>, <code>torchtitan/rl/transport/_double_buffered_reader.py</code>

## Relationship to existing entries

- Extends GPU-direct RL weight-sync transport alongside <mention url="https://app.notion.com/p/42295647fb2a8192ba1be43d553c4b9d">Expert-stacked M2N refit for MoE (one EP-sharded [E, *shape] reshard per expert family + strided-GLU packed specs + split communicators by default; Megatron-Core NCCLM2NCopyService)</mention>, contrasting NIXL one-sided chunk-streamed pulls (<code>DoubleBufferedReader</code>) against Megatron-Core NCCL M2N expert-stacked push resharding.
- Shares the theme of eliminating host-RAM pressure without starving GPU HBM with <mention url="https://app.notion.com/p/42195647fb2a8176aa1ffd503a6ae0db">Zero-copy Adam moments in pinned host memory (fused AdamW reads/writes host-aliased exp_avg/exp_avg_sq in place over the host link; TorchTitan moment_cpu_offload_fraction)</mention> and <mention url="https://app.notion.com/p/42895647fb2a81d08297f69f55293a77">Head-chunked CP linear attention + in-place SwiGLU backward for long-context peak memory (chunk_heads runs GDN/KDA on contiguous key-head groups as strided views; FusedSwiGLU writes d(gate_up) over the dead gate_up; TorchTitan num_head_chunks)</mention>, bounding generator host RSS at <code>6.07 GiB</code> while preserving <code>197.92 GiB</code> KV cache.

## Research follow-ups

- [ ] Evaluate stacked delta-sync PRs (<code>#6799</code> / <code>#6803</code>) built on top of <code>DoubleBufferedReader</code> to measure pull latency below <code>~1.2 s</code> when only updated parameters/ranks are transferred.
- [ ] Profile <code>gpu_staging_nbytes</code> sweeps (<code>512 MiB</code> vs <code>1 GiB</code> vs <code>2 GiB</code>) on MoE models with <code>NGramTable</code> (<code>12–48 GiB</code>) and multi-node >4 generators.
- [ ] Investigate support for packed/quantized FP8 RL rollout weight transfers through <code>DoubleBufferedReader</code> without host staging.

## Papers & slides

Companion USENIX-style talk deck (27 logical slides / 31 PDF pages, 18 custom SVG architecture/workflow diagrams + 4 measured matplotlib charts, with Chinese speaker notes):

- <b>Story arc (Plot P2+P5)</b>: Shows that on-policy RL weight sync neither needs an <code>80.75 GiB</code> host-memory copy (<code>cpu_prefetch</code>) nor group-sized GPU buffers (<code>2 x max(load_group)</code>). By decoupling RDMA chunking from FSDP <code>load_groups</code> in <code>DoubleBufferedReader</code>—splitting contiguous and strided reads safely between <code>row_nbytes</code> boundaries across two fixed <code>1 GiB</code> GPU buffers—generator Peak RSS drops <code>13.3x</code> (<code>80.75 -> 6.07 GiB</code>), staging stays capped at <code>2.00 GiB</code>, and 27B weight pulls run at <code>1.21–1.31 s</code> (<code>164–178 GB/s</code>) with <code>0 ms</code> blocking.
- <b>GitHub Deck Folder</b>: [2026-12-25-torchtitan-double-buffered-gpu-fetch (branch survey/2026-12-25)](https://github.com/wang-zerui/pretraining-landscape-decks/tree/survey/2026-12-25/decks/infra/2026-12-25-torchtitan-double-buffered-gpu-fetch)

<file source="notion-file-block://44195647-fb2a-81f5-b2ed-ec5d8ddb37d2/41f10041-faf4-480f-9a88-4a0d59e62401?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-25-torchtitan-double-buffered-gpu-fetch.pptx" />

<pdf source="notion-file-block://44195647-fb2a-8169-8935-f3cbfee5a7cc/171b64e5-57bf-4720-98d9-9047f88cfae4?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=2026-12-25-torchtitan-double-buffered-gpu-fetch.pdf" />

<image source="notion-file-block://44195647-fb2a-8145-b75a-c863e467c1ef/340c7c80-3bee-4640-9312-96f244101ca8?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_01_hook_rl_sync.svg">
On-policy RL weight sync pipeline from trainer to generators
</image>

<image source="notion-file-block://44195647-fb2a-812f-b114-d3014926bea6/b7be5370-cb6b-4aaa-ad19-ed6494476fd6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_02_bg_transport.svg">
ModelStateDictTransport trainer staging and generator group load
</image>

<image source="notion-file-block://44195647-fb2a-8156-a5b0-c9dee6dce79f/9b68ab3b-1437-4095-ae48-29c065befdc9?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_03_toy_groups.svg">
Running example load groups (g0/g1/g2), NGramTable extreme, and row\_nbytes split rules
</image>

<image source="notion-file-block://44195647-fb2a-8145-b626-ef434b3a416f/2cba2336-eefa-4750-8217-07ecaf07651c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_04_suitor_cpu.svg">
Suitor 1: cpu\_prefetch host-pinned copy (80.75 GiB RSS)
</image>

<image source="notion-file-block://44195647-fb2a-817e-a139-e6b3a4a6a1ac/03261b48-dc76-400d-b9f7-00e33a0a9ad6?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_05_suitor_sync_gpu.svg">
Suitor 2: Per-group synchronous GPU fetch #6147 (3.6-4.1 s pull)
</image>

<image source="notion-file-block://44195647-fb2a-8163-a213-cc13c53337cc/bec4338a-2d30-4df1-abfc-84c2a8c72aec?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_06_suitor_group_buf.svg">
Suitor 3: Group-sized double buffering #6237 (2 x max load group OOM risk)
</image>

<image source="notion-file-block://44195647-fb2a-819a-a8cc-fd7b592685c1/860ed458-f1e2-4c37-b0ff-4ed554ae11ce?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_07_villain_coupling.svg">
Root cause: coupling physical RDMA staging buffers to logical FSDP load groups
</image>

<image source="notion-file-block://44195647-fb2a-81b7-90a8-ed11eed72f34/de73a46d-66e8-4854-a2ef-1beb37ef09da?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_08_dark_dilemma.svg">
Design dilemma: group-sized staging vs breaking oversized reads
</image>

<image source="notion-file-block://44195647-fb2a-8125-8152-ecaae8b0bc32/35e8d18d-5e58-4c20-b62a-4eae3f735bc5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_09_insight.svg">
Core insight: chunk-streamed 2 x 1 GiB double buffering decouples groups from chunks
</image>

<image source="notion-file-block://44195647-fb2a-81a6-86f9-fe484b9a5d7c/d9915ef8-27d8-41bc-a407-948cb970a116?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_10_overview.svg">
ModelStateDictTransport + DoubleBufferedReader end-to-end architecture
</image>

<image source="notion-file-block://44195647-fb2a-812b-8a58-e1160aae9983/b2007a1b-998b-46e3-bf3c-10e14c4e413e?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_11_q1_problem.svg">
Challenge 1: bypassing host RAM without evicting 197.92 GiB KV cache or racing allocator
</image>

<image source="notion-file-block://44195647-fb2a-81b2-9aed-e55b382cb270/7563f9c1-13bc-48d4-a22c-5f4098f2560c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_12_q1_mech.svg">
Mechanism 1: pass-scoped buffer allocation, current\_stream sync, and release after copy
</image>

<image source="notion-file-block://44195647-fb2a-8135-ba00-dd5798d74798/8d62ea8e-66ff-4690-905f-91b5716a7888?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_13_q2_problem.svg">
Challenge 2: splitting oversized g1 and strided row-parallel FSDP+TP tensors
</image>

<image source="notion-file-block://44195647-fb2a-81c2-85d1-e873c0055224/1561f3d4-fa7a-491a-b52a-c8d9f370926c?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_14_q2_straw.svg">
Strawman rejected: aligning RDMA chunk boundaries to FSDP load groups
</image>

<image source="notion-file-block://44195647-fb2a-8121-ae6f-d0b82ba5bc48/0da2e81d-981c-4804-a22e-22877d4ea9e0?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_15_q2_mech.svg">
Mechanism 2: row\_nbytes-safe 16B-aligned chunk packer and \_Part slice emission
</image>

<image source="notion-file-block://44195647-fb2a-81e5-b0d6-fb31c3ba07ce/171b898c-8639-4069-a3a8-6d58dde490d5?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_16_q3_problem.svg">
Challenge 3: async copy\_ overwrite hazards, cross-call chunks, and RDMA timeout UAF
</image>

<image source="notion-file-block://44195647-fb2a-81d6-b41c-d815ab85e4c8/1f165226-f3e4-4d9a-9e46-5962e3b8aeba?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_17_q3_mech.svg">
Mechanism 3: ping-pong \_land() with Event sync, group cursor pause, and \_failed fence
</image>

<image source="notion-file-block://44195647-fb2a-8157-9621-c1a122ab43c6/f653963b-636f-4daf-8619-8f0816c80990?space_id=571e643b-3fb0-4f50-8eea-16d5532acf87&name=d2_18_together.svg">
End-to-end 3-chunk pipeline across RDMA NIC, GPU copy, FSDP all-gather, and staging HBM
</image>
</content>
</page>

<parent-data-source-schema url="collection://ca8e198a-c473-4a1e-9548-62b56f47ff92">
The SQLite table definition for this page's parent data source. Use these column names and option values to set this page's properties, create sibling pages, or query the data source.
Rows mode can also query it: it takes structured filters and sorts, returns up to 100 rows, and keeps mentions, links, and formatting in property values.
Some columns or options are omitted. Fetch collection://ca8e198a-c473-4a1e-9548-62b56f47ff92 for the full schema.
<sqlite-table>
CREATE TABLE IF NOT EXISTS "collection://ca8e198a-c473-4a1e-9548-62b56f47ff92" (
	url TEXT UNIQUE,
	createdTime TEXT, -- ISO-8601 datetime string, automatically set. This is the canonical time for when the page was created.
	"Category" TEXT, -- one of ["Attention & Long Context", "MoE & Routing", "Model Shape & Depth Scaling", "Optimizer & Stability", "Low-Precision & Quantization", "Parallelism Strategy", "Expert-Parallel Communication", "Comm/Compute Overlap", "Memory & Offload Scheduling", "Attention Kernels", "GEMM & MoE Kernels", "Kernel Fusion & Runtime", "Frameworks & Platform Stacks"]
	"Layer" TEXT, -- one of ["Model Architecture", "Training Infra", "Architecture × Infra Co-design", "Inference Infra"]
	"Granularity" TEXT, -- one of ["Technique", "Library / Framework (container)"]
	"Reference" TEXT,
	"Impact / Measured Results" TEXT,
	"Core Mechanism" TEXT,
	"Source" TEXT, -- JSON array with zero or more of ["Megatron-LM / MCore", "TransformerEngine", "DeepEP", "DeepGEMM", "HPC-Ops", "VeOmni", "Kimi K2", "Kimi K3", "GLM-4.5", "GLM-5 series", "DeepSeek V3.2", "DeepSeek V4", "MoonEP", "MagiAttention", "MAGI-1", "Step 5 Preview", "Instella-MoE", "DeepInfer", "TorchTitan", "Reflection Beam"]
	"Maturity" TEXT, -- one of ["Production-proven at scale", "Open-source available", "Newly proposed / early"]
	"Parent Library / Framework" TEXT, -- JSON array of page URLs relating to collection://ca8e198a-c473-4a1e-9548-62b56f47ff92 data source, you must "fetch" collection://ca8e198a-c473-4a1e-9548-62b56f47ff92 to query this column
	"Technique" TEXT
)
</sqlite-table>
</parent-data-source-schema>
