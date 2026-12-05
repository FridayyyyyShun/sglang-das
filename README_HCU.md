# <div align="center"><strong>SGLang HCU 0.5.18</strong></div>

> 本文档适用于 `release/20260825_v0.5.18` 分支及其 HCU 适配版本。
> 模型部署示例和硬件适配说明请参考 [HYGON-AI/inference-cookbook-das](https://github.com/HYGON-AI/inference-cookbook-das)。

> 已验证镜像：`42.228.13.241:5000/jenkins/model_test_env/sglang:0.5.18-ubuntu22.04-dtk2604-py3.10-sf_b075-20260831-0154`。该镜像使用 Torch 2.11.0、`sglang 0.5.18` 和 `sglang-kernel 0.4.6.post1`；BW1000/天龙网卡环境应优先使用带 `sf` 标识的镜像。

## sglang_hcu简介
SGLang是一个用于大型语言模型和多模态模型的高性能服务框架，旨在在从单个GPU到大型分布式集群的各种设置中提供低延迟和高吞吐量的推理，我们基于开源社区做了HCU平台的适配和针对性的优化。
其核心功能包括：快速运行时：通过RadixAttention提供高效的服务，用于前缀缓存、零开销CPU调度器、预填充解码分解、推测解码、连续批处理、分页注意力、张量/流水线/专家/数据并行性、结构化输出、分块预填充、量化（FP4/FP8/INT4/AWQ/GPTQ）和多LoRA批处理。
广泛的模型支持：支持各种语言模型（Llama、Qwen、DeepSeek、Kimi、GLM、GPT、Gemma、Mistral等）、嵌入模型（e5-Mistral、gte、mcdse）、奖励模型（Skywork）和扩散模型（WAN、Qwen-Image），易于扩展以添加新模型。与大多数Hugging Face模型和OpenAI API兼容。
强化学习和训练后主干：SGLang是一个经过验证的全球推广后端，具有原生强化学习集成，并被AReaL、Miles、slime、Tunix、verl等知名训练后框架采用。

## 使用源码编译方式安装
提供2种环境准备方式:

1. 使用 0.5.18 HCU 基础镜像，正式镜像当前基线为 Python 3.10、PyTorch 2.11.0 和 DTK 26.04（`DTK-26.04-rc4`）。如果要复现 PR HCU wheel CI，则按 workflow 使用 PyTorch 2.10.0。

2. 如果使用现有 Python 环境，请先安装与 Python、DTK 和系统架构匹配的 PyTorch 2.11.0 HCU wheel；复现 PR wheel CI 时使用 2.10.0。HCU PyTorch wheel 可从 [OpenDAS PyTorch 仓库](https://cancon.hpccube.com:65024/4/main/pytorch) 获取。安装示例：
```shell
pip install <匹配的torch-2.11.0 HCU wheel>
pip install setuptools wheel
```

### 源码编译安装
```shell
git clone https://github.com/HYGON-AI/sglang-das.git
cd sglang-das
git checkout release/20260825_v0.5.18
```
安装依赖:
```shell
pip install -r requirements_hcu.txt
```

### 源码编译安装
进入仓库根目录后：
```shell
# 编译并安装 HCU sgl-kernel
cd python/sglang/kernels/aot
python setup_hip.py install
cd ../../../..

# 方式一：构建并安装 sglang wheel
cd python
python -m build --wheel --no-isolation -Cfeatures=all_hip
pip install dist/sglang-*.whl --no-deps
cd ..

# 方式二：以 editable 模式安装源码
pip install -e "python[srt]" --no-deps --no-build-isolation
```

### 运行基础环境准备
1、使用上面所选的 Python 3.10、PyTorch 版本和 DTK 26.04 HCU 基础环境。

2、根据上面所选的 PyTorch 版本（正式 0.5.18 镜像使用 2.11.0，PR wheel CI 使用 2.10.0）、Python 3.10、DTK 26.04 和系统架构下载对应的 HCU 依赖包:
- flash_attn: [https://cancon.hpccube.com:65024/4/main/flash_attn](https://cancon.hpccube.com:65024/4/main/flash_attn)
- flash_mla: [https://download.sourcefind.cn:65024/4/main/flash_mla](https://download.sourcefind.cn:65024/4/main/flash_mla)
- lightop: [https://download.sourcefind.cn:65024/4/main/lightop](https://download.sourcefind.cn:65024/4/main/lightop)
- triton: [https://cancon.hpccube.com:65024/4/main/triton](https://cancon.hpccube.com:65024/4/main/triton)
- vllm: [https://download.sourcefind.cn:65024/4/main/vllm](https://download.sourcefind.cn:65024/4/main/vllm)

### 注意事项
+ 若使用 pip install 下载安装过慢,可添加源:-i  https://mirrors.huaweicloud.com/artifactory/pypi-public/simple

## 验证
- python -c "import sglang; print(sglang.\_\_version__)",

## 手动无人值守大模型测试

仓库提供独立 workflow `Manual HCU Unattended Model Test`（文件：`.github/workflows/hcu-manual-model-test.yml`），用于在 HCU runner 上手动启动长时间模型验证任务。它只支持 `workflow_dispatch`，不会在 `pull_request`、`push` 或 `schedule` 时自动触发，因此不属于 PR gate。

使用方式：进入 GitHub Actions，选择 `Manual HCU Unattended Model Test`，点击 `Run workflow`。GitHub 页面上的分支下拉框决定默认测试 ref；也可以通过 `test_branch` 输入分支、tag、ref 或 SHA 覆盖。默认 suite 为 `nightly-hcu-accuracy`，可通过 `suite` 改成 `nightly-hcu`、`nightly-hcu-vlm`、`nightly-hcu-4-gpu` 等已注册 HCU suite。若只跑单个文件，填写 `include_file`，例如 `test/registered/hcu/accuracy/bw1100/test_gsm8k_eval_hcu.py`。

常用输入包括：`timeout_per_file`（默认 4200 秒，沿用现有 HCU accuracy 长测配置）、`auto_partition_id` 和 `auto_partition_size`（必须成对填写）、`continue_on_error`（默认 true，表示 `run_suite.py` 内部尽量继续跑后续文件，但 workflow 仍会在最终失败时显示失败）、`runner_label`、`container_name` 和 `image`。`model_name` 会传给 `SGLANG_HCU_GSM8K_MODEL`、`SGLANG_HCU_MMLU_MODEL` 和 `SGLANG_TEST_DEFAULT_MODEL_NAME`，可用于测试其它本地模型路径，例如 `/public/opendas/DL_DATA/llm-models/vllm-gptq-models/qwen2.5/Qwen2.5-7B`。`run_suite.py` 尚无 `--model-name` 过滤参数，因此这里通过测试文件已支持的环境变量选择模型。

快速验证其它模型时，可填写 `model_name`，并将 `eval_num_examples` 设为较小值（例如 `10`）；也可用 `include_file` 只跑 `test/registered/hcu/accuracy/bw1100/test_gsm8k_eval_hcu.py` 或 `test/registered/hcu/accuracy/bw1100/test_mmlu_eval_hcu.py`。如模型精度阈值不同，可通过 `gsm8k_threshold`、`mmlu_threshold` 临时覆盖。`mmlu_num_threads` 默认 128，这是在 HCU runner 上手动验证过的稳定配置。

该 workflow 默认会在测试前从所选 ref 重新编译并安装 `sgl-kernel`（`rebuild_sgl_kernel: true`），避免 checkout 出来的 `sglang` 源码与镜像里预装的 `sgl-kernel` 扩展包接口不匹配。如果明确使用镜像内完全匹配的包，可手动关闭该选项。

运行结束后，可在 workflow 日志中查看测试 ref、runner label、容器名、suite、include_file、model_name、timeout、分片配置和最终执行命令。job summary 会展示本次配置和结果；artifact `hcu-manual-model-test-<run_id>` 会上传 `summary.md`、最终命令和 `run.log`。

## DeepSeek-V4.1 原生 FP8 E4M3 Indexer（可选）

低压缩比 C1/C2 Indexer 可以通过 `SGLANG_DSV41_HCU_FP8_INDEXER=1` 使用原生
E4M3FN Q/K、FP32 scale 和 FP32 logits。默认关闭，保留现有 FP4 路径。
仅支持 **gfx938**，与 `SGLANG_DSV41_HCU_INT8_INDEXER=1` 互斥。
这与主 attention 的 FP8 KV cache、FP8 权重以及 FP4 scorer 内部使用 FP8 MMAC
是不同的设置。

先在服务使用的 Python/HIP/DTK 环境中构建并安装
[LightOp FP8 Indexer 分支](https://github.com/aivictor0901-tech/lightop-new/tree/feat/fp8-e4m3-indexer-20261130)，
至少包含提交 `ca46ae5f29ac8e717621b1f13c1b8fa08e086089`。SGLang 直接调用
该分支的 `dsv41_indexer_rope_fp8`、`dsv41_gather_index_k_fp8`、
`sparse_paged_mqa_logits` 和 `mqa_logits(native_fp8=True)`；HIP 算子仍由
LightOp 构建提供，不会因更新 SGLang 源码而自动升级。

```shell
# 添加到原有 DeepSeek-V4.1 启动命令所在环境；PD 两端均需一致。
export SGLANG_DSV41_HCU_FP8_INDEXER=1
export SGLANG_DSV41_HCU_INT8_INDEXER=0
```

Q/K 从 RoPE 的 BF16 结果量化一次，scale 为 `max(amax, 1e-6) / 448`，
Q scale 折入 head weights。K 使用每页先 payload、后 FP32 scale 的布局，
每 token 为 128 字节 E4M3FN 加 4 字节 scale，共 132 字节；原 FP4 为 68 字节。
容量估算已同步调整，但这只涉及 Indexer K，并非整个模型 KV cache 都翻倍。
格式改变会改变数值结果；需要在目标模型上复测精度和服务性能。

Decode/Verify 的全量及候选评分、Prefill 的 dense/chunked 与 paged sparse
路径均按该格式分派。FP8 全量分页评分使用 LightOp 的统一 sparse API，
不传候选表，以明确选择原生 FP8 内核。旧 FP4 captured-projection 路径不用于
原生 8-bit Indexer；HCU 继续通过现有的 eager break 处理 Prefill sources。
`SGLANG_HCU_PREFILL_PAGED_SPARSE=0` 仍可关闭 Prefill sparse 优化并走 native dense。

启用 FP8 时，PD 布局标识追加 FP8 Indexer 格式，避免把同为 132 字节的 INT8
和 FP8 混用；关闭 FP8 时保留原有 FP4/INT8 布局标识。
P/D 应一起升级并使用相同设置，切换格式时重新启动服务和重新生成缓存。

```shell
# CPU 接口与分派回归
python -m pytest -q test/registered/unit/models/test_dsv41_fp8_indexer.py \
  test/registered/unit/models/test_dsv41_decode_migration.py
# gfx938 数值 smoke test（其它架构跳过）
python -m pytest -q test/registered/kernels/ops/attention/test_dsv41_hcu_fp8_indexer.py
# 完整的 LightOp 数值/图重放覆盖在其源码仓库运行
python -m pytest -q test/ci_tests/test_dsv41_fp8_indexer.py
```

接入依据：LightOp 上述固定提交的 Python API、pybind、paged scorer 和 CI 测试；
框架侧复用本仓库 `95c3a0c0b0` 的 native INT8 Prefill/Decode 路径。

## PD 分离

### Requirements

```bash
pip list | grep mooncake-transfer-engine
```

### Usage

#### Normal

**加载环境变量：**

```bash
export MC_TOPO_FILE_FORCE=./mc_topo.config
export MC_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
#export MC_IB_GID_INDEX=0 #Roce网络需要设置
```
mc_topo.config

```YAML
0000:9f:00.0 mlx5_2 hip:0
0000:57:00.0 mlx5_3 hip:1
0000:5e:00.0 mlx5_4 hip:2
0000:05:00.0 mlx5_5 hip:3
0000:e5:00.0 mlx5_6 hip:4
0000:c1:00.0 mlx5_7 hip:5
0000:cc:00.0 mlx5_8 hip:6
0000:b1:00.0 mlx5_9 hip:7
```
**DeepSeek-R1-Channel-INT8 模型示例**

##### prefill
```bash
python -m sglang.launch_server \
  --model-path DeepSeek-R1-Channel-INT8 \
  --disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9 \
  --disaggregation-mode prefill \
  --host ${prefill_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${prefill_master_ip}:5000 \
  --nnodes 1 \
  --node-rank 0 \
  --tp-size 2 \
  --pp-size 4 \
  --mem-fraction-static 0.9 \
  --attention-backend hcu_mla
```

##### decode
```bash
python -m sglang.launch_server \
  --model-path DeepSeek-R1-Channel-INT8  \
  --disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9 \
  --disaggregation-mode decode \
  --host ${decode_ip} \
  --port 30000 \
  --trust-remote-code \
  --dist-init-addr ${decode_master_ip}:5000 \
  --nnodes 1 \
  --node-rank 0 \
  --tp-size 8 \
  --mem-fraction-static 0.9 \
  --attention-backend hcu_mla \
  --dtype bfloat16 \
  --quantization slimquant_marlin
```
##### 启动路由：
```bash
python3 -m sglang_router.launch_router --pd-disaggregation --prefill http://${prefill_ip}:30000 --decode http://${decode_ip}:30000 --policy round_robin --port 30002
```
##### 验证输出结果
在另一个终端中，使用以下命令验证输出结果：
```bash
curl -X POST http://localhost:30002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "prompt": "介绍一下深度学习的发展",
    "max_tokens": 300,
    "temperature": 0
  }'
```
#### low_latency （使用deepep）
prefill部分同上面normal部分的prefill

##### decode
```bash
# deep_ep
#export ROCSHMEM_DISABLE_HDP_FLUSH=1 #xdp使用
export ROCSHMEM_GDA_NUM_QPS_DEFAULT_CTX=288
export ROCSHMEM_HEAP_SIZE=3173741824
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export DEEPEP_ENABLE_LL_DISPATCH_OPT=1
export ROCSHMEM_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
export ROCSHMEM_TOPO_FILE_FORCE=./topo.config   // 与上面文件一致

# mooncake
export MC_TOPO_FILE_FORCE=./mc_topo.config      // 与上面文件一致
export MC_ALLOWED_IBV_DEVICES=mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
#export MC_IB_GID_INDEX=0 #Roce网络需要设置
```
topo.config

```YAML
0000:9f:00.0 mlx5_2 2
0000:57:00.0 mlx5_3 3
0000:5e:00.0 mlx5_4 4
0000:05:00.0 mlx5_5 5
0000:e5:00.0 mlx5_6 6
0000:c1:00.0 mlx5_7 7
0000:cc:00.0 mlx5_8 8
0000:b1:00.0 mlx5_9 9
```
单机ep8dp2部署示例
```bash
python3 -m sglang.launch_server --model-path DeepSeek-R1-Channel-INT8 \
--disaggregation-mode decode --quantization slimquant_marlin \
--kv-cache-dtype fp8_e4m3 --host ${decode_ip} --port 30000 --trust-remote-code \
--dist-init-addr ${decode_master_ip}:5000 --nnodes 1 --node-rank 0 --dtype bfloat16  \
--tp-size 8 --dp-size 2 --mem-fraction-static 0.85 \
--moe-dense-tp-size 1 --enable-dp-lm-head \
--attention-backend hcu_mla --enable-dp-attention --moe-a2a-backend deepep  \
--ep-size 8 --deepep-mode low_latency \
--disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
```
多机ep16dp16部署示例
```bash
#node1 作为主节点
python3 -m sglang.launch_server --model-path DeepSeek-R1-Channel-INT8 \
--disaggregation-mode decode --quantization slimquant_marlin \
--kv-cache-dtype fp8_e4m3 --host ${node1_ip} --port 30000 --trust-remote-code \
--dist-init-addr ${node1_ip}:5000 --nnodes 2 --node-rank 0 --dtype bfloat16  \
--tp-size 16 --dp-size 16 --mem-fraction-static 0.85 \
--moe-dense-tp-size 1 --enable-dp-lm-head \
--attention-backend hcu_mla --enable-dp-attention --moe-a2a-backend deepep  \
--ep-size 16 --deepep-mode low_latency \
--disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9

#node2
python3 -m sglang.launch_server --model-path DeepSeek-R1-Channel-INT8 \
--disaggregation-mode decode --quantization slimquant_marlin \
--kv-cache-dtype fp8_e4m3 --host ${node2_ip} --port 30000 --trust-remote-code \
--dist-init-addr ${node1_ip}:5000 --nnodes 2 --node-rank 1 --dtype bfloat16  \
--tp-size 16 --dp-size 16 --mem-fraction-static 0.85 \
--moe-dense-tp-size 1 --enable-dp-lm-head \
--attention-backend hcu_mla --enable-dp-attention --moe-a2a-backend deepep  \
--ep-size 16 --deepep-mode low_latency \
--disaggregation-ib-device mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7,mlx5_8,mlx5_9
```

##### 启动路由：
```bash
python3 -m sglang_router.launch_router --pd-disaggregation --prefill http://${prefill_ip}:30000 --decode http://${decode_ip}:30000 --policy round_robin --port 30002
```
##### 验证输出结果
在另一个终端中，使用以下命令验证输出结果：
```bash
curl -X POST http://localhost:30002/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "prompt": "介绍一下深度学习的发展",
    "max_tokens": 300,
    "temperature": 0
  }'
```

## Known Issue
- 无

## 参考资料
- [HCU 模型部署 Cookbook](https://github.com/HYGON-AI/inference-cookbook-das)
- [README_ORIGIN](README_ORIGIN.md)
- [SGLang 上游项目](https://github.com/sgl-project/sglang)

## License

本仓库基于 [SGLang](https://github.com/sgl-project/sglang) `release/20260825_v0.5.18` 版本进行 HCU 平台适配和优化，上游项目采用 Apache License, Version 2.0。

Hygon Information Technology Co., Ltd. 对 HCU 适配、修改和新增贡献部分同样采用 Apache License, Version 2.0。

本仓库保留上游 SGLang 项目的版权声明和许可证条款，详见 `LICENSE` 和 `THIRD_PARTY_NOTICES.md`。
