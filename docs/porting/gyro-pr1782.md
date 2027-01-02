# 上游 PR #1782 重移植参考（Gyro APR trellis 专家 + Hadamard 折叠）

这是下次上游更新后把 PR #1782 重新移植到本 fork 的参考文档。它记录了移植改动了什么、第一轮
遇到的每个冲突和修法、移植之后的转换器改动，以及转换并验证 Gyro-S pack 的确切配方。动手前
先读完；第一轮的失败大多是 fork 特有的，这里逐条列出，免得重新发现一遍。

## 离线依据（source of truth）

- PR：`jesdga95/basalt#1782`，"gyro: APR trellis experts (ggml 144-149) and the folded
  layer, for the Gyro-S, M and L packs"，作者 BleynChannel。已关闭未合并；base
  `65d473503`，head `e9e602ecc`（分支 `gyro-squashed-pr`），14 个提交，56 个文件，
  +3854/-86。
- 完整 diff 已随本文件提交为 `docs/porting/pr1782.diff`。即使 PR 从 GitHub 消失，这个文件
  加上下面的移植提交就是全部所需：用 `git apply --3way` 把 diff 打到新上游上，再按
  "第一轮遇到的问题"一节的修法逐条应对新树提出的冲突。
- 第一次移植本身就在本分支上：`d19659f7b`（应用 diff）到 `b0e4c623b`（本文档）。
  `git show d19659f7b` 是第一轮解决完的结果，也是每个冲突如何收口的最快参考。
- PR 正文（评审轮）记录了四项属于 diff 本身的修复：`iq_kernels_multi.cuh` 里 IQ1
  stage-grid 分支缺 return、`experts.hadamard` 改为单点读取（`expert_layout.cpp`）、layout
  用 `shared_ptr` 持有符号向量（第二次加载曾使其悬空）、各模型自己的 layout 读取器
  （glm5next、deepseek41、hy4flash）在头部拒绝 layout v9。

## PR 加了什么

- ggml 类型 144-149：APR trellis 专家编码 `TQ2_T`、`TQK6`、`TQK7`、`TQP5`、`TQP6`、
  `TQP7`（每块 128 个权重：一个 fp16 scale + 64 步 K 位 trellis，每步的 15 位状态哈希进
  2048 点的 fp16 码本）。
- 块 Hadamard 折叠：Gyro GGUF 把每个专家权重按每 `b` 个输入列存为 `W diag(s) H_b^T`。pack
  把变换放进 `experts.hadamard`（由源文件的 `prism.hadamard.*` 元数据写出），
  `experts.layout` 升到版本 9。
- CPU 内核（标量 / AVX2 / AVX512，`src/kernels/cpu/tq_*.cpp`、`hadamard.cpp`）和 CUDA 内核
  （`iq_kernels_vecdot.cuh`、`tq_lut_i8.cuh`，以及 `iq_kernels*.cuh` 里的 trellis 路径）。
- 转换器的 `hadamard_text`（`tools/convert/model_sections.py`）和 `tools/gguf_reader.py`
  里的 trellis 类型。

第一次移植是 `gyro-port` 分支上的提交 `d19659f7b`（60 个文件，+4147/-91），用
`git apply --3way` 打在 fork 的 main 上。

## fork 的分歧点（冲突来源）

fork 搬走或删掉了上游仍在引用的东西。第一轮里每一项都造成了冲突或构建失败：

1. **fork 的文件搬移。** `gguf_file.cpp`、`iq_mmvq.cu`、`iq_kernels_dequant.cuh`、
   `long_compiles.cmake`、`parse_experts_layout` 的路径/内容与上游不同。解决原则是两边都
   留：fork 的结构加上 PR 的新增。
2. **格式表。** fork 有自己的 Q1_0 / IQ4_NL 格式表；PR 的类型表要并进去，不能替换。
3. **工作流。** fork 删过仅上游有的工作流（`3dd049626`、`134b43880`），而工具测试要读其
   中几个。从 `134b43880^` 恢复 ci.yml 及 review、community-review、community-sync、
   ui-screenshot、pr-labels、close-inactive、community、release-discord（提交
   `9a8287e9c`）。`release.yml` 和 `package.yml` 是 fork 自己的。
4. **lint 门槛。** fork 的 lint 跑 `tools/check_platform_boundary.sh` 和
   `tools/check_file_lines.py`。既有违规进 allowlist：`tools/platform_boundary.allow`
   （2 个文件）和 `tools/file_lines.allow`（11 个文件）；计数只许减不许增。PR 的新文件必须
   直接通过。
5. **上游 #4969 删了 `native_grouped_set_mma_hint`。** fork 还在调用；调用已移除（提交
   `72e1bce93`）。
6. **ci.yml 顺序。** fork 让 `build-test` 和 `build-single-model`
   `needs: [changes, lint]`，lint 失败就跳过 240 分钟的矩阵。

## 第一轮遇到的问题及修法

`d19659f7b` 之后 CI 一波接一波地失败；每波的症状、原因、修法：

**lint 波（`d19659f7b` 那轮）：**
- 平台边界：两个既有 fork 文件触发 `check_platform_boundary.sh`（session_write 的
  WorkingSetCopy 守卫、expert_tier_grow_test 的 Windows 文件锁）。加进
  `tools/platform_boundary.allow`（`f98d80d98`）。
- 文件长度：十一个超限文件，是被删的 ci.yml 从没查过的旧账。新建
  `tools/file_lines.allow` 并让 `check_file_lines.py` 支持它；计数只减不增（`780ce1c55`）。
  检查还要容忍 allow 文件缺失（测试的临时树里没有），Web UI 测试的 `drawHw` 从
  `eng.commit` 读构建提交，因为其 VM 里裸 `commit` 未定义（`1a340acbb`）。

**工作流波：** fork 删了仅上游有的工作流，但 `tools/test_community_*` 和
`test_llm_review` 要读它们。从 `134b43880^` 恢复 ci.yml 及 review、community-review、
community-sync、ui-screenshot、pr-labels、close-inactive、community、release-discord；
build-test 和 build-single-model 挂到 `needs: [changes, lint]`；moe_fp4_ada_test.cpp 的
测试体在 main 里被 `BASALT_CUDA_CC >= 100` 跳过时也要跳过，否则 Arm 和单模型构建报
-Werror=unused-function（`9a8287e9c`）。

**编译波 1（恢复的 CI 暴露的四个错误，`b9f871b6c`）：**
- 冲突解决时 `iq_kernels_quant.cuh` 丢了 `swiglu_entries_kernel` 的收尾花括号。
- `iq_kernels_vecdot.cuh` 和 `iq_mmvq.cu` 需要 `ggml_common_tq.h` 才有 trellis 块类型。
- `mid_chain.cu` 的 split mbarrier 初始化在 `hc_fused_prims.cuh` 里。
- mistral5 和 qwen4exp parity 测试的两处 -Werror 小毛病。

**测试波（`4395d8ea4`）：** 并发测试读了两次 /metrics——wait_for 和断言——中间一次快的
slot 交接把排队请求挪成了 answering。测试的意图是"后来的请求在系统生成时等待"，不是它的
精确子状态；改为断言这一点。

**编译波 2（重复定义，`e5d60d5d0`）：** PR 把 `swiglu_entries_kernel` 加进了
`iq_kernels_down.cuh`，而 fork 在 `iq_kernels_quant.cuh` 里已有一份；只有
`iq_kernels.cu` 调用它，删掉 down.cuh 那份。`iq_kernels_vecdot.cuh` 和
`iq_kernels_multi.cuh` 需要 `tq_lut_i8.cuh` 才有 `tq_lut_i8`/`TQ_LUT_I8_SCALE`。

**编译波 3（GCC 13 / nvcc 13 打在 fork 自己的代码上，`72e1bce93`）：**
- `u8path` 在 GCC 13 上弃用：`fs::path` 直接收窄字符串。
- PR 的 `native_grouped_set_mma_hint` 调用早于上游 #4969（该 hint 已删，内核自己判断）——
  删调用。
- `hc_fused_kernel.cuh` 的 tag 只在 router 部分存在，`attn_mma.cu` 的 `kCodes` 在部分变体
  里没人读：给不用的变体做标记。

**编译波 4（CC>=90 与 -Werror，`9dd16a71a`）：**
- `qsa_prompt_union.cu` 在所有架构上都点名 Ada 专用的 i8 内核及其共享内存：给 else 分支
  补 stub。
- `hc_fused_kernel.cuh` 的 `rt_ph` 只在 router 部分存在。
- `attn_mma.cu` 的 `kCodes`：用 static_assert 在读它的变体里消费掉。
- `memory_plan_test.cpp` 的 ExpertLayer 聚合初始化漏了 PR 新加的 layout 成员。

**最后一个（`14e48ecc0`）：** hash 被编译掉时 frozen lambda 的 `what` 参数也没人用——
`(void) want;` 旁边补 `(void) what;`。

下次还会出现的失败类别：**GCC 13 -Werror 下的未用参数**（void 掉）、**CC>=90 守卫**（fork
的代码在 sm_89 上也编）、**重复定义**（PR 和 fork 各加了同一个内核）。CI run 53261769402
是 15/17，只挂两个 ubuntu build-test 和 mistral5；`14e48ecc0` 把它带到 18/18。

## 移植之后：转换器改动

- `bb34f992b` `tools/convert/model_sections.py` 的 `check_split`：一份 GGUF 文件全都不带
  `split.count` 的模型，就是横跨这些文件的一个模型（Agention 编码器把主干和 PLE 表写成两
  个文件，不带 split 元数据）。没有它，两个 `--gguf` 会报 "does not declare itself shard
  1 of 2"。

## 打包工作流

- `73e5c2f72` `.github/workflows/package.yml`：仅 dispatch，把任意 ref 构建成 sm_89 发布归
  档（配置与 `release.yml` 相同：全模型、无测试、`CMAKE_CUDA_ARCHITECTURES=89`）并上传。
  dispatch 要求文件在默认分支上存在；仅含工作流的提交已 cherry-pick 到 main（`950d3ca04`）。

## 转换配方（Gyro-S，已验证）

源：`E:\Strata\Models\models\gyro-Gyro-S\`——noPLE GGUF、PLE IQ4_NL GGUF、mmproj GGUF，以及
`DFlash2\`（incoai/Qwen3.8-Flash-Next-DFlash2：model.safetensors + config.json）。

```sh
# 1. 转换（两个 GGUF 是一个模型的两个文件；--compat-bf16 必需：量化的 hc_* 投影不是原生格式）
python tools/convert/convert.py \
  --gguf Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf \
  --gguf Qwen3.8-Flash-Next-PLE-IQ4_NL-GyroS.gguf \
  --mmproj mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --compat-bf16 --out Qwen3.8-Flash-Next-Gyro-S.basalt

# 2. 挂 dflash2 drafter（hc-mean：它按四条 hyper-connection 流的均值训练；
#    --drafter-hc-mean 只能配 --into 用）
python tools/convert/convert.py \
  --drafter DFlash2 --drafter-hc-mean \
  --into Qwen3.8-Flash-Next-Gyro-S.basalt --undo-dir undo

# 3. 对源验证
python tools/convert/convert.py --verify Qwen3.8-Flash-Next-Gyro-S.basalt \
  --gguf Qwen3.8-Flash-Next-Gyro-S-TQ1_0-noPLE.gguf \
  --gguf Qwen3.8-Flash-Next-PLE-IQ4_NL-GyroS.gguf \
  --mmproj mmproj-Qwen3.8-Flash-Next-BF16.gguf
```

结果：16 段、62,220,262,445 字节；verify 比对 1224 个张量、0 差异、每段 sha256 ok，耗时
117 秒。pack 带 `experts.hadamard`（layout v9）和 `dflash2` 段（hc-mean 舍入后 546 MB）。

## 运行期预期警告（不是错误）

- "the device-planned MoE tail is off: an expert format the kernels do not cover"——trellis
  专家不在该路径覆盖内；Gyro pack 的既定行为（`docs/precision/qwen38-flash-next.md`）。
- "dynamic vision: CUDA0 expert cache holds N MiB, M MiB needed for 16384 image tokens"——
  大图按每段至多 6655 token 分块过视觉编码器。

## CI 事实

- runner 无 GPU：构建为 sm_120（x64）/ sm_121（Arm64），只跑 `cpu` 标签的测试；CUDA
  13.0.2，Linux 上 GCC 13 带 -Werror。
- `ci-ok` 是必需检查；它汇总 changes、lint、build-test（4 个 OS）和 build-single-model
  （每个内置模型一个 job）。
- sm_89 的可执行包来自 `package.yml`（windows-x64），不是 CI 的构建。
