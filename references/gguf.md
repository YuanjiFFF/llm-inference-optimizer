# GGUF 转换后检查

对 GGUF 文件单独检查头部。保留源权重和转换参数，先核对转换器实际采用的字段语义，再做前向验证。命令从项目目录执行。

```bash
python3 -B "$SKILL_DIR/scripts/gguf_info.py" --self-test
python3 -B "$SKILL_DIR/scripts/gguf_info.py" model.gguf --config project/model/config.json
```

- 支持小端 GGUF v3 单分片常规模型。输出张量数、实际存储类型计数、架构摘要、专家数及每次选择数、倍率和范围检查结果。不打印路径、张量名、词表、聊天模板或任意文本。未列出的架构名显示为 unlisted。
- 从完整张量目录末尾按对齐要求计算数据起点。偏移相对于该起点。按维度乘积和每元素字节数核验 F32、F16、BF16、F64 以及常见整数类型的文件范围与重叠。检测重复名称、重复起点、越界和未对齐。已识别但不计算长度的类型只查起点，此时 ranges_verified 为 false，unverified_tensors 给出未查完整范围的张量数。块量化需另按对应版本的块布局核验。
- 可选配置核验仅支持同名 granite 或 granitemoe。config_audit 中 matched、mismatched、skipped 分别列出匹配、不同、缺字段而跳过的项目。整数精确比较，浮点允许百万分之一的相对舍入差。架构不一致、未建立字段映射或没有可比字段时标记 not_comparable。仅比较实际存储的数字，确认当前转换器沿用相同映射后再解释差异。
- 对 Granite，expert_count 和 expert_used_count 分别核对 num_local_experts 和 num_experts_per_tok。attention.scale、embedding_scale、residual_scale 分别核对对应的 multiplier。logit_scale 对照 logits_scaling。在本次核对的 llama.cpp Granite 实现中，后者是输出的除数。换版本时从 conversion/granite.py 追到 src/models/granite-moe.cpp 的元数据加载，并沿 models.h 中的图别名核实 granite.cpp 里的实际运算，不能仅凭名称判断乘除方向。
- 退出码 0 表示头部可解析且没有已知对照冲突。仍须检查未核验范围、跳过字段和不可比提示。1 表示可比字段存在差异，2 表示输入无效、格式超出支持范围或文件不可读。头部上限 64 MiB，最多 10 万个张量、65536 个元数据键。允许 1～4 维张量、最多 64 字节的常用 ASCII 张量名。更大的模型、嵌套数组或特殊命名需要其他读取器。
- 该检查不会执行模型或读取张量值。源权重声明 BF16、转换结果 F32 时，分别记录原始存储、实际文件类型和内核运行精度。另查每个专家的重排、切片与门控顺序。固定输入后比较选中专家、实际系数、层输出和最终 logits，再自由生成核对答案。

## 启动时自动识别

启动检查可以发现含 GGUF 文件的候选模型目录。选定目录后直接检查其中非隐藏的单个 GGUF 文件。仅在指定 `--headers` 时读取头部，结果在 `static.gguf.header`。同一目录的 config.json 可用于核对已支持架构的字段。多个 GGUF、软链接或扫描不完整时不自动挑选。只有 GGUF 的目录可能缺少源配置，按可读元数据开始核对，不把 GGUF 头部当成完整源模型配置。
