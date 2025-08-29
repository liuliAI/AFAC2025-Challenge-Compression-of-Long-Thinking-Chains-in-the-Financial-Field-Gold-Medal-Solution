# 基于多阶段压缩与自一致性偏置解码的思维链优化框架

## 项目简介

本项目是**AFAC2025金融智能挑战赛冠军解决方案**，提出了一种创新的**多阶段压缩与自一致性偏置解码的思维链优化框架**。该框架通过三阶段思维链压缩技术和自一致性推理优化，在仅有100条A榜测试数据的极端条件下，实现了对Qwen3-4B模型的高效微调，在思维链显著压缩的同时且保证了金融问答任务的准确性和泛化能力。

## 核心创新点

### 1. 多阶段思维链压缩技术
- **Token-Budget压缩**：基于二分搜索的最优token预算分配
- **TokenSkip压缩**：基于重要性评分的冗余token修剪
- **潜空间推理压缩**：高维隐藏状态的语义总结

### 2. 多教师多样性蒸馏
- 集成DeepSeek-V3、R1、GPT-4三大教师模型
- 15次推理构建高质量金标数据集
- 确保复杂金融问题的准确率

### 3. 双重数据增强策略
- **Self-Instruct自动化生成**：基于种子数据的上下文学习
- **Benchmark集成**：整合FinEval、FinanceIQ、FINBenchmark三大权威数据集
- **ROUGE-L去重与质量过滤**：保证数据多样性和质量

### 4. 自一致性偏置解码
- **多温度交叉推理**：5种温度设置+5种提示词组合
- **Logit偏置干预**：抑制冗余符号token，进一步压缩思维链
- **Bo5机制**：提升最终答案的稳定性

## 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                    数据集构建阶段                              │
├─────────────────┬───────────────────┬───────────────────────┤
│ 金标蒸馏        │ 数据增强          │ 多阶段压缩            │
│ (多教师模型)    │ (Self-Instruct)   │ (Token-Budget)        │
│                 │ (Benchmark集成)   │ (TokenSkip)           │
│                 │                   │ (潜空间推理)          │
└─────────────────┴───────────────────┴───────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    模型微调阶段                              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  Qwen3-4B + LoRA微调 (仅1%参数)                      │   │
│  │  - lora_rank: 32                                   │   │
│  │  - lora_alpha: 64                                 │   │
│  │  - learning_rate: 3e-4                             │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    推理优化阶段                              │
├─────────────────┬───────────────────┬───────────────────────┤
│ 自一致性推理    │ 偏置解码          │ Bo5机制           │
│ (多温度采样)    │ (Logit干预)       │ (答案聚合)            │
└─────────────────┴───────────────────┴───────────────────────┘
```

## 核心算法详解

### 1. 金标蒸馏 (Golden Label Distillation)

```python
# 多教师模型集成
teachers = ["DeepSeek-V3", "R1", "GPT-4"]
for teacher in teachers:
    for i in range(5):  # 每个模型推理5次
        predictions.append(infer(teacher, question))
golden_labels = union_all_predictions(predictions)
```

### 2. Self-Instruct数据增强

```python
# 基于上下文学习的自动化数据生成
def self_instruct_generate(seed_data, k=3):
    examples = random.sample(seed_data, k)
    prompt = create_generation_prompt(examples)
    new_question = llm_generate(prompt)
    
    # ROUGE-L去重
    if rouge_l(new_question, existing_data) < 0.7:
        return new_question
    return None
```

### 3. 三阶段思维链压缩

#### 阶段1: Token-Budget压缩
```python
def token_budget_compression(cot, max_tokens=1024):
    # 二分搜索最优token预算
    left, right = 256, max_tokens
    while left <= right:
        mid = (left + right) // 2
        compressed = compress_to_budget(cot, mid)
        if can_solve_question(compressed):
            right = mid - 1  # 尝试更小预算
        else:
            left = mid + 1   # 需要更大预算
    return optimal_budget
```

#### 阶段2: TokenSkip压缩
```python
def tokenskip_compression(cot, skip_rate=0.3):
    # 基于重要性评分修剪token
    importance_scores = calculate_token_importance(cot)
    threshold = np.percentile(importance_scores, skip_rate * 100)
    compressed = [token for token, score in zip(cot, importance_scores) 
                  if score >= threshold]
    return compressed
```

#### 阶段3: 潜空间推理压缩
```python
def latent_reasoning_compression(cot):
    # 在高维潜空间中进行语义总结
    hidden_states = model.encode(cot)
    summary = attention_pooling(hidden_states)
    return summary
```

### 4. 自一致性偏置解码

```python
# 多温度交叉推理
temperatures = [0.1, 0.35, 0.8, 1.5, 2.0]
prompts = [prompt1, prompt2, prompt3, prompt4, prompt5]

# Logit偏置设置
banned_tokens = ["**", "\n", "→", "好的"]
logit_bias = {token_id: -100 for token in banned_tokens}
```

## 快速开始

### 环境准备

```bash
# 克隆项目
git clone [项目地址]
cd 代码

# 安装依赖
pip install -r requirements.txt

# 关键依赖版本
torch==2.0.1
transformers==4.30.2
peft==0.4.0
rouge==1.0.1
openai==1.55.1
```

### 数据准备

```bash
# 1. 准备基础数据集
python self-instruct_final.py \
    --input input3.csv \
    --output self-instruct-output.csv \
    --num_questions 1000

# 2. 合并多源数据
python all_train.py

# 3. 三阶段压缩处理
python latent_cot.py  # 潜空间压缩
python ds2cot.py      # 数据格式转换
```

### 模型微调

```bash
# 使用LLaMA-Factory进行LoRA微调
cd LLaMA-Factory-main
python src/train.py \
    --model_name_or_path Qwen3-4B-Chat \
    --do_train \
    --dataset all_train_cot3 \
    --finetuning_type lora \
    --lora_rank 64 \
    --lora_alpha 128 \
    --learning_rate 5e-4 \
    --output_dir output/qwen3_4b_lora_sft3
```

### 推理部署

```bash
# 启动推理服务
python infer.py \
    --model_path output/qwen3_4b_lora_sft3 \
    --input_file input3.csv \
    --output_file output6.csv \
    --use_self_consistency true
```

## 项目结构

```
代码/
├── LLaMA-Factory-main/          # 微调框架
├── TALE-main/                   # Token-Budget压缩
├── TokenSkip-main/              # TokenSkip压缩
├── 数据集与预处理/               # 原始数据集
│   ├── AFAC2025-三/
│   ├── FINBenchmark/
│   ├── FinanceIQ/
│   └── fineval/
├── all_train.py                 # 数据合并脚本
├── self-instruct_final.py       # 数据增强核心
├── latent_cot.py               # 潜空间压缩
├── ds2cot.py                   # 数据格式转换
├── infer.py                    # 推理主程序
├── dpsk.py                     # 多教师蒸馏
├── te.py                       # 评估工具
└── requirements.txt            # 依赖配置
```

## 🔬 实验配置

### 关键超参数

| 参数 | 值 | 说明 |
|------|----|------|
| lora_rank | 32 | LoRA秩大小 |
| lora_alpha | 64 | LoRA缩放因子 |
| learning_rate | 3e-4 | 学习率 |
| batch_size | 16 | 批次大小 |
| max_length | 2048 | 最大序列长度 |
| temperature | [0.1, 0.35, 0.8, 1.5, 2.0] | 采样温度 |

### 硬件需求

- **GPU**: NVIDIA A100 80GB × 1
- **内存**: 32GB RAM
- **存储**: 100GB 可用空间
- **训练时间**: 约3小时

## 贡献指南

我们欢迎社区贡献！如果您想参与项目，请参考以下步骤：

1. Fork本项目
2. 创建功能分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 许可证

本项目采用MIT许可证 - 查看 [LICENSE](LICENSE) 文件了解详情。

## 联系方式

- **项目主页**: [GitHub Repository](https://github.com/liuliAI)
- **技术问题**: 提交Issue
- **合作咨询**: [liujiqiang9@qq.com]

## 致谢

- 感谢AFAC2025主办方提供比赛平台
- 感谢Qwen团队开源优秀的基础模型
- 感谢LLaMA-Factory团队提供便捷的微调框架
- 感谢所有开源数据集的贡献者

---

**如果本项目对您有帮助，请给我们一个Star！**