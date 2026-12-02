# 学生文本编码器发布件（ARDY 蒸馏）

产物：`artifacts/student-final/`（968 MB）
生成日期：2026-11-12

## 1. 内容与校验

| 文件 | 大小 | SHA256 |
|---|---|---|
| `model.safetensors` | 942.3 MB | `6585b75e…f138f385d` |
| `head.pt` | 14.0 MB | `29b7bb07…f813bc2784f` |
| `config.json` / `tokenizer.*` | — | 与 Qwen2.5-0.5B 一致 |
| `student_encoder.py` | — | `StudentTextEncoder` 实现 |
| `README.md` | — | 用法摘要 |

完整哈希：

```
6585B75E501D2E437B4DA08FA70CC1CF21ABAB1EAF3C2252BB97F87F138F385D  model.safetensors
29B7BB07088F84C66F456FFE674596A59CA4C5111B906FEBFF6BAF813BC2784F  head.pt
```

产物构成：Qwen2.5-0.5B 基座 + LLM2Vec adapter + Stage 1 LoRA + Stage 2（IRA/OTIS）
adapter，全部已合并；`head.pt` 是 896→4096 的线性投影（`state_dict`，无包裹）。

## 2. 环境要求

- `transformers==4.44.2`、`llm2vec==0.2.3`、`torch>=2.4`、`peft>=0.13`
- 显存约 1.2 GB（bf16）
- **不能**在 ARDY 默认环境（`transformers==5.8.1`）里直接加载：双向 Qwen2 实现只存在于
  transformers 4.x。用独立进程/环境编码，再把 4096 维向量交给 ARDY。

## 3. 接入方式

**A. 直接替换编码器（同进程）**

```python
from student_encoder import StudentTextEncoder

encoder = StudentTextEncoder("artifacts/student-final")
model.text_encoder = encoder          # ARDY 的 _encode_text 期望 (B,1,4096) + [1]*B
vectors, lengths = encoder(["a person walks forward and stops"])
```

**B. 旁路服务（跨环境）**：4.44 环境跑 `StudentTextEncoder`，暴露 HTTP/gRPC；
ARDY 侧用自定义 preset 调服务。仓库里已有一个可参考的 `CachedTextEncoder`（评测用）。

**C. 离线批量**：先对 prompt 集算好 `(texts, vectors)` 的 npz，运行时查表（零依赖）。

注意：`LLM2Vec.encode` 内部固定 `batch_size=1`（batch 变化会改变 embedding）；
空 prompt 由 ARDY 自行置零。

## 4. 指标（本机/远端实测）

### 4.1 教师向量一致性（BONES-SEED 全量 prompt）

| 指标 | 值 | 说明 |
|---|---|---|
| val cos（6,195 prompts） | **0.9326** | 对待蒸馏教师向量 |
| 教师向量范数 | 131.1 | 学生 132.5，无需缩放 |

### 4.2 Kimodo 正式指标（300 条，`content/text2motion/timeline_single`）

GT 由 BONES-SEED `soma_uniform` BVH 以 `--motion_rep ardy` 重建；
教师为 bf16（CPU 编码），学生为发布件；TMR-SOMA-RP-v1 评测。

| 指标 | 教师（bf16） | 学生（torch fp32） | 学生（ONNX int8） | GT 参考 |
|---|---|---|---|---|
| TMR/t2m_sim ↑ | 0.8486 | **0.8234** | 0.7609 | — |
| R-Precision@1 ↑ | 51.0 | **37.7** | 30.3 | 79.0 |
| R-Precision@3 ↑ | 72.7 | **64.7** | 53.0 | 94.0 |
| R-Precision@5 ↑ | 79.0 | **72.0** | 59.3 | 97.7 |
| FID (gen vs GT) ↓ | 0.1176 | **0.1290** | 0.2019 | 0.0635* |
| Foot skate (height) ↓ | 0.1596 | **0.1355** | 0.1385 | 0.1515 |
| Foot contact consistency ↑ | 0.9791 | **0.9790** | 0.9748 | 1.000 |

\* `gt_text` FID，作为下界参考。

结论：文本对齐下降（R@1 -13 点），但动作质量（skate/contact）与教师持平甚至更好；
适合对语义精度要求不极端、但需要小显存/低延迟的场景。

**ONNX int8 不推荐做发布默认**：相对 torch 版 R@1 再降 7.4 点、FID 恶化 56%
（0.129 → 0.202），尽管体积小 4×。ONNX **fp32** 与 torch 逐位一致（cos 1.0），
仅 CPU 推理略慢，适合"不想装 torch"的部署。

速度（CPU，300 条 prompt 编码）：

| 后端 | 单条（热） | 300 条 | 体积 |
|---|---|---|---|
| torch | 357 ms | 47.3 s | 943 MB |
| ONNX int8 | 269 ms | 41.3 s | 489 MB |
| ONNX fp32 | — | — | 1.9 GB |

### 4.3 无 GT 的 A/B 漂移（24 prompts，5 s）

| 指标 | 值 |
|---|---|
| MPJPE（根相对） | 12.65 cm（p90 26.2） |
| 根轨迹位移差 | 24.2 cm |
| 足部接触不一致 | 11.7% |
| jerk 比（学生/教师） | 1.02 |

三组配置对比（详见 `docs/ardy_text_encoder_distillation.md` §4.5）：

| 配置 | val cos | MPJPE | 接触不一致 | jerk |
|---|---|---|---|---|
| Stage 1 | 0.9287 | 13.38 | 11.82% | 1.056 |
| Stage 2 · 5k · 重结构权重 | 0.9257 | 14.79 | 13.35% | 1.178 |
| **Stage 2 · 10k · 轻结构权重（本产物）** | **0.9326** | **12.65** | **11.70%** | **1.024** |

## 5. 复现步骤

```bash
# 1) prompt 集（127,203 条）
python distill/data/build_prompts.py --humanml3d <HumanML3D>/HumanML3D

# 2) 教师缓存（bf16，batch=1）
python distill/cache_teacher.py cache \
  --prompts distill/data/out/train.jsonl distill/data/out/val.jsonl distill/data/out/test.jsonl \
  --base <teacher-merged> --peft "" --out cache

# 3) Stage 1（3 epoch，val cos 0.9287）
python distill/train_stage1.py --student <student-merged> --epochs 3 --batch 128 --out runs/full

# 4) Stage 2（10k，1 epoch，轻权重）
python distill/train_stage2.py --limit 10000 --epochs 1 --batch 8 --grad-accum 2 \
  --w-ira 0.01 --w-ot 0.02 --lr-head 3e-5 --lr-lora 5e-6 --out runs/stage2_10k

# 5) 合并 + 打包
python merge_final.py      # 见远端 /root/autodl-tmp/ardy-eval/merge_final.py

# 6) 生成侧 A/B
python distill/eval_generation_drift.py --ref out_teacher --hyp out_student_s2b
```

## 6. 已知限制

1. **没有 GT 动作**：R-Prec / FID / MM-Dist 尚未计算。补齐需要 HumanML3D 的
   `new_joint_vecs + new_joints + texts`（约 **4–6 GB**，含镜像），或 Bones 的 GT 子集。
2. **跨环境**：见 §2，训练/推理需 transformers 4.44；ARDY 5.8.1 环境只能查表或走服务。
3. **数值**：教师缓存用 bf16 + `batch_size=1` 生成；换 dtype 需要重算缓存。
4. 学生只覆盖英文动作描述（训练集 127k 条，平均 15 词）。

## 7. 相关脚本

| 文件 | 作用 |
|---|---|
| `distill/data/build_prompts.py` | 构建去重/分组切分的 prompt 集 |
| `distill/cache_teacher.py` | 教师缓存 + 4bit 一致性门禁 |
| `distill/train_stage1.py` / `losses.py` | Stage 1（cos + norm + RKD） |
| `distill/train_stage2.py` / `alignment.py` / `structural.py` | Stage 2（MinED + IRA + OTIS） |
| `distill/build_teacher.py` | 从基座 + LoRA 合并出教师 |
| `distill/eval_generation_drift.py` | 无 GT 的生成 A/B 漂移评测 |
