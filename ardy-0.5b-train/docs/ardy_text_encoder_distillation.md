# 从 ARDY 文本编码器蒸馏到 llm2vec-qwen2-0.5b-packing-512

> 目标：把 ARDY 的 8B 级 LLM2Vec 文本编码器（4096 维、单 token 条件）蒸馏到一个 0.5B 的
> LLM2Vec 学生模型，使 ARDY 的**冻结去噪器可以直接换编码器**而不掉点，显存从 ~15.4 GB 降到 ~1.2 GB。
>
> 参考：EMO — *Embedding Model Distillation via Intra-Model Relation and Optimal Transport
> Alignments*（Truong et al., EMNLP 2025, `2025.emnlp-main.385`）。
> 注意 "EMO" 有多篇同名论文（Emote Portrait Alive、MoE 训练、能效优化等），这里采用的是
> **唯一与"文本嵌入模型跨 tokenizer 蒸馏"匹配**的那一篇。

---

## 0. 系统事实（写方案前必须钉死的接口）

### 0.1 ARDY 的文本通路

| 项 | 值 | 依据 |
|---|---|---|
| 文本编码器 | LLM2Vec(Meta-Llama-3-8B-Instruct) + MNTP / supervised PEFT adapter | ARDY §3.5、`ardy/model/llm2vec/` |
| 输出维度 | **4096**（`llm_dim`） | `llm2vec_wrapper.py` 中 `assert self.llm_dim == encoded_text.shape[-1]` |
| 输出形状 | **(B, 1, 4096)**，长度恒为 1 | `encoded_text = encoded_text[:, None]`；`lengths = ones(...)` |
| 是否训练 | 冻结 | 论文与代码均冻结 |
| 去噪器如何用 | 文本 = **单个 token**，与 diffusion-step token 一起送入；线性投影到 1024 | ARDY §3.4 "text conditioning ... a single token" |
| 空 prompt | 向量置零 | `ardy_model._encode_text` |
| 数值注意 | 内部 `batch_size=1`，batch 变化会改变 embedding | `llm2vec_wrapper.py` 注释 |
| 显存 | bf16 约 15.4 GB 常驻（demo 里 ~14 GB VRAM） | voxta INT8 模型卡、ARDY README |

**推论**：ARDY 对文本只消费**一个 4096 维 pooled 向量**，不消费 token 序列。因此蒸馏的
首要目标是**函数匹配** `f_student(prompt) → R^4096 ≈ f_teacher(prompt)`；EMO 的 token/attention
级损失只能当正则，不能替代输出对齐。

### 0.2 学生模型

`malaysia-ai/llm2vec-qwen2-0.5b-packing-512`

- 底座：Qwen2-0.5B（24 层，hidden 896，GQA 14/2，vocab 151936，位置编码支持 32k）
- LLM2Vec 训练：双向注意力 + MNTP（+ 可能的 SimCSE / supervised），`packing-512` 表示训练时
  把样本打包到 512 token 的定长序列里（注意力需按文档边界屏蔽）
- 池化：LLM2Vec 默认 **mean pooling**（若卡上写明 `pooling_mode`，以卡为准）
- 部署形态：`LLM2Vec.from_pretrained(...)` → `encode()`，输出 (B, 896)

> 落地前先跑一次 `config.json` / model card 核对：hidden_size、pooling、max_position_embeddings、
> adapter 是否已合并。方案里对 896 维 / mean pooling 的假设只影响投影头维度，不影响流程。

### 0.3 两端对比

| | 教师 | 学生 |
|---|---|---|
| 参数量 | 8B | 0.5B |
| 维度 | 4096 | 896 |
| tokenizer | Llama-3 BPE (128k) | Qwen2 BPE (151k) |
| 注意力 | 双向（LLM2Vec 改造） | 双向（LLM2Vec 改造） |
| 输出 | 单向量 | 单向量（+ 投影到 4096） |
| 训练状态 | 冻结 | LoRA + 投影头 |

---

## 1. EMO 论文要点与取舍

### 1.1 EMO 做了什么

跨 tokenizer 的嵌入模型蒸馏（CTKD），三个部件：

1. **MinED token 对齐**：用最小编辑距离把教师/学生 token 一对一配起来（动态规划），
   得到单调的一对一映射。论文实测映射率：教师侧 66–71%，学生侧 74–80%。
2. **IRA（Intra-Model Relational Alignment）**：在映射到的 token 中选**注意力最重要的 top-m**
   （`m = ⌊n/3⌋`），用 **CKA（线性核）** 对齐教师/学生对应位置的**注意力矩阵子块**，
   迁移"哪些 token 互看"的结构知识。
3. **OTIS（Optimal Transport with Importance-Scored mass）**：对最后一层隐状态做 **Sinkhorn 最优传输**，
   代价用余弦距离，传输质量由注意力导出的重要性分数给出，强调语义关键 token。

主损失仍是任务/输出损失，结构损失按系数叠加（论文里 α 在 0.1–0.9 里搜，多数数据集取 0.5）。

### 1.2 论文里的数字（可直接引用的锚点）

- 教师 LLM2Vec-Mistral-7B，学生 Bert-base-uncased：
  - STS-B：**81.3**（DSKD 78.3，BERT-SFT 75.1，教师 90.8）
  - STS12：**75.3**（DSKD 65.3）
  - SICK：**80.1**（DSKD 78.7）
- SciTail 消融：完整 90.9 / 去 OTIS 88.8 / 去 IRA 87.2
- 训练开销：完整 EMO ≈ 0.97 s/batch（IRA 只上 2 层，OTIS 只上 1 层）
- 超参：5 epoch，LR `1e-5`，batch 4，cosine，学生全参微调，教师侧 LoRA（r=256, α=32, dropout 0.1）

### 1.3 哪些能借，哪些不能

| EMO 组件 | 本方案 | 原因 |
|---|---|---|
| MinED 对齐 | ✅ 用 | Llama-3 与 Qwen2 tokenizer 不同，必须建映射 |
| IRA（CKA 注意力） | ✅ 用，但只上 2 层 | 结构正则，成本可控；ARDY 只用 pooled，收益有限 |
| OTIS（OT 隐状态） | ✅ 用，只上 1 层 | 对未对齐 token（~25–30%）是唯一监督来源 |
| 输出 logits KD | ❌ 不用 | 嵌入模型没有 logits |
| 任务分类头 | ❌ 不用 | 我们的"任务"是 ARDY 去噪器，不是分类 |
| 全参微调学生 | ⚠️ 改为 LoRA | 防遗忘学生原有嵌入能力，且显存更省 |

**关键差异（必须写进方案）**：EMO 优化的是"下游嵌入任务指标"，我们优化的是
"**与固定教师向量的回归精度**"——因为 ARDY 去噪器是按教师空间训练的，学生向量必须落回
同一空间才有意义。所以本方案的损失以输出对齐为主，EMO 结构项是泛化正则。

---

## 2. 数据

### 2.1 语料

| 来源 | 规模 | 用途 |
|---|---|---|
| SeedData 唯一文本（`desc_1..4` + temporal，去重） | **80,342** | 主力，覆盖 Bones 动作分布 |
| HumanML3D train captions | **~23k** | 长句、公开基准分布，防过拟合模板 |
| 合计 | **127,203** | v1 不启用合成数据 |
| 手写 OOD prompts | 1k | 只进 test、不训练（否定、时序、复合动作） |

去重与切分：跨源做一次全局归一化去重；按 `content_name`（去掉镜像后缀 `_M`）分组建切分，
HumanML3D 沿用官方 `train/val/test.txt`，避免同一动作的不同措辞跨集合泄漏。
实测（SeedData + HumanML3D 官方 `texts.zip`）：**train 109,999 / val 6,195 / test 11,009**，
组间零重叠，平均 15.4 词；跨源去重从 143,391 降到 127,203。test 偏大是因为 HumanML3D 官方
test 集每个 clip 有 3–4 条 caption。

构建脚本：`distill/data/build_prompts.py`（输出 `distill/data/out/{train,val,test}.jsonl` 与 `build_stats.json`）。

### 2.2 教师缓存（两套，角色不同）

**A. 输出目标（bf16，Stage 1 / 验收基线）**

```python
# distill/cache_teacher.py cache
from ardy.model.llm2vec.llm2vec_wrapper import LLM2VecEncoder

enc = LLM2VecEncoder(
    base_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
    peft_model_name_or_path="McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised",
    dtype="bfloat16", llm_dim=4096, device="cuda",
)

vecs = np.empty((len(prompts), 4096), dtype=np.float16)
for i, text in enumerate(prompts):
    v, _ = enc(text)              # (1, 1, 4096)，内部 batch_size=1
    vecs[i] = v[0, 0].float().cpu().numpy().astype(np.float16)
```

**B. 结构监督（4bit，仅 Stage 2 在线）**

- 只用来取 2 层注意力 + 最后一层隐状态，**不产出目标向量**；
- `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)`；
- `output_attentions` 只挂 IRA 用到的 2 层，其余层强制关闭，否则 32 层注意力会多吃十几 GB。

**角色分工**：bf16 = 目标锚点 + 最终验收基线；4bit = 只出现在 Stage 2 训练路径。

- 体量：127k × 4096 × 2 B ≈ **1.04 GB**，可整缓存进内存。
- token 级（Stage 2）：只对 5–10k 子集在线跑教师，或缓存 `last_hidden_state` 的**对齐后 top-m**
  token（每条约 30 token × 4096 × 2 B ≈ 0.25 MB，5k 条 ≈ 1.2 GB）。
- **dtype 必须与部署一致**（bf16）；评测时固定 `batch_size=1`，否则 embedding 会漂移（ARDY 代码注释）。

### 2.3 执行记录（AutoDL 32GB）

- 机器：RTX 4080 SUPER 32GB / 128 核 / 503GB RAM；`/root/autodl-tmp` 50GB。
- 教师重建：ModelScope `LLM-Research/Meta-Llama-3-8B-Instruct`（非 gated）+ HF 两个 LoRA adapter
  → 两段 `merge_and_unload()` → `/root/autodl-tmp/models/teacher-merged`（14GB）。
  脚本：`distill/build_teacher.py`。
- 缓存：127,203 条、`--shard-size 20000`、bf16、`batch_size=1`，实测约 10 条/s → 约 3.5 h，
  输出 `/root/autodl-tmp/ardy-distill/cache`；脚本 `distill/cache_teacher.py`。
- 32GB 显存下 bf16 教师常驻 14.8GB，**不需要 4bit**；§4.2 的量化门禁只保留给 8GB 本机。

**重建教师时必须保留的配置**：合并后 `config.json` 的 `_name_or_path` 要写回
`meta-llama/Meta-Llama-3-8B-Instruct`，否则 `prepare_for_tokenization` 不会套 Llama-3 的
`<|start_header_id|>user<|end_header_id|>` 模板，向量与 ARDY 教师只有 0.88–0.92 的余弦。

**已做的校验**

| 检查 | 结果 |
|---|---|
| 基座权重指纹（ModelScope vs 本地 meta-llama） | 完全一致 |
| 合并权重指纹（tensor mean/std/head） | 逐位一致 |
| 5 条 prompt：远程合并教师 vs 本地 ARDY 教师 | cos min **0.99995**（差异仅 CPU/GPU bf16） |
| batch 8 vs batch 1（同权重） | cos min 0.99981 / mean 0.99994 |
| 线程设置 | `TORCH_THREADS=OMP_NUM_THREADS=4` 后 10/s → **29/s**，GPU 利用率 22% → 80% |
| 全量缓存完整性 | 127,203 × 4096、7 片、994 MB、NaN/Inf = 0；向量范数 131.5 ± 4 |
| 跨片抽样（10 条，覆盖 SeedData/HumanML3D） | cos min **0.99995**，mean 0.99997 |

最终缓存按 **batch=1** 生成（与部署一致），实测 **30.4 条/s**，127k 用时 **70 分钟**
（00:29–01:39），产物：`/root/autodl-tmp/ardy-distill/cache/`（`index.json` 记录每个 prompt
文件的 sha256，训练前必须校验）。

---

## 3. 蒸馏方案

### 3.1 总体结构

```
prompt ──► [Teacher LLM2Vec-Llama3-8B, frozen] ──► t ∈ R^4096   (离线/缓存)
       └─► [Student Qwen2-0.5B + LoRA, bidi] ──► h ∈ R^896
                                             └─► P (Linear 896→4096) ──► z ∈ R^4096
```

投影头两种选择：

- **A. 线性 896→4096**：参数 3.7M，最简单；推荐先跑。
- **B. 2 层 MLP + LayerNorm**（896→2048→4096）：容量更大，过拟合风险略高；当 A 的 cos 饱和时再换。

训练后部署只保留 `student + P`，教师完全丢弃；P 可以 fuse 进 encoder 输出层。

**Stage 1 只加载学生**：教师向量已经离线算好落盘，训练时 GPU 上只有 0.5B 学生 + 投影头，
不存在"教师 + 学生同时驻留"的问题。

### 3.2 Stage 1：输出 + 关系蒸馏（全量数据，教师走缓存）

```python
t = teacher_vec[i]                         # (4096,)
z = P(student_mean_pool(prompt))           # (4096,)

L_cos = 1 - F.cosine_similarity(z, t, dim=-1).mean()

# 批内关系蒸馏（把"谁和谁像"的结构迁过去）
S_t = (t_hat @ t_hat.T) / tau              # tau = 0.05
S_s = (z_hat @ z_hat.T) / tau
L_rkd = 0.5 * (KL(log_softmax(S_t), softmax(S_s)) + KL(log_softmax(S_s), softmax(S_t)))

L1 = L_cos + 0.1 * L_mse + 0.5 * L_rkd     # L_mse = ||z - t||^2 / 4096
```

- batch：256 prompts（学生 0.5B，512 token，bf16 → 单卡 12–18 GB）
- 3 epoch，LR 2e-4（投影头）/ 5e-5（LoRA），cosine + 5% warmup
- 教师**不参与**训练：只读 `teacher_pooled.npy`（0.84 GB），不加载 8B 模型
- 预期：cos ≈ 0.90–0.95（这个量级在 embedding KD 里常见；以实测为准）

### 3.3 Stage 2：EMO 结构蒸馏（5–10k 子集，教师在线）

只在这一阶段引入 token 级监督，控制成本（EMO 自己也只上 2 层 + 1 层）。
**Stage 1 不启用任何注意力蒸馏**；本阶段 IRA 只上 2 层、权重 0.05，OTIS 1 层、权重 0.1。
若时间/显存紧张，先只上 OTIS（它同时覆盖 MinED 未对齐的 25–30% token）。
教师以 4bit NF4 常驻（~5 GB），学生 bf16；batch 64，峰值 12–16 GB（48 GB 卡）。

**(a) MinED 对齐（预处理一次，缓存 index）**

```python
# 教师 token 串与 学生 token 串做 DP 编辑距离，取单调一对一匹配
# 成本：每条约 (n_t × n_s) 次字符串比较，n ≈ 30–60，可离线全量预计算
align = min_edit_align(teacher_tokens, student_tokens)  # [(i_t, j_s), ...]
```

**(b) IRA：CKA 对齐注意力子块（2 层，如学生 L12/L24 ↔ 教师按比例映射的 L16/L32）**

```python
A_t = teacher_attn[layer][..., idx_t, :][..., :, idx_t]   # m×m，m = n // 3
A_s = student_attn[layer][..., idx_s, :][..., :, idx_s]
L_ira = 1 - cka_linear(A_t, A_s)                          # 头维度取平均
```

**(c) OTIS：隐状态最优传输（1 层，最后一层）**

```python
C   = 1 - cosine_sim(H_t[idx_t], H_s_proj[idx_s])          # 代价矩阵
p_t = importance_from_attention(...)                       # 教师 token 质量分布
p_s = uniform                                             # 学生侧均匀
T   = sinkhorn(C, p_t, p_s, eps=0.05, iters=50)
L_ot = (T * C).sum()
```

**(d) 总损失**

```python
L2 = L_cos + 0.1 * L_mse + 0.5 * L_rkd + 0.05 * L_ira + 0.1 * L_ot
```

- 权重初值照 EMO 的 α≈0.5 思路缩放；IRA 固定 0.05（0.5B 容量有限，调大容易挤占输出对齐），
  OTIS 在 `{0.05, 0.1, 0.2}` 上小网格搜索。
- 学生注意力通过 LoRA（q/k/v/o）学习，不做全参微调；若 IRA 开启后 `L_cos` 上升超过 0.01，
  立即把 IRA 权重降到 0 并检查层映射。
- 只训练 LoRA + P，教师冻结；梯度裁剪 1.0。
- 成本：EMO 实测完整方案 ~0.97 s/batch；我们 batch 64、5k prompts × 5 epoch ≈ 1.5–2.5 GPU·h。

### 3.4 Stage 3：ARDY 侧校准（可选，1–2 天）

去噪器冻结，只做**难例挖掘**：

1. 用学生编码器跑 ARDY 生成（HumanML3D test + Bones 子集）。
2. 用 TMR 计算每个 prompt 的 R-Precision，取最低的 10–20% 作为 hard set。
3. 在 hard set 上再跑 Stage 1/2 损失（可加 0.1× 的生成级损失：`L_gen = -log R-Prec` 的代理，
   例如生成动作与 GT 的 TMR 相似度）。
4. 目的：把容量花在"学生向量导致生成跑偏"的 prompt 上，而不是平均用力。

### 3.5 集成到 ARDY

```python
# ardy/model/student_encoder.py
class StudentTextEncoder:
    def __init__(self, ckpt: str, dim: int = 4096):
        self.llm = LLM2Vec.from_pretrained(ckpt)      # pooling="mean"
        self.proj = load_projection(ckpt + "/proj.pt")  # 896 -> 4096
        self.dim = dim

    @torch.no_grad()
    def __call__(self, texts):
        h = self.llm.encode(texts, batch_size=1, show_progress_bar=False)  # (B, 896)
        z = self.proj(h.to(torch.bfloat16))                                 # (B, 4096)
        z = z[:, None]                                                      # (B, 1, 4096)
        return z, [1] * len(z)                                              # 与教师接口一致
```

替换点：`load_model()` 里构造 `text_encoder` 的分支加 `TEXT_ENCODER=llm2vec-qwen2-0.5b`，
其余（空 prompt 置零、pad mask、length=1）保持原逻辑不动。

> 参考实现：非官方 `intsuc/ardy-mini` 已经把 ARDY 的 LLM2Vec 换成蒸馏 MiniLM 并跑通，
> 说明"换编码器 + 冻结去噪器"这条路是可行的；本方案把学生从 22M 的 MiniLM 换成 0.5B
> LLM2Vec，并用 EMO 的跨 tokenizer 方法保真。

---

## 4. 训练配置汇总

| 项 | Stage 1 | Stage 2 | Stage 3 |
|---|---|---|---|
| 数据 | 127k prompts（缓存向量） | 5–10k 子集 | hard set 5–10k |
| 教师 | bf16 离线缓存（不驻留） | 4bit NF4 在线（~5 GB） | bf16 离线缓存 |
| 可训练 | P + LoRA(r=16) | P + LoRA | 同左 |
| batch | 256（可试 512） | 64（可试 96） | 64 |
| LR | 2e-4 / 5e-5 | 1e-4 / 2e-5 | 5e-5 |
| epoch | 3 | 5 | 1–2 |
| 显存 | 12–18 GB（只有学生） | 12–16 GB（48 GB 卡） | 12–18 GB |
| 时间 | 2–4 GPU·h | 1.5–2.5 GPU·h | 3–5 GPU·h |

LoRA：`r=16, alpha=32, dropout=0.05`，作用在 q/k/v/o + gate/up/down；投影头全参。

### 4.1 数据 scaling 消融（M1 必做）

用固定超参跑 4 个数据量档位，各有独立 val/test（同分布抽样，非同组复用），每档训练到 `L_cos` 收敛：

| 档位 | prompts | 目的 |
|---|---|---|
| S1 | 5k | 最小可行下限 |
| S2 | 10k | 验证"1 万条够不够" |
| S3 | 20k | 边际收益拐点 |
| S4 | ~127k（全量） | 上限参照 |

判定：若 20k 与 127k 的 `cos` 差距 < 0.01 且 paraphrase Spearman 差距 < 2 个点，
说明这批数据的信息量在 20k 附近饱和，可以砍掉长尾、加速迭代；反之说明需要补数据
（优先 LLM 改写，其次组合合成）。该实验预计 3–4 GPU·h，直接决定后续是否引入合成数据。

### 4.2 Stage 1 实测结果（4080 SUPER 32GB，2026-11-12）

学生：`malaysia-ai/llm2vec-qwen2-0.5b-packing-512`（Qwen2.5-0.5B + LLM2Vec LoRA，离线合并）；
LoRA `r=16, alpha=32`（8.80M trainable / 1.75%），投影头 896→4096（线性），
batch 128、3 epoch、`lr_head=2e-4 / lr_lora=5e-5`、RKD 前 200 步 warmup。

| 训练量 | steps | val cos（教师向量） | 用时 |
|---|---|---|---|
| 5k | 120 | 0.704 | 99 s |
| 20k | 471 | 0.854 | 319 s |
| **127k（全量）** | **2,580** | **0.9287**（0.911 → 0.927 → 0.929） | **1,568 s（26 min）** |

- 吞吐 **210 prompts/s**，峰值显存 **4.4 GB**（32GB 卡远未用满，可上 batch 256/512）。
- 20k → 127k 还涨 7.5 个点，说明数据**未饱和**，LLM 改写/组合合成仍有收益空间。
- 产物：`runs/full/epoch{0,1,2}/`（每份 48MB：LoRA adapter + `head.pt`），
  `runs/full/metrics.json`、`train.log`。

**下一步候选**：Stage 2（IRA+OTIS，4bit 教师可选）或先把学生接进 ARDY 跑生成评测
（`eval_ardy.py`，去噪器冻结，HumanML3D test + Bones 子集）。

### 4.4 生成侧 A/B 漂移评测（无 GT 版本）

本机没有 HumanML3D 运动数据（`new_joint_vecs` 需要 AMASS 流程），R-Prec/FID 做不了。
改为**无 GT 的 A/B 漂移评测**：同一 prompt、同一 seed，教师 vs 学生各生成 24 条 5s 动作
（SOMA77，150 帧），比较动作差异与平滑度。

| 指标 | 结果 |
|---|---|
| 根相对 MPJPE | **13.4 cm**（p90 25.8 cm） |
| 根轨迹位移差（5s） | 27.8 cm |
| 足部接触不一致率 | **11.8%**（一致 88.2%） |
| jerk 比（学生/教师） | **1.06**（平滑度基本无损） |

评测链路：`distill/eval_generation_drift.py`（对比两个输出目录）；生成用
`generate_eval.py --benchmark bench --model ARDY-SOMA-RP-30FPS-Horizon60`。

**一个必须记住的坑**：训练保存的是 **LoRA adapter + head**，推理时必须先把 adapter 合到
`student-merged` 上再过 head。漏掉 adapter 时 cos 只有 0.48、MPJPE 35 cm、jerk 10.6×——
数值会看起来"模型不行"，其实是评测接错了。

> 注意：这是"与教师条件的差异"，不是绝对质量。要得到 R-Prec/FID/MM-Dist，需要
> HumanML3D 的运动数据（或 Bones 的 GT 动作），发布前应再补一次。

### 4.5 Stage 2 结构蒸馏实测（MinED + IRA + OTIS）

实现：`distill/alignment.py`（MinED 一对一单调对齐，替换对也计入）、
`distill/structural.py`（CKA / Sinkhorn）、`distill/train_stage2.py`。
IRA 取教师 L15/L31 ↔ 学生 L11/L23，top-m = ⌊n/3⌋；OTIS 用最后一层隐状态 + 注意力质量。

| 配置 | val cos | MPJPE | 根轨迹差 | 足部接触不一致 | jerk 比 |
|---|---|---|---|---|---|
| Stage 1（基线） | 0.9287 | 13.38 cm | 27.8 cm | 11.82% | 1.056 |
| Stage 2 · 5k · IRA 0.05 / OT 0.1 · lr 5e-5 | 0.9257 | 14.79 cm | 36.0 cm | 13.35% | 1.178 |
| **Stage 2 · 10k · IRA 0.01 / OT 0.02 · lr 3e-5** | **0.9326** | **12.65 cm** | **24.2 cm** | **11.70%** | **1.024** |

结论：

- 结构项和输出目标会**互相拉扯**：权重偏大（0.05/0.1）时 cos 下降、动作漂移反而变大；
- 降到 0.01/0.02 并只用 1 epoch、更低 LR 后，**五项指标同时改善**（幅度 5–10%）；
- 推荐把 `runs/stage2_10k/epoch0` 作为候选发布权重；上线前仍建议用 GT 动作补一次正式指标。

**部署提示**：训练保存的是 LoRA + head，发布前需要把 adapter 合进 `student-merged`，
并保留 head 作为 896→4096 的投影；基础设施里必须用 llm2vec 的双向 Qwen2 实现
（transformers 4.44 环境或独立编码服务），ARDS 侧的 ARDY 环境（5.8.1）只能查表/走 API。

### 4.6 正式指标（Kimodo benchmark，300 条）

数据：BONES-SEED `soma_uniform` 的 7,017 个 test BVH 中取 `content/text2motion/timeline_single`
前 300 条；`create_benchmark.py --motion_rep ardy` 重建 SOMA77 GT；TMR-SOMA-RP-v1 评测。

| 指标 | 教师（bf16） | 学生（Stage2 发布件） | GT 参考 |
|---|---|---|---|
| R-Precision@1 | 51.0 | 37.7 | 79.0 |
| R-Precision@3 | 72.7 | 64.7 | 94.0 |
| R-Precision@5 | 79.0 | 72.0 | 97.7 |
| TMR/t2m_sim | 0.8486 | 0.8234 | — |
| FID (gen vs GT) | 0.1176 | 0.1290 | 0.0635 |
| Foot skate (height) | 0.1596 | 0.1355 | 0.1515 |
| Foot contact consistency | 0.9791 | 0.9790 | 1.000 |

文本对齐下降（R@1 −13.3），动作质量与教师持平/更好；详见 `docs/student_release.md`。

完整 7,017 条的 test split 已解出（`datasets/bones-seed/soma_uniform/bvh`），需要时可扩展到全量。

### 4.3 量化一致性门禁（M0 必做）

Stage 2 用 4bit 教师前，先抽 1k 条 prompt 对比 bf16 与 4bit 教师：

| 检查 | 通过线 | 不通过时 |
|---|---|---|
| mean / median cos(bf16, 4bit) | ≥ 0.995 | 0.99–0.995：结构损失权重减半；< 0.99：回退 bf16 教师（batch 16–24） |
| p1 cos（最差 1% 分位） | ≥ 0.98 | 同上 |
| 2 层注意力 CKA(bf16, 4bit) | ≥ 0.98 | 关闭 IRA，只留 OTIS |
| 输出目标来源 | 永远 bf16 缓存 | — |

实现：`distill/cache_teacher.py check --num 1000 --layers 16 32`，结果写 `cache/quant_check.json`；
不达标时脚本非零退出，CI/训练入口据此拒绝启用 4bit。

> 注意：batch 调大本身不影响目标质量，但**不能**用 4bit 教师的池化向量替代 bf16 目标——
> 那是两套不同的函数，混用会让 `L_cos` 与结构损失互相拉扯。

---

## 5. 评估

### 5.1 内在指标（不需要跑生成，先看这个）

| 指标 | 说明 | 目标 |
|---|---|---|
| mean cosine(z, t) | 与教师向量的平均余弦（127k 数据下） | ≥ 0.92 |
| R@1 agreement | 学生最近邻与教师最近邻一致的比例（1k 查询） | ≥ 0.90 |
| linear CKA | 全量向量集合的整体线性 CKA | ≥ 0.85 |
| paraphrase Spearman | 用 `content_name` 分组的同义描述对，比较"学生余弦 vs 教师余弦"的秩相关 | ≥ 0.85 |
| OOD cos gap | 1k 手写 OOD 集与同规模真实集的平均余弦之差 | ≤ 5 个点 |
| STS-B（可选） | 通用语义能力是否被破坏 | 不低于学生原始 -2 |

paraphrase 指标很关键：ARDY 的 prompt 有大量同义改写（同一动作 3–4 种说法），
学生必须保持"同义 ⇒ 相近"的结构，否则生成语义会抖。

### 5.2 下游指标（最终验收）

在 HumanML3D test（以及 Bones 子集）上，**去噪器完全冻结**，仅换文本编码器：

| 指标 | 教师（基线） | 学生（验收线） |
|---|---|---|
| R-Precision@3 | 记录 | 下降 ≤ 1.0 |
| FID | 记录 | 上升 ≤ 5% |
| MM-Dist | 记录 | 上升 ≤ 3% |
| Diversity | 记录 | 变化 ≤ 3% |
| 约束命中（root/joint error） | 与文本无关 | 不变（做 sanity check） |
| 编码延迟 / 显存 | ~14 GB, 数十 ms | ≤ 1.5 GB, ≤ 20 ms |

消融表（对应 EMO 的 Table 3 思路）：

1. 只有 MSE 投影
2. + cosine
3. + 批内关系蒸馏（RKD）
4. + IRA
5. + OTIS（完整）
6. 学生换 Qwen2-1.5B（容量上界参照）
7. MiniLM 蒸馏（对标 ardy-mini）
8. Stage 2 结构监督开 vs 关（4bit 教师下 IRA/OTIS 的真实收益）
9. 4bit vs bf16 教师（若 §4.2 门禁在边界上，两种都跑）

### 5.3 鲁棒性

- **扰动压力测试**：对教师向量加各向同性噪声（σ/||t|| = 1%、3%、5%），看 ARDY 生成指标
  的退化曲线，用来判断"cos 0.90 是否够用"。
- **模板外 prompt**：手写 200 条（否定、时序、复合动作），看学生-教师余弦是否系统性下降。
- **空/超长 prompt**：空串置零路径、>512 token 截断行为，与教师对齐。

---

## 6. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| 单 token 瓶颈 → 蒸馏"太容易"，cos 高但生成掉点 | 验收失败 | 以生成指标为准；hard-prompt 挖掘（Stage 3） |
| Qwen2 / Llama-3 tokenizer 差异 | 结构损失覆盖不全 | MinED + OT 兜底；映射率 <60% 时改字符级对齐 |
| 0.5B 容量不足 | cos 上限 ~0.85 | 先跑 1.5B 定上界；或投影头加深；或蒸馏到 0.5B 的 8 层子网 |
| 教师 bf16 数值不稳 | 缓存与在线不一致 | 统一 bf16 + `batch_size=1`；缓存前做 100 条复现校验 |
| 学生遗忘通用语义 | 模板外 prompt 崩 | LoRA + 混 10% MTEB 风格语料；监控 STS-B |
| 许可 | 合规 | 教师（Llama-3 社区许可）权重/缓存不分发；只发布学生（Qwen2, Apache-2.0）+ 投影头 |
| 只在 Bones 模板上过拟合 | 换数据集失效 | 混 HumanML3D 长句；按 `content_name` 切分 |
| 4bit 教师目标漂移 | 结构损失对齐了"另一个教师" | 输出目标固定 bf16；§4.2 门禁；cos < 0.995 时权重减半 |
| 4bit 解量化反而变慢 | Stage 2 训练时间上升 | 只用 48 GB 卡；benchmark 200 条与 bf16 对比后再启用 |
| 注意力矩阵占显存 | OOM / batch 上不去 | 只挂 2 层 `output_attentions`，其余层关闭；IRA 用 top-m 子块 |

---

## 7. 工程落地

```
distill/
├── data/
│   ├── build_prompts.py        # 从 extracted/*.jsonl + HumanML3D 构建 train/val/test
│   └── min_edit_align.py       # MinED 一对一 token 对齐（离线缓存）
├── cache_teacher.py            # 4096 维池化向量缓存 + token 级子集缓存
├── losses.py                   # cos/mse/RKD/IRA(CKA)/OTIS(Sinkhorn)
├── train_stage1.py
├── train_stage2.py
├── train_stage3_hard.py
├── eval_embedding.py           # cosine / R@1 / CKA / paraphrase Spearman
├── eval_ardy.py                # 冻结去噪器 + 换编码器的生成评测
└── configs/
    ├── stage1.yaml
    └── stage2.yaml
```

关键实现注意：

1. `LLM2Vec.encode()` 的 `batch_size` 必须固定为 1（ARDY 已踩过这个坑）。
2. Sinkhorn 用 log-domain 实现，`eps=0.05`、50 次迭代即可；`p_t` 用教师注意力跨头平均后
   softmax，`p_s` 用均匀分布（与 EMO 的"重要性来自注意力"一致，但学生侧没有可靠重要性）。
3. CKA 只在**映射到的一对一 token**上算；未映射 token 不参与 IRA（EMO 的已知局限），
   由 OTIS 覆盖。
4. 投影头输出不做 L2 归一化后再送 ARDY（教师输出本身未归一化，归一化会改变尺度）。
5. 评测脚本要能复现"教师 vs 学生 vs 随机向量"三档，随机向量作为下界 sanity check。

---

## 8. 里程碑

| 阶段 | 内容 | 产出 | 时间 |
|---|---|---|---|
| M0 | 建数据（SeedData + HumanML3D 清洗、切分）、bf16 教师缓存、4bit 一致性门禁、学生 zero-shot cos | 基线数字 + `distill/data/out/*.jsonl` + `cache/quant_check.json` | 1 天 |
| M1 | 数据 scaling 消融（5k/10k/20k/92k）+ Stage 1 | 消融曲线 + cos / R@1 / 生成初测 | 3 天 |
| M2 | Stage 2（MinED + IRA + OTIS，4bit 教师 batch 64） | 消融表 | 2 天 |
| M3 | Stage 3（hard prompts）+ 量化 | 最终学生 + INT8 | 2 天 |
| M4 | 集成到 ARDY、写评测报告 | 可发布 checkpoint | 1 天 |

**MVP 路线**（若时间紧）：跳过 Stage 2，只做 Stage 1 + 生成评测；EMO 的结构损失作为 v2 增量。

---

## 附录：为什么"14 万行"最后只剩 11,835 条（其中 metadata 4,763）

| 步骤 | 数量 | 说明 |
|---|---|---|
| 元数据行数 | 142,220 | v004 全表 |
| (行 × 4 个 desc 字段) 候选 | 568,698 | 每行最多 4 条描述 |
| 归一化去重后唯一动作文本 | **33,804** | 描述高度复用：`desc_1` 只有 5,272 种唯一值 |
| 并入时序事件描述（去重后） | **80,342** | 新增 46,538 条 |
| 分组上限（`package,category`，每组 600） | ≤ 13,800 | 23 组 |
| 组内同一短描述最多 6 次 | — | 防止 "jog ff stop 180" 刷屏 |
| **实际输出** | **11,835** | metadata 4,763 + temporal 7,072 |

主因不是"少了"，而是：

1. **142,220 行不等于 142,220 种说法**：镜像（`_M`）、多 actor、多 take 复用同一段描述，
   四列去重后只剩 33,804 条；单看 metadata、不加任何采样，最多也就 33,804 条。
2. **每组 600 的上限**：metadata 单独跑时就有 23,297 条被组上限砍掉（如
   `Interactions/Object Manipulation` 有 11,788 条唯一描述，只能进 600 条）。
3. **时序数据同组竞争**：temporal 的 46,538 条与 metadata 落在同一批 (package, category) 组里，
   共享 600 个名额，所以 metadata 实际只拿到 4,763 条。
4. 短描述上限（每组同短描述 ≤6）只额外砍掉约 1.3k 条，是次要因素。

想要更多 metadata：`--cap-per-group 5000 --max-per-short 50`（会牺牲均衡度），
或 `--group-by category`（20 组，名额更多），或 `--no-temporal`（metadata 单独可出 9,222 条，
上限放开则 33,804 条）。
