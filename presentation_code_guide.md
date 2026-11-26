# 导师汇报实时源码展示指南

本文档按明天汇报的 PPT 切换顺序，逐字摘录仓库当前真实源码及精确行号，仅新增本指南文档，未改动任何现有源码。

---

## 汇报切屏索引表

| PPT 对应页码 | 展示要点 | 文件路径:精确行号 |
|---|---|---|
| CPU 瓶颈 第 1 页 | DataLoader 绑定 `collate_fn` 与训练循环 `.to(self.device)` 搬运至 GPU | [src/torch/kge_models/kge_trainer.py:L73-L77](src/torch/kge_models/kge_trainer.py#L73-L77)、[L175-L179](src/torch/kge_models/kge_trainer.py#L175-L179) |
| CPU 瓶颈 第 2 页 | `collate_fn` 每 batch 重建 `set` 调用负采样，以及 `to_tensor_cpu` 组装 CPU 张量 | [src/torch/kge_models/pytorch_dataloader.py:L135-L138](src/torch/kge_models/pytorch_dataloader.py#L135-L138)、[L147-L158](src/torch/kge_models/pytorch_dataloader.py#L147-L158) |
| CPU 瓶颈 第 3 页 | 原论文 `generate_neg_triples_fast` 串行循环、`binomial` 抽方向、`random.sample`、集合差过滤与第 10 轮兜底 | [src/py/load/batch.py:L88-L118](src/py/load/batch.py#L88-L118) |
| CPU 瓶颈 第 3 页（对照） | 正式实验基线 A 组 `CPUSampler` 对原论文 CPU 采样算法的复刻实现 | [src/py/experiments/formal_v1/core.py:L25-L53](src/py/experiments/formal_v1/core.py#L25-L53)（核心方法 `L31-L53`） |
| CPU 瓶颈 第 4 页 | `_deep_profiled_neg_sampling` 的 B1–B5 细分耗时插桩 | [src/torch/kge_models/pytorch_dataloader.py:L195-L271](src/torch/kge_models/pytorch_dataloader.py#L195-L271) |
| M10 前置准备 | `PolicySampler.__init__` 构建 `int64` 三元组编码 `self.keys` 常驻 GPU 显存 | [src/py/experiments/formal_v1/mechanism_sampling.py:L7-L22](src/py/experiments/formal_v1/mechanism_sampling.py#L7-L22) |
| M10 第 1 页 | Step 1 初始状态：正例扩展为 `[B, K, 3]` 的 `out`，初始化全 `True` 的 `[B, K]` `pending` 掩码 | [src/py/experiments/formal_v1/mechanism_sampling.py:L74-L86](src/py/experiments/formal_v1/mechanism_sampling.py#L74-L86) |
| M10 第 2、4 页 | Step 2 固定形状生成候选：`max_rounds=64` 重试循环与每轮固定 `[B, K]` 形状采样 | [src/py/experiments/formal_v1/mechanism_sampling.py:L88-L90](src/py/experiments/formal_v1/mechanism_sampling.py#L88-L90) |
| M10 第 2、5 页 | Step 3 `torch.where` 选择性覆盖：仅更新 `pending=True` 对应的头/尾实体位置 | [src/py/experiments/formal_v1/mechanism_sampling.py:L91-L92](src/py/experiments/formal_v1/mechanism_sampling.py#L91-L92) |
| M10 第 3、6 页 | Step 4 冲突检测与循环终止：64 位编码、`searchsorted` 越界保护校验、更新 `pending`、提前退出与异常兜底 | [src/py/experiments/formal_v1/mechanism_sampling.py:L31-L35](src/py/experiments/formal_v1/mechanism_sampling.py#L31-L35)、[L93-L108](src/py/experiments/formal_v1/mechanism_sampling.py#L93-L108) |

---

## 第一部分：原论文 μKG 的 CPU 负采样源码与性能插桩（对应 CPU 瓶颈 4 页 PPT）

### 1. DataLoader 绑定 `collate_fn` 与训练循环 `.to(self.device)` 搬运至 GPU

- **位置 1**：[src/torch/kge_models/kge_trainer.py:L73-L77](src/torch/kge_models/kge_trainer.py#L73-L77)

```python
        train_dataset = PyTorchTrainDataset(self.kgs.relation_triples_list, self.args.neg_triple_num, kgs)
        self.data_loader = DataLoader(train_dataset, batch_size=self.args.batch_size,
                                      collate_fn=train_dataset.collate_fn,  # ← 汇报重点
                                      shuffle=True, pin_memory=True, num_workers=self.args.batch_threads_num,
                                      drop_last=False)
```

- **位置 2**：[src/torch/kge_models/kge_trainer.py:L175-L179](src/torch/kge_models/kge_trainer.py#L175-L179)

```python
                data = {
                    'batch_h': batch[0].to(self.device),  # ← 汇报重点
                    'batch_r': batch[1].to(self.device),
                    'batch_t': batch[2].to(self.device)
                }
```

- **口头提示**：先指给导师看 DataLoader 把负采样挂在 CPU 侧的 `collate_fn` 上，主训练循环拿到打包好的 CPU Tensor 后再通过 `.to(self.device)` 搬运进 GPU。

---

### 2. `collate_fn` 调用 `generate_neg_triples_fast`（含每 batch 重建 `set`）及 `to_tensor_cpu` 转换

- **位置 1（调用负采样与重建 `set`）**：[src/torch/kge_models/pytorch_dataloader.py:L135-L138](src/torch/kge_models/pytorch_dataloader.py#L135-L138)

```python
        batch_neg, retry_info = self.generate_neg_triples_fast(
            data, set(self.kgs.relation_triples_list),  # ← 汇报重点
            self.kgs.entities_list, self.neg_num
        )
```

- **位置 2（`to_tensor_cpu` 转换与 `torch.stack`）**：[src/torch/kge_models/pytorch_dataloader.py:L147-L158](src/torch/kge_models/pytorch_dataloader.py#L147-L158)（注：`to_tensor_cpu` 定义于 [src/py/util/util.py:L24-L26](src/py/util/util.py#L24-L26)，内部执行 `torch.from_numpy(np.array(batch))`）

```python
        tensor_build_start = time.time()
        batch_h = to_tensor_cpu(batch_h_list + [x[0] for x in batch_neg])  # ← 汇报重点
        batch_r = to_tensor_cpu(batch_r_list + [x[1] for x in batch_neg])
        batch_t = to_tensor_cpu(batch_t_list + [x[2] for x in batch_neg])
        tensor_build_end = time.time()
        tensor_build_ms = (tensor_build_end - tensor_build_start) * 1000.0
        global_tensor_build_time_ms += tensor_build_ms

        global_phase_1_time += (tensor_build_end - tensor_build_start)

        batch_data = [batch_h, batch_r, batch_t]
        batch_data = torch.stack(batch_data)
```

- **口头提示**：指给导师看每个 batch 都会重新执行 `set(self.kgs.relation_triples_list)` 构造全量已知三元组集合，采样完后还需在 CPU 上逐列列表拼接并用 `to_tensor_cpu` 转成张量。

---

### 3. `generate_neg_triples_fast` 核心实现

- **位置**：[src/py/load/batch.py:L88-L118](src/py/load/batch.py#L88-L118)

```python
def generate_neg_triples_fast(pos_batch, all_triples_set, entities_list, neg_triples_num, neighbor=None, max_try=10):
    if neighbor is None:
        neighbor = dict()
    neg_batch = list()
    for head, relation, tail in pos_batch:  # ← 汇报重点
        neg_triples = list()
        nums_to_sample = neg_triples_num
        head_candidates = neighbor.get(head, entities_list)
        tail_candidates = neighbor.get(tail, entities_list)
        for i in range(max_try):
            corrupt_head_prob = np.random.binomial(1, 0.5)
            if corrupt_head_prob:
                neg_heads = random.sample(head_candidates, nums_to_sample)
                i_neg_triples = {(h2, relation, tail) for h2 in neg_heads}
            else:
                neg_tails = random.sample(tail_candidates, nums_to_sample)
                i_neg_triples = {(head, relation, t2) for t2 in neg_tails}
            if i == max_try - 1:
                neg_triples += list(i_neg_triples)
                break
            else:
                i_neg_triples = list(i_neg_triples - all_triples_set)  # ← 汇报重点
                neg_triples += i_neg_triples
            if len(neg_triples) == neg_triples_num:
                break
            else:
                nums_to_sample = neg_triples_num - len(neg_triples)
        assert len(neg_triples) == neg_triples_num
        neg_batch.extend(neg_triples)
    assert len(neg_batch) == neg_triples_num * len(pos_batch)
    return neg_batch
```

- **口头提示**：重点指给导师看外层对 `pos_batch` 逐条串行循环、内层 `max_try=10` 轮 Python `random.sample` + 集合差过滤，以及第 10 轮 `i == max_try - 1` 直接跳过过滤兜底写入。

---

### 4. 正式实验基线 A 组的 CPU 采样复刻代码

- **位置**：[src/py/experiments/formal_v1/core.py:L25-L53](src/py/experiments/formal_v1/core.py#L25-L53)（其中 `__init__` 与 `generate` 核心方法位于 `L31-L53`）

```python
class CPUSampler:
    """fdfd880 algorithm: direction per retry, random.sample, set filtering.

    Last retry intentionally retains the historical unfiltered fallback.
    This is different from the GPU rejection policy, including duplicate rules.
    """
    def __init__(self,entities,negatives,known,max_try=10,observer=None):
        if not 0<negatives<=entities:raise ValueError('CPU random.sample requires 0<K<=entity count')
        self.entities=list(range(entities));self.k=negatives;self.known=set(known);self.max_try=max_try
        self.observer=observer
    def generate(self,batch):
        output=[]
        for head,relation,tail in batch.tolist():
            negatives=[];remaining=self.k
            for i in range(self.max_try):
                corrupt=np.random.binomial(1,.5)
                candidates=random.sample(self.entities,remaining)  # ← 汇报重点
                triples={(e,relation,tail) for e in candidates} if corrupt else {(head,relation,e) for e in candidates}
                if self.observer is not None:
                    self.observer((head,relation,tail),i+1,bool(corrupt),triples,negatives,
                                  i==self.max_try-1)
                if i==self.max_try-1:
                    negatives+=list(triples);break
                negatives+=list(triples-self.known)  # ← 汇报重点
                if len(negatives)==self.k:break
                remaining=self.k-len(negatives)
            if len(negatives)!=self.k:raise RuntimeError('Historical sampler count mismatch')
            output.append(negatives)
        return torch.tensor(output,dtype=torch.long).reshape(len(batch),self.k,3)
```

- **口头提示**：说明正式实验基线 Group A 完整保留了原论文逐条串行、`binomial(1, .5)`、`random.sample`、集合差及末轮不过滤兜底逻辑，唯一优化是 `self.known` 仅在初始化建一次。

---

### 5. 耗时剖析函数 `_deep_profiled_neg_sampling` 的 B1–B5 计时插桩代码

- **位置**：[src/torch/kge_models/pytorch_dataloader.py:L195-L271](src/torch/kge_models/pytorch_dataloader.py#L195-L271)

```python
def _deep_profiled_neg_sampling(self, pos_batch, all_triples_set, entities_list, neg_triples_num, neighbor=None, max_try=10):
    """
    Deep-profiled version of generate_neg_triples_fast.
    Splits each inner operation into B1-B5 sub-stages.
    Preserves ALL original training logic exactly.
    """
    global global_neg_sampling_time_b1_ms, global_neg_sampling_time_b2_ms
    global global_neg_sampling_time_b3_ms, global_neg_sampling_time_b4_ms
    global global_neg_sampling_time_b5_ms

    if neighbor is None:
        neighbor = dict()
    neg_batch = list()
    retry_counts = []

    for head, relation, tail in pos_batch:
        neg_triples = list()
        nums_to_sample = neg_triples_num
        head_candidates = neighbor.get(head, entities_list)
        tail_candidates = neighbor.get(tail, entities_list)
        retry_this = 0
        for i in range(max_try):
            retry_this += 1

            # B1: Random Sampling (random.sample) — 只在首次尝试计时，排除重试
            if i == 0:
                t_b1 = time.perf_counter()
            corrupt_head_prob = np.random.binomial(1, 0.5)
            if corrupt_head_prob:
                neg_heads = random.sample(head_candidates, nums_to_sample)  # ← 汇报重点
            else:
                neg_tails = random.sample(tail_candidates, nums_to_sample)
            if i == 0:
                global_neg_sampling_time_b1_ms += (time.perf_counter() - t_b1) * 1000.0

            # B2: Candidate Construction (set comprehension)
            t_b2 = time.perf_counter()
            if corrupt_head_prob:
                i_neg_triples = {(h2, relation, tail) for h2 in neg_heads}
            else:
                i_neg_triples = {(head, relation, t2) for t2 in neg_tails}
            global_neg_sampling_time_b2_ms += (time.perf_counter() - t_b2) * 1000.0

            if i == max_try - 1:
                # B5: list conversion from set
                t_b5 = time.perf_counter()
                neg_triples += list(i_neg_triples)
                global_neg_sampling_time_b5_ms += (time.perf_counter() - t_b5) * 1000.0
                break
            else:
                # B3: Collision Check (set difference)
                t_b3 = time.perf_counter()
                filtered = list(i_neg_triples - all_triples_set)  # ← 汇报重点
                global_neg_sampling_time_b3_ms += (time.perf_counter() - t_b3) * 1000.0

                # B5: extend with filtered
                t_b5 = time.perf_counter()
                neg_triples += filtered
                global_neg_sampling_time_b5_ms += (time.perf_counter() - t_b5) * 1000.0

            # B4: Retry Processing
            t_b4 = time.perf_counter()
            if len(neg_triples) == neg_triples_num:
                global_neg_sampling_time_b4_ms += (time.perf_counter() - t_b4) * 1000.0
                break
            else:
                nums_to_sample = neg_triples_num - len(neg_triples)
                global_neg_sampling_time_b4_ms += (time.perf_counter() - t_b4) * 1000.0

        retry_counts.append(retry_this)

        # B5: extend into global neg_batch
        t_b5 = time.perf_counter()
        neg_batch.extend(neg_triples)
        global_neg_sampling_time_b5_ms += (time.perf_counter() - t_b5) * 1000.0

    return neg_batch, retry_counts
```

- **口头提示**：指出我们用 `time.perf_counter()` 把单次负采样拆成 B1 随机抽样、B2 集合推导构造、B3 集合差冲突检测、B4 重试判断与 B5 列表组装五段计时，用来量化 CPU 耗时具体卡在哪些 Python 环节。

---

## 第二部分：M10 GPU 并行负采样源码（对应冲突检测页 + pending 掩码 6 页 PPT）

> 说明：仓库中 `M10` 策略由 [src/py/experiments/formal_v1/mechanism_sampling.py](src/py/experiments/formal_v1/mechanism_sampling.py) 的 `PolicySampler` 实现（在 [src/py/experiments/formal_v1/confirmation_jobs.py:L24-L27](src/py/experiments/formal_v1/confirmation_jobs.py#L24-L27) 中以 `group='M10-GPU'` 传入 `policy='M10', device='cuda'`），此时 `self.single = True` 且 `self.unique = False`。

### 1. 初始化阶段（前置准备）：构建 `self.keys` 常驻 GPU 显存

- **位置**：[src/py/experiments/formal_v1/mechanism_sampling.py:L7-L22](src/py/experiments/formal_v1/mechanism_sampling.py#L7-L22)

```python
class PolicySampler:
    def __init__(self, entities, relations, negatives, known, group, seed,
                 device='cuda', max_rounds=64, observe=False):
        if group not in GROUPS or entities <= 0 or relations <= 0 or negatives <= 0:
            raise ValueError('Invalid mechanism sampling configuration')
        if negatives % 2 or max_rounds <= 0 or entities * entities * relations >= 2**63:  # ← 汇报重点
            raise ValueError('Even K, positive retry budget and int64 triple keys required')
        self.n, self.r, self.k = entities, relations, negatives
        self.group, self.device = group, torch.device(device)
        self.max_rounds, self.observe = max_rounds, observe
        self.unique = group in ('M01', 'M11')
        self.single = group in ('M10', 'M11')
        self.candidate_generator = torch.Generator(device=self.device).manual_seed(seed*100003+1)
        self.direction_generator = torch.Generator(device=self.device).manual_seed(seed*100003+2)
        self.keys = torch.tensor(sorted({(h*relations+r)*entities+t for h,r,t in known}),  # ← 汇报重点
                                 dtype=torch.long, device=self.device)
```

- **口头提示**：指给导师看初始化时先校验编码不超过 `2**63`，再把全部已知三元组按 `(h*relations+r)*entities+t` 编码、去重排序后以 `int64`（`torch.long`）一次性常驻 GPU 显存，彻底消除每 batch 重建 `set` 的开销。

---

### 2. Step 1（对应 PPT 第 1 页：初始状态）

- **位置**：[src/py/experiments/formal_v1/mechanism_sampling.py:L74-L86](src/py/experiments/formal_v1/mechanism_sampling.py#L74-L86)

```python
        out = pos[:,None,:].expand(-1,self.k,-1).clone()  # ← 汇报重点
        if self.single:
            head = torch.randint(2, (len(pos),), device=self.device,
                                 generator=self.direction_generator).bool()[:,None].expand(-1,self.k)
        else:
            head = (torch.arange(self.k, device=self.device) < self.k//2)[None,:].expand(len(pos),-1)
        if not len(pos):
            if self.observe:
                self.last_observation = {'directions':head, 'rounds':[], 'proposals_drawn':0}
            return out
        if self.unique:
            self._check_capacity(pos, head)
        pending = torch.ones(out.shape[:2], dtype=torch.bool, device=self.device)  # ← 汇报重点
```

- **口头提示**：指给导师看 `out` 由正例 `[B, 3]` 广播复制成 `[B, K, 3]` 缓冲区（M10 走 `self.single` 为每条正例随机决定一个替换方向并广播到 `K` 列），同时在 GPU 上初始化形状 `[B, K]`、全为 `True` 的布尔掩码 `pending`。

---

### 3. Step 2（对应 PPT 第 2、4 页：固定形状生成候选）

- **位置**：[src/py/experiments/formal_v1/mechanism_sampling.py:L88-L90](src/py/experiments/formal_v1/mechanism_sampling.py#L88-L90)（其中 `max_rounds=64` 默认值定义于 `L8-L9`）

```python
        for round_index in range(self.max_rounds):  # ← 汇报重点
            candidates = torch.randint(self.n, out.shape[:2], device=self.device,  # ← 汇报重点
                                       generator=self.candidate_generator)
```

- **口头提示**：强调为了避免变长稀疏压缩带来的不规则访存与重排开销，每一轮都在固定 `[B, K]` 形状上直接调用一次 `torch.randint` 并行生成全矩阵随机候选实体 ID。

---

### 4. Step 3（对应 PPT 第 2、5 页：`torch.where` 选择性覆盖）

- **位置**：[src/py/experiments/formal_v1/mechanism_sampling.py:L91-L92](src/py/experiments/formal_v1/mechanism_sampling.py#L91-L92)

```python
            out[:,:,0] = torch.where(pending & head, candidates, out[:,:,0])  # ← 汇报重点
            out[:,:,2] = torch.where(pending & ~head, candidates, out[:,:,2])  # ← 汇报重点
```

- **口头提示**：指给导师看两行 `torch.where` 利用 `pending & head` 和 `pending & ~head` 精确保护已合法位置不被覆写，只对仍处于 `pending=True` 的槽位写入新候选实体。

---

### 5. Step 4（对应 PPT 第 3、6 页：冲突检测与循环终止）

- **位置 1（二分查找辅助方法 `_contains`）**：[src/py/experiments/formal_v1/mechanism_sampling.py:L31-L35](src/py/experiments/formal_v1/mechanism_sampling.py#L31-L35)

```python
    def _contains(self, keys):
        if not self.keys.numel():
            return torch.zeros_like(keys, dtype=torch.bool)
        indices = torch.searchsorted(self.keys, keys)  # ← 汇报重点
        return (indices < self.keys.numel()) & (self.keys[indices.clamp_max(self.keys.numel()-1)] == keys)  # ← 汇报重点
```

- **位置 2（批量编码、掩码更新、提前退出与轮次耗尽异常）**：[src/py/experiments/formal_v1/mechanism_sampling.py:L93-L108](src/py/experiments/formal_v1/mechanism_sampling.py#L93-L108)

```python
            keys = (out[:,:,0]*self.r+out[:,:,1])*self.n+out[:,:,2]
            collision = self._contains(keys)
            unchanged = (out == pos[:,None,:]).all(-1)
            duplicates = self._duplicates(keys, pending) if self.unique else torch.zeros_like(pending)
            if self.observe:
                records.append({'pending':int(pending.sum().item()),
                                'original_rejections':int((pending & unchanged).sum().item()),
                                'known_rejections':int((pending & collision & ~unchanged).sum().item()),
                                'duplicate_rejections':int((pending & duplicates & ~collision & ~unchanged).sum().item())})
            pending = collision | unchanged | duplicates  # ← 汇报重点
            if not pending.any().item():  # ← 汇报重点
                if self.observe:
                    self.last_observation = {'directions':head.clone(), 'rounds':records,
                                             'proposals_drawn':(round_index+1)*len(pos)*self.k}
                return out
        raise RuntimeError('Mechanism sampler exhausted 64/configured rejection rounds')
```

- **口头提示**：指给导师看把 `[B, K, 3]` 批量编码成 64 位整数后，用 `torch.searchsorted` + `clamp_max` 越界保护 + 等值比对做并行二分冲突检测，合成 `pending = collision | unchanged | duplicates`（M10 中 `duplicates` 全 `False`），一旦 `not pending.any().item()` 立即退出返回，若耗尽 64 轮则抛出 `RuntimeError` 杜绝原论文假阴性兜底。
