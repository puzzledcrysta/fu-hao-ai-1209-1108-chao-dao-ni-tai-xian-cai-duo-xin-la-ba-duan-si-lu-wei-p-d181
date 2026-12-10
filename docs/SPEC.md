# 接口与数据契约规范 (`nbti_draw_break`)

## 1. 核心业务实体：拉拔道次记录 (`DrawingPassRecord`)

每条拉拔道次记录包含以下 12 个业务字段：

| 字段名 | 类型 | 单位 / 约束 | 说明 |
| --- | --- | --- | --- |
| `spool_id` | `str` | 非空字符串 | 线盘唯一编号，例如 `SP-2026-001` |
| `die_pass_no` | `int` | `>= 1` | 拉拔道次序号 |
| `filament_count` | `float` | `> 0` | 铌钛超导芯丝数量（允许含大偏移基数） |
| `area_reduction_pct` | `float` | `(0.0, 60.0]` | 本道次断面缩减率（百分比） |
| `draw_tension_n` | `float` | `(0.0, 20000.0)` | 拉拔张力读数（牛顿），异常哨兵值将被隔离 |
| `die_angle_deg` | `float` | `(2.0, 45.0]` | 拉丝模半角（度） |
| `lubricant_temp_c` | `float` | `[-10.0, 180.0]` | 润滑液温度（摄氏度） |
| `copper_ratio` | `float` | `(0.1, 12.0]` | 铜超比（Cu/NbTi 截面积比） |
| `break_rate_per_km` | `float` | `>= 0.0` | 观测每公里断丝率（次/km） |
| `wire_length_m` | `float` | `>= 0.0` | 道次统计有效线长（米，允许含大偏移基数） |
| `is_dummy_pass` | `bool` | `True / False` | 是否为穿模引线或微批填充虚道次 |
| `pass_ts` | `int` | Unix 毫秒/秒戳 | 道次采样时间戳，用于时间窗截断过滤 |

规范排序键定义为 `(spool_id, die_pass_no, pass_ts)`。

## 2. 特征向量与数值约定

模型使用 6 维缩放特征向量（顺序固定）：

1. `area_reduction_pct`
2. `draw_tension_n`
3. `die_angle_deg`
4. `lubricant_temp_c`
5. `copper_ratio`
6. `filament_density`（由 `filament_count` 与 `wire_length_m` 平移缩放项派生）

传感器哨兵值判定集合包含：非有限值（`NaN`、`Inf`、`-Inf`）、`<= 0.0` 的张力读数、`<= -900.0` 的占位负值以及 `>= 50000.0` 的溢出错码。

定点归约精度系数：`QUANT_SCALE = 10**12`（12 位十进制小数精度）。

## 3. SQLite WAL 表结构

数据库文件默认启用 `PRAGMA journal_mode=WAL`、`PRAGMA synchronous=NORMAL` 与 `PRAGMA foreign_keys=ON`，包含 4 张核心表：

### 3.1 `die_schedules`
保存配模基线与特征缩放锚点版本：
- `schedule_id TEXT PRIMARY KEY`
- `version INTEGER NOT NULL UNIQUE`
- `is_active INTEGER NOT NULL`
- `feature_means_json TEXT NOT NULL`
- `feature_scales_json TEXT NOT NULL`
- `feature_anchors_json TEXT NOT NULL`
- `base_tension_n REAL NOT NULL`
- `max_break_threshold REAL NOT NULL`
- `created_ts INTEGER NOT NULL`

### 3.2 `wire_checkpoints`
保存模型参数检查点与张力补偿状态：
- `checkpoint_id TEXT PRIMARY KEY`
- `schedule_version INTEGER NOT NULL`
- `step_index INTEGER NOT NULL`
- `weights_json TEXT NOT NULL`
- `bias REAL NOT NULL`
- `tension_comp_n REAL NOT NULL`
- `total_effective_weight_q INTEGER NOT NULL`
- `state_digest TEXT NOT NULL`
- `is_active INTEGER NOT NULL`
- `created_ts INTEGER NOT NULL`

### 3.3 `spool_commit_log`
保存幂等提交记录、可撤回状态与定点贡献增量：
- `commit_id TEXT PRIMARY KEY`
- `spool_ids_json TEXT NOT NULL`
- `batch_digest TEXT NOT NULL`
- `schedule_version INTEGER NOT NULL`
- `prev_checkpoint_id TEXT NOT NULL`
- `next_checkpoint_id TEXT NOT NULL`
- `delta_payload_json TEXT NOT NULL`
- `status TEXT NOT NULL`（`COMMITTED` / `RETRACTED` / `ROLLED_BACK`）
- `created_ts INTEGER NOT NULL`
- `pass_records_json TEXT NOT NULL DEFAULT '[]'`：提交时的原始道次快照，供混批部分撤回时按原管线定点重放；旧库启动时自动 `ALTER TABLE` 补列。

### 3.4 `quarantined_passes`
保存被缩颈离群门控拦截或传感器故障隔离的道次记录：
- `id INTEGER PRIMARY KEY AUTOINCREMENT`
- `commit_id TEXT NOT NULL`
- `spool_id TEXT NOT NULL`
- `die_pass_no INTEGER NOT NULL`
- `pass_ts INTEGER NOT NULL`
- `reason TEXT NOT NULL`
- `risk_score REAL NOT NULL`
- `created_ts INTEGER NOT NULL`

## 4. CLI 命令规范

入口模块：`python3 -m nbti_draw_break.cli`

| 子命令 | 参数 | 返回内容（JSON） |
| --- | --- | --- |
| `demo` | `--db`（可选，默认内存） | 五模式一致性核验摘要、更新后权重、张力补偿量与对账裁决 |
| `bench` | `--items`（默认 600）、`--batches`（默认 30） | 耗时、吞吐率、`tracemalloc` 峰值与常驻内存、线性度检查结果 |
| `fault-replay` | `--db`（可选，默认临时目录） | 并发乐观锁冲突拦截数、回滚后零脏状态核验、迟到线盘撤回恢复精度 |
| `serve` | `--host`（默认 `127.0.0.1`）、`--port`（默认 `18487`）、`--db` | 启动多线程 HTTP 服务 |

## 5. HTTP API 规范

所有接口请求与响应均采用 `application/json; charset=utf-8` 编码：

- `GET /healthz` -> `200 OK`：`{"status": "ok", "active_schedule_version": 1, "active_step": 0}`
- `GET /routes` -> `200 OK`：`{"routes": ["GET /healthz", "GET /routes", "POST /api/wire/spools", "GET /api/wire/schedules", "POST /api/wire/rollback", "GET /api/wire/audit"]}`
- `POST /api/wire/spools` -> 请求体含 `commit_id`、`expected_version`（可选）、`micro_batch_size`（可选）、`window_min_ts`、`window_max_ts`、`passes`（道次列表）；返回 `200 OK`（更新结果与对账摘要）或 `409 Conflict`（乐观锁版本冲突 / 幂等摘要冲突）或 `400 Bad Request`（参数校验错误）。
- `GET /api/wire/schedules` -> 返回全部 `die_schedules` 列表与当前激活 `wire_checkpoint`。
- `POST /api/wire/rollback` -> 请求体支持 `target_version`（配模回滚）或 `retract_spool_id`（迟到线盘撤回）；返回 `200 OK` 及恢复后的检查点信息。配模回滚响应额外含 `purged_quarantine_count`（被作废批次清理的告警条数）；线盘撤回响应额外含 `partially_retracted_commit_ids`（混批中仅剔除坏线盘、好线盘继续生效的提交）、`purged_quarantine_count` 与 `exact_replay_used`（是否走与留存线盘重算逐位一致的定点重放）。
- `GET /api/wire/audit` -> 返回最近提交历史、隔离道次统计及暂扣线盘评估报告。隔离道次仅统计状态仍为 `COMMITTED` 的提交；`RETRACTED` / `ROLLED_BACK` 提交的告警不在当班台账中出现。
