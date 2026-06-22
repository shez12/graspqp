# L10 手 + 自定义物体：快速使用指南

面向在本地用 **LinkerHand L10** 对自定义 mesh 做抓取合成与可视化的最短路径。完整安装见 [README.md](README.md)，手部资产说明见 [docs/adding_hand.md](docs/adding_hand.md)。

## 0. 环境

```bash
conda activate graspqp
cd ~/work/graspqp   # 仓库根目录
```

## 1. 准备物体 mesh

在 `mesh/` 下为每个物体建一个文件夹，文件夹名即 `object_code_list` 中的名称：

```
mesh/
└── sphere/              # object_code = sphere
    └── sphere-42.obj    # 至少一个 .obj 文件
```

要求：

- 格式：`.obj`（目录下多个 obj 时会用第一个，建议只放一个）
- 顶点数：**≥ 100**（过少会报错，可先 subdivide）
- 单位：米（m）；尺寸应与手匹配（例如球体直径约 8–10 cm）
- 训练结果会写到：`mesh/<object_code>/grasp_predictions/`

## 2. 抓取优化（fit）

以 `sphere` + `l10` 为例：

```bash
python scripts/fit.py \
  --data_root_path mesh \
  --object_code_list sphere \
  --hand_name l10 \
  --energy_type graspqp \
  --n_contact 12 \
  --batch_size 32 \
  --n_iter 1500 \
  --w_pen 500 \
  --w_spen 30
```

常用参数：

| 参数 | 含义 |
|------|------|
| `--object_code_list` | 物体文件夹名，可多个：`cup mug` |
| `--n_contact` | 接触点数，需与可视化 `--num_contacts` 一致 |
| `--w_pen` | 手-物体穿模惩罚（`E_pen`，越大越不易插入物体） |
| `--w_spen` | 手自身互穿惩罚（`E_spen`，用 `penetration_points.json`） |

输出路径：

```
mesh/sphere/grasp_predictions/l10/12_contacts/graspqp/default/*.dexgrasp.pt
```

## 3. 可视化抓取结果

```bash
python scripts/vis/visualize_result.py \
  --dir mesh/sphere/grasp_predictions \
  --obj_path mesh/sphere \
  --hand_name l10 \
  --num_contacts 12_contacts \
  --energy graspqp \
  --vis_dir _vis \
  --show
```

说明：

- `--dir` 指向 `grasp_predictions` 目录（脚本会自动拼接 `l10/12_contacts/graspqp/default/`）
- `--obj_path` 为物体 mesh 所在目录（与 Step 1 一致）
- HTML 保存在 `_vis/`，浏览器会自动打开

## 4.（可选）检查手部配置

```bash
# 手模型 + 接触点
python scripts/vis/visualize_hand_model.py --hand_name l10

# 自碰撞穿透球
python scripts/vis/visualize_hand_model.py --hand_name l10 --show_penetration_points

# collision mesh 与 SDF 是否对齐（改 collision 后建议看一眼）
python scripts/vis/visualize_hand_model.py --hand_name l10 --show_occupancy_grid
```

L10 资产维护脚本（修改 URDF / mesh 后按需重跑）：

```bash
python scripts/gen_l10_contact_meshes.py      # 接触 patch
python scripts/gen_l10_penetration_points.py  # 自碰撞球
python scripts/gen_l10_collision_meshes.py --update-urdf  # 简化 collision + 更新 URDF
```

## 5. 穿模排查

| 现象 | 可能原因 | 处理 |
|------|----------|------|
| 手指插入物体 | `E_pen` 偏弱或 collision mesh 不准 | 增大 `--w_pen`；重跑 `gen_l10_collision_meshes.py` |
| 手指互相插入 / 拇指根部穿模 | `E_spen` 偏弱或穿透球未覆盖 | 增大 `--w_spen`；重跑 `gen_l10_penetration_points.py` |
| occupancy 点云与手型错位 | collision mesh 有问题 | `--show_occupancy_grid` 检查，必要时调 `gen_l10_collision_meshes.py` 里 `shrink` |

## 6. 换一个新物体

1. `mesh/my_object/my_object.obj`
2. `--object_code_list my_object`
3. 可视化时改 `--dir mesh/my_object/grasp_predictions`、`--obj_path mesh/my_object`
