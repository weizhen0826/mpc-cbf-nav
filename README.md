# 基於 MPC 與 CBF 的自走車避障控制

在相同的模型預測控制（MPC）架構下，比較**有、無離散控制障礙函數（CBF）** 對 TurtleBot3 Burger 避障的影響。

- 影片（無雜訊）：https://youtu.be/WOGbrOeoWaw
- 影片（定位雜訊 2 cm）：https://youtu.be/NIM2mi9jkko

![Gazebo 走廊場景](docs/gazebo_scene.png)

## 方法

兩種控制器的車輛模型、目標函數與輸入限制都相同，只有安全限制不同：

| 方法 | 安全限制 | 意義 |
|---|---|---|
| 無 CBF（`dist`） | h(k+1) + s ≥ 0 | 只要求車輛不進入安全範圍 |
| 有 CBF（`cbf`） | h(k+1) + s ≥ (1 − γ) h(k) | 另外限制接近安全邊界的速率 |

- h 為車輛中心到障礙物圓心距離的平方，減去安全距離的平方；s 為鬆弛變數。
- 安全距離 = 障礙物半徑 + 車身半徑 0.11 m + 安全餘裕 0.09 m。
- 預設 γ = 0.05、預測步數 N = 20、取樣時間 0.1 s。
- 不規則障礙物以多個小圓近似。

## 主要結果

![Gazebo 走廊中的行駛軌跡](docs/gazebo_trajectory.png)

- **提早避讓**：30 個無雜訊隨機場景中，CBF 組保留 1.6 至 7.9 cm 的額外淨空，無 CBF 則貼著安全邊界通過。
- **定位雜訊**：1 至 5 cm 雜訊的 112 次測試中，越過安全邊界的次數為有 CBF 0 次、無 CBF 55 次、無 CBF 但加大餘裕 2 次。
- **CBF 較明確的優勢**是雜訊下轉向較平順；安全性的改善多半可由加大餘裕取得。
- **代價**：平均求解時間增加約 15% 至 53%，且 γ 過小時行進時間明顯變長。

## 環境需求

以 Ubuntu 20.04、ROS Noetic、Gazebo 11、Python 3.8、CasADi 3.6.7（內含 IPOPT）測試。

```bash
sudo apt install ros-noetic-desktop-full ros-noetic-turtlebot3-description \
                 python3-pip python3-matplotlib python3-yaml
pip3 install casadi==3.6.7
```

## 編譯

在專案根目錄（有 `src/` 的那一層）執行：

```bash
source /opt/ros/noetic/setup.bash
catkin_make
source devel/setup.bash
```

## 執行

### Gazebo 比較

兩台車在同一場景從同一位置出發，彼此不會碰撞。藍色為有 CBF，橘色為無 CBF。

```bash
# 無雜訊
roslaunch mpc_cbf_nav compare.launch

# 定位雜訊 2 cm
roslaunch mpc_cbf_nav compare.launch noise:=0.02
```

車輛在模擬時間第 8 秒起跑，約需 1 分鐘抵達終點；按 `Ctrl+C` 結束。

| 參數 | 預設值 | 說明 |
|---|---|---|
| `world` | `corridor_irregular` | 場景，另有 `large_obs`、`multi_obs` 等 |
| `gamma` | `0.05` | CBF 參數，越小越早避讓 |
| `horizon_N` | `20` | 預測步數 |
| `noise` | `0.0` | 定位雜訊標準差 [m]，航向使用相同數值 [rad] |
| `gui`、`rviz` | `true` | 是否開啟 Gazebo、RViz 視窗 |
| `run_tag` | 空白 | 加在輸出檔名後面的標籤 |

結果會存到 `src/mpc_cbf_nav/results/`。檔名結尾為 `_report` 的是報告使用的數據，請勿使用 `run_tag:=report`，以免覆蓋。

### 離線模擬

直接以 Python 執行，不需要開啟 Gazebo。以 `--out` 指定新的資料夾，可避免覆蓋報告數據：

```bash
cd src/mpc_cbf_nav/scripts

# 圓形障礙物：γ、N、隨機場景、定位雜訊
python3 batch_experiments.py --only gamma horizon random noise --out ../results/my_batch

# 不規則走廊：γ、N、定位雜訊
python3 batch_experiments.py --scene corridor_irregular --only gamma horizon noise --trials 8 \
                             --out ../results/my_batch_irregular
```

預設使用 10 個平行程序，可用 `--jobs` 調整。求解時間會因電腦而異。

## 資料夾結構

```
src/mpc_cbf_nav/
├── scripts/
│   ├── mpc_cbf_node.py          MPC 控制器（ROS 節點）
│   ├── batch_experiments.py     離線批次實驗
│   ├── obstacle_shapes.py       不規則障礙物轉為多個小圓
│   ├── make_corridor_world.py   產生不規則走廊的 Gazebo 場景
│   └── plot_results.py          繪製單次執行結果
├── config/params.yaml           控制器參數與場景設定
├── launch/                      compare.launch（兩車比較）、sim.launch（單車）
├── worlds/、urdf/、rviz/        Gazebo 場景、車輛模型、RViz 設定
└── results/                     報告使用的實驗數據
    ├── corridor_irregular_*     Gazebo 走廊
    ├── batch/                   圓形場景與隨機場景（離線）
    ├── batch_irregular/         不規則走廊（離線）
    └── batch_before_solver_fix/ 修正求解器設定前的數據
docs/                            README 使用的圖片
```

## 限制

- 安全限制含鬆弛變數，實驗中沒有越界不代表具有理論上的安全保證。
- 障礙物的位置與形狀皆為已知且固定，未包含感測與辨識誤差。
- Gazebo 的比較為單次執行，主要用於驗證趨勢。
