# 眸指 · 摄像头鼠标

**眼睛看哪儿，光标去哪儿；手指一捏，就是点击。**

不用买眼动仪，一个普通摄像头就够了。纯本地推理，画面不出设备，断网可用。

包含两个**互相独立**的程序，可以只用其中一个：

| 程序 | 模式 | 一句话 |
|---|---|---|
| `gaze_control.py` | 眼动 | Vision Pro 那套「看 + 捏」：视线移动光标，拇指食指捏合即点击 |
| `hand_control.py` | 手势 | 只认食指和拇指：指尖移到哪光标到哪，捏合点击、捏住拖拽、捏住不动右键 |

## 快速开始

需要 Python 3.11（3.10 / 3.12 一般也行）。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python gaze_control.py     # 眼动模式
python hand_control.py     # 手势模式
```

Windows 下更省事：直接双击 `run_gaze.bat` 或 `run_hand.bat`。脚本会自己建虚拟环境、装依赖（走清华源），完成后自动启动，第一次大概要几分钟。

## 眼动模式

```bash
python gaze_control.py --camera 0        # 指定摄像头
python gaze_control.py --no-control      # 演示模式，不真的动鼠标
```

1. 按 `C` 开始校准：屏幕出现 9 个白点，**盯住当前白点、保持头部不动、按空格**，依次走完 9 个点
2. 校准完成后按 `空格` 开启控制，再按一次暂停
3. 眼睛看哪，光标去哪；**拇指 + 食指捏合** = 点击

校准结果会写进 `gaze_calib.json`，下次直接可用，按 `空格` 就能用。但换了屏幕、挪了椅子、改了坐姿都建议按 `C` 重新校准——视线的二次多项式拟合对这些很敏感。

## 手势模式

1. 运行后按 `空格` 开启
2. 只伸出**食指**（拇指收着）移动光标，中指无名指小指随便放，程序完全忽略
3. 动作对照：

| 手势 | 效果 |
|---|---|
| 食指伸出移动 | 光标跟随 |
| 拇指 + 食指快速捏合 | 左键单击 |
| 捏住不放并移动 | 拖拽（真按住不放） |
| 捏住原地不动约 0.7 秒 | 右键单击 |
| 食指 + 拇指张成 L 形，上下移动 | 滚轮滚动 |

## 紧急停止

两个程序都接了 `pyautogui` 的 FAILSAFE：**把真鼠标甩到屏幕左上角，程序立刻抛异常停下**，这是最可靠的一键刹车。或者按 `Q` / `Esc` 退出窗口。

## 实现要点

- **视线 = 虹膜在眼眶内的相对位置**。用 MediaPipe FaceMesh 的虹膜关键点（468 / 473）分别对左右眼算 `(虹膜 - 眼角) / (对侧眼角 - 眼角)`，两眼中值作为视线比例
- **9 点校准 → 二次多项式最小二乘拟合**。把 `[1, gx, gy, gx², gx·gy, gy²]` 拟合到屏幕坐标，能吃掉一部分镜头畸变和非线性；用 `np.linalg.lstsq` 求解，校准数据存 JSON
- **OneEuro 滤波**抗抖。两个模式参数不同：眼动 `mincutoff=0.5, beta=0.004`（更稳），手势 `1.1 / 0.025`（跟手）
- **手势用指尖区映射**：把画面中间 64% × 56% 的区域线性映射到整个屏幕，边缘留死区，避免手一抖光标飞出屏幕
- **捏合判定用比值**：`dist(拇指尖, 食指尖) / dist(手腕, 中指根)`，和手离镜头远近无关；按下 / 松开的阈值分开（0.30 / 0.46）做迟滞，防止临界抖动反复触发点击
- **永不触碰 (0,0)**：光标坐标钳在 `[1, W-2] × [1, H-2]`，因为左上角是 FAILSAFE 触发点

## 目录结构

```
.
├── gaze_control.py     # 眼动模式：FaceMesh 虹膜 + 手部捏合
├── hand_control.py     # 手势模式：Hands 21 点 + 捏合状态机
├── requirements.txt    # mediapipe / opencv-contrib-python / numpy / pyautogui
├── run_gaze.bat        # 一键启动（自动建 venv + 装依赖）
└── run_hand.bat
```

`gaze_calib.json` 是运行时生成的个人校准文件，已在 `.gitignore` 里，不会进仓库。

## 已知限制

- 单屏。多屏只会映射到主屏
- 摄像头默认 640×480、单人、正面。光线太暗或逆光会丢关键点
- 眼动精度受**头部姿态**影响极大，校准后别乱动椅子高度和屏幕角度
- 戴眼镜一般能用，但镜片反光严重时校准会飘
- 只支持 Windows 的 DSHOW 后端参数；macOS / Linux 上把 `cv2.CAP_DSHOW` 去掉即可

## 依赖与许可

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) — Apache-2.0
- [OpenCV](https://opencv.org/) — Apache-2.0
- [PyAutoGUI](https://github.com/asweigart/pyautogui) — BSD-3-Clause

本项目代码：[MIT](LICENSE)
