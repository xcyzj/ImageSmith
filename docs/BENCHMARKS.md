# 基准测试

## 36 页测试集（DeepSeek 翻译，NAS + OpenVINO）

- 环境：NAS（i3-8100，4 核），Docker 容器，CPU 推理；CTD 走 OpenVINO；翻译 DeepSeek
- 输入：36 页漫画（01–36）
- 并发：单页串行（max_concurrent=1）
- 总耗时：约 4 分 18 秒（36 页），每页 4.1–17.3s，平均 7.02s / 中位 6.37s

### 各阶段耗时（秒）

| 页 | 检测 | OCR | 合并 | 翻译 | 擦字 | 排版 | 总计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | 1.64 | 0.57 | 3.75 | 2.68 | 2.62 | 0.33 | 9.49 |
| 02 | 1.04 | 0.42 | 2.65 | 1.91 | 1.41 | 0.17 | 6.19 |
| 03 | 0.67 | 0.28 | 2.25 | 2.43 | 2.27 | 0.05 | 5.68 |
| 04 | 0.57 | 0.35 | 2.27 | 3.15 | 2.91 | 0.06 | 6.39 |
| 05 | 0.94 | 0.54 | 2.50 | 9.02 | 7.58 | 0.20 | 13.19 |
| 06 | 0.32 | 0.91 | 2.49 | 1.04 | 0.68 | 0.43 | 5.20 |
| 07 | 0.42 | 0.78 | 2.58 | 0.98 | 0.70 | 0.30 | 5.14 |
| 08 | 0.30 | 0.57 | 2.41 | 1.25 | 1.11 | 0.03 | 4.56 |
| 09 | 0.36 | 0.81 | 2.37 | 1.66 | 2.98 | 0.04 | 6.83 |
| 10 | 0.30 | 0.74 | 3.12 | 1.90 | 1.72 | 0.02 | 6.12 |
| 11 | 0.41 | 0.50 | 2.70 | 2.56 | 0.72 | 0.22 | 6.40 |
| 12 | 1.10 | 0.48 | 2.65 | 2.68 | 2.66 | 0.14 | 7.77 |
| 13 | 0.34 | 0.63 | 2.65 | 1.27 | 1.06 | 0.16 | 5.06 |
| 14 | 0.35 | 0.37 | 2.65 | 0.58 | 0.34 | 0.13 | 4.09 |
| 15 | 1.71 | 1.20 | 4.27 | 6.57 | 5.68 | 0.36 | 17.28 |
| 16 | 1.25 | 0.77 | 2.97 | 3.01 | 2.43 | 0.25 | 8.79 |
| 17 | 0.37 | 0.47 | 2.55 | 1.38 | 1.20 | 0.19 | 4.96 |
| 18 | 0.64 | 0.63 | 2.88 | 1.36 | 1.21 | 0.17 | 5.69 |
| 19 | 0.74 | 1.29 | 2.79 | 1.40 | 0.37 | 0.07 | 6.30 |
| 20 | 0.34 | 0.47 | 2.46 | 0.90 | 0.77 | 0.15 | 4.32 |
| 21 | 0.27 | 0.65 | 2.36 | 1.91 | 1.78 | 0.18 | 5.36 |
| 22 | 1.14 | 0.75 | 2.63 | 1.44 | 1.09 | 0.34 | 6.41 |
| 23 | 0.83 | 0.32 | 2.56 | 2.61 | 2.24 | 0.03 | 6.36 |
| 24 | 0.73 | 1.40 | 3.17 | 5.05 | 3.77 | 0.12 | 10.55 |
| 25 | 0.97 | 0.28 | 2.42 | 2.02 | 1.78 | 0.07 | 5.76 |
| 26 | 1.16 | 0.38 | 2.93 | 1.98 | 2.13 | 0.12 | 7.59 |
| 27 | 0.83 | 0.82 | 2.84 | 1.72 | 1.32 | 0.27 | 6.47 |
| 28 | 1.07 | 0.44 | 2.67 | 3.85 | 2.99 | 0.22 | 8.26 |
| 29 | 0.69 | 1.08 | 2.78 | 2.22 | 1.60 | 0.06 | 6.87 |
| 30 | 0.97 | 0.81 | 2.84 | 4.41 | 5.89 | 0.20 | 11.64 |
| 31 | 0.53 | 0.24 | 2.62 | 1.36 | 1.01 | 0.07 | 4.83 |
| 32 | 0.97 | 0.38 | 2.55 | 1.85 | 2.13 | 0.15 | 6.50 |
| 33 | 0.95 | 0.33 | 2.45 | 0.39 | 0.19 | 0.09 | 4.21 |
| 34 | 1.14 | 0.54 | 3.01 | 1.82 | 1.53 | 0.17 | 7.29 |
| 35 | 0.76 | 1.37 | 3.41 | 3.44 | 2.58 | 0.09 | 9.07 |
| 36 | 1.11 | 0.50 | 2.76 | 1.67 | 1.09 | 0.19 | 6.24 |

## 示例图（36 套）

每套：原图在上、译图在下。

**01**

<img src="benchmarks/01-before.jpg" width="640" />

<img src="benchmarks/01-after.jpg" width="640" />

**02**

<img src="benchmarks/02-before.jpg" width="640" />

<img src="benchmarks/02-after.jpg" width="640" />

**03**

<img src="benchmarks/03-before.jpg" width="640" />

<img src="benchmarks/03-after.jpg" width="640" />

**04**

<img src="benchmarks/04-before.jpg" width="640" />

<img src="benchmarks/04-after.jpg" width="640" />

**05**

<img src="benchmarks/05-before.jpg" width="640" />

<img src="benchmarks/05-after.jpg" width="640" />

**06**

<img src="benchmarks/06-before.jpg" width="640" />

<img src="benchmarks/06-after.jpg" width="640" />

**07**

<img src="benchmarks/07-before.jpg" width="640" />

<img src="benchmarks/07-after.jpg" width="640" />

**08**

<img src="benchmarks/08-before.jpg" width="640" />

<img src="benchmarks/08-after.jpg" width="640" />

**09**

<img src="benchmarks/09-before.jpg" width="640" />

<img src="benchmarks/09-after.jpg" width="640" />

**10**

<img src="benchmarks/10-before.jpg" width="640" />

<img src="benchmarks/10-after.jpg" width="640" />

**11**

<img src="benchmarks/11-before.jpg" width="640" />

<img src="benchmarks/11-after.jpg" width="640" />

**12**

<img src="benchmarks/12-before.jpg" width="640" />

<img src="benchmarks/12-after.jpg" width="640" />

**13**

<img src="benchmarks/13-before.jpg" width="640" />

<img src="benchmarks/13-after.jpg" width="640" />

**14**

<img src="benchmarks/14-before.jpg" width="640" />

<img src="benchmarks/14-after.jpg" width="640" />

**15**

<img src="benchmarks/15-before.jpg" width="640" />

<img src="benchmarks/15-after.jpg" width="640" />

**16**

<img src="benchmarks/16-before.jpg" width="640" />

<img src="benchmarks/16-after.jpg" width="640" />

**17**

<img src="benchmarks/17-before.jpg" width="640" />

<img src="benchmarks/17-after.jpg" width="640" />

**18**

<img src="benchmarks/18-before.jpg" width="640" />

<img src="benchmarks/18-after.jpg" width="640" />

**19**

<img src="benchmarks/19-before.jpg" width="640" />

<img src="benchmarks/19-after.jpg" width="640" />

**20**

<img src="benchmarks/20-before.jpg" width="640" />

<img src="benchmarks/20-after.jpg" width="640" />

**21**

<img src="benchmarks/21-before.jpg" width="640" />

<img src="benchmarks/21-after.jpg" width="640" />

**22**

<img src="benchmarks/22-before.jpg" width="640" />

<img src="benchmarks/22-after.jpg" width="640" />

**23**

<img src="benchmarks/23-before.jpg" width="640" />

<img src="benchmarks/23-after.jpg" width="640" />

**24**

<img src="benchmarks/24-before.jpg" width="640" />

<img src="benchmarks/24-after.jpg" width="640" />

**25**

<img src="benchmarks/25-before.jpg" width="640" />

<img src="benchmarks/25-after.jpg" width="640" />

**26**

<img src="benchmarks/26-before.jpg" width="640" />

<img src="benchmarks/26-after.jpg" width="640" />

**27**

<img src="benchmarks/27-before.jpg" width="640" />

<img src="benchmarks/27-after.jpg" width="640" />

**28**

<img src="benchmarks/28-before.jpg" width="640" />

<img src="benchmarks/28-after.jpg" width="640" />

**29**

<img src="benchmarks/29-before.jpg" width="640" />

<img src="benchmarks/29-after.jpg" width="640" />

**30**

<img src="benchmarks/30-before.jpg" width="640" />

<img src="benchmarks/30-after.jpg" width="640" />

**31**

<img src="benchmarks/31-before.jpg" width="640" />

<img src="benchmarks/31-after.jpg" width="640" />

**32**

<img src="benchmarks/32-before.jpg" width="640" />

<img src="benchmarks/32-after.jpg" width="640" />

**33**

<img src="benchmarks/33-before.jpg" width="640" />

<img src="benchmarks/33-after.jpg" width="640" />

**34**

<img src="benchmarks/34-before.jpg" width="640" />

<img src="benchmarks/34-after.jpg" width="640" />

**35**

<img src="benchmarks/35-before.jpg" width="640" />

<img src="benchmarks/35-after.jpg" width="640" />

**36**

<img src="benchmarks/36-before.jpg" width="640" />

<img src="benchmarks/36-after.jpg" width="640" />
