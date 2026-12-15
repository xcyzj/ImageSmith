# 基准测试

## 36 页测试集（DeepSeek 翻译）

- 环境：本机 Ryzen 5700X，CPU 推理，`IMAGESMITH_TRANSLATOR=deepseek`
- 输入：36 页漫画（01–36）
- 输出：`out/readme_ds36/`（与输入同编号）
- 总耗时：5 分 23 秒（36 页），每页 4.4–14.7s

### 各阶段耗时（秒）

| 页 | 检测 | OCR | 合并 | 翻译 | 擦字 | 排版 | 总计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | 0.96 | 0.33 | 3.04 | 2.73 | 2.68 | 0.27 | 7.81 |
| 02 | 3.15 | 0.23 | 2.88 | 3.05 | 2.53 | 0.18 | 9.49 |
| 03 | 0.61 | 0.23 | 3.11 | 3.47 | 3.24 | 0.10 | 7.52 |
| 04 | 0.63 | 0.21 | 2.74 | 3.96 | 3.67 | 0.09 | 7.64 |
| 05 | 0.75 | 0.25 | 2.77 | 8.39 | 7.16 | 0.20 | 12.36 |
| 06 | 0.50 | 0.50 | 2.83 | 1.94 | 1.65 | 0.38 | 6.15 |
| 07 | 0.52 | 0.55 | 2.89 | 1.91 | 1.61 | 0.25 | 6.15 |
| 08 | 0.41 | 0.29 | 2.64 | 2.31 | 2.10 | 0.07 | 5.72 |
| 09 | 0.45 | 0.51 | 2.65 | 2.53 | 3.37 | 0.09 | 7.37 |
| 10 | 0.43 | 0.28 | 2.77 | 2.60 | 2.35 | 0.07 | 6.16 |
| 11 | 0.52 | 0.34 | 2.79 | 3.51 | 1.60 | 0.20 | 7.35 |
| 12 | 0.86 | 0.27 | 2.85 | 3.49 | 3.40 | 0.18 | 8.28 |
| 13 | 0.47 | 0.35 | 2.70 | 2.28 | 2.00 | 0.17 | 5.97 |
| 14 | 0.45 | 0.19 | 2.68 | 1.55 | 1.33 | 0.15 | 5.03 |
| 15 | 1.04 | 0.45 | 3.87 | 7.63 | 5.19 | 0.33 | 14.69 |
| 16 | 1.19 | 0.48 | 3.21 | 3.96 | 3.07 | 0.33 | 9.57 |
| 17 | 0.56 | 0.45 | 3.07 | 2.32 | 2.07 | 0.22 | 6.61 |
| 18 | 0.71 | 0.40 | 2.80 | 2.51 | 2.32 | 0.22 | 6.64 |
| 19 | 0.77 | 0.87 | 3.12 | 1.51 | 0.23 | 0.10 | 6.38 |
| 20 | 0.48 | 0.28 | 2.66 | 2.00 | 1.80 | 0.15 | 5.57 |
| 21 | 0.44 | 0.34 | 2.62 | 2.61 | 2.43 | 0.16 | 6.17 |
| 22 | 0.98 | 0.44 | 3.31 | 2.68 | 2.06 | 0.35 | 7.83 |
| 23 | 0.53 | 0.14 | 2.72 | 3.11 | 2.78 | 0.08 | 6.58 |
| 24 | 0.73 | 1.04 | 3.14 | 5.86 | 4.38 | 0.15 | 10.97 |
| 25 | 0.68 | 0.17 | 2.71 | 3.27 | 3.02 | 0.10 | 6.94 |
| 26 | 0.88 | 0.28 | 2.96 | 3.00 | 3.05 | 0.16 | 8.21 |
| 27 | 0.77 | 0.53 | 2.84 | 2.52 | 2.11 | 0.21 | 6.87 |
| 28 | 0.86 | 0.28 | 2.76 | 4.78 | 4.03 | 0.26 | 8.95 |
| 29 | 0.71 | 0.69 | 2.88 | 3.02 | 2.29 | 0.09 | 7.42 |
| 30 | 0.89 | 0.57 | 3.00 | 4.55 | 5.06 | 0.22 | 11.02 |
| 31 | 0.54 | 0.14 | 2.64 | 2.49 | 2.02 | 0.10 | 5.93 |
| 32 | 0.77 | 0.22 | 2.75 | 3.10 | 3.24 | 0.17 | 7.51 |
| 33 | 0.76 | 0.16 | 2.73 | 0.63 | 0.12 | 0.12 | 4.40 |
| 34 | 0.91 | 0.34 | 2.96 | 2.66 | 2.31 | 0.19 | 7.62 |
| 35 | 0.73 | 0.84 | 2.97 | 4.18 | 3.31 | 0.11 | 8.83 |
| 36 | 0.89 | 0.29 | 2.90 | 2.61 | 1.95 | 0.18 | 6.87 |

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
