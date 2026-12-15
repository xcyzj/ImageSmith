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

| 页 | 原图 | 译图 |
|---|---|---|
| 01 | [before](benchmarks/01-before.jpg) | [after](benchmarks/01-after.jpg) |
| 02 | [before](benchmarks/02-before.jpg) | [after](benchmarks/02-after.jpg) |
| 03 | [before](benchmarks/03-before.jpg) | [after](benchmarks/03-after.jpg) |
| 04 | [before](benchmarks/04-before.jpg) | [after](benchmarks/04-after.jpg) |
| 05 | [before](benchmarks/05-before.jpg) | [after](benchmarks/05-after.jpg) |
| 06 | [before](benchmarks/06-before.jpg) | [after](benchmarks/06-after.jpg) |
| 07 | [before](benchmarks/07-before.jpg) | [after](benchmarks/07-after.jpg) |
| 08 | [before](benchmarks/08-before.jpg) | [after](benchmarks/08-after.jpg) |
| 09 | [before](benchmarks/09-before.jpg) | [after](benchmarks/09-after.jpg) |
| 10 | [before](benchmarks/10-before.jpg) | [after](benchmarks/10-after.jpg) |
| 11 | [before](benchmarks/11-before.jpg) | [after](benchmarks/11-after.jpg) |
| 12 | [before](benchmarks/12-before.jpg) | [after](benchmarks/12-after.jpg) |
| 13 | [before](benchmarks/13-before.jpg) | [after](benchmarks/13-after.jpg) |
| 14 | [before](benchmarks/14-before.jpg) | [after](benchmarks/14-after.jpg) |
| 15 | [before](benchmarks/15-before.jpg) | [after](benchmarks/15-after.jpg) |
| 16 | [before](benchmarks/16-before.jpg) | [after](benchmarks/16-after.jpg) |
| 17 | [before](benchmarks/17-before.jpg) | [after](benchmarks/17-after.jpg) |
| 18 | [before](benchmarks/18-before.jpg) | [after](benchmarks/18-after.jpg) |
| 19 | [before](benchmarks/19-before.jpg) | [after](benchmarks/19-after.jpg) |
| 20 | [before](benchmarks/20-before.jpg) | [after](benchmarks/20-after.jpg) |
| 21 | [before](benchmarks/21-before.jpg) | [after](benchmarks/21-after.jpg) |
| 22 | [before](benchmarks/22-before.jpg) | [after](benchmarks/22-after.jpg) |
| 23 | [before](benchmarks/23-before.jpg) | [after](benchmarks/23-after.jpg) |
| 24 | [before](benchmarks/24-before.jpg) | [after](benchmarks/24-after.jpg) |
| 25 | [before](benchmarks/25-before.jpg) | [after](benchmarks/25-after.jpg) |
| 26 | [before](benchmarks/26-before.jpg) | [after](benchmarks/26-after.jpg) |
| 27 | [before](benchmarks/27-before.jpg) | [after](benchmarks/27-after.jpg) |
| 28 | [before](benchmarks/28-before.jpg) | [after](benchmarks/28-after.jpg) |
| 29 | [before](benchmarks/29-before.jpg) | [after](benchmarks/29-after.jpg) |
| 30 | [before](benchmarks/30-before.jpg) | [after](benchmarks/30-after.jpg) |
| 31 | [before](benchmarks/31-before.jpg) | [after](benchmarks/31-after.jpg) |
| 32 | [before](benchmarks/32-before.jpg) | [after](benchmarks/32-after.jpg) |
| 33 | [before](benchmarks/33-before.jpg) | [after](benchmarks/33-after.jpg) |
| 34 | [before](benchmarks/34-before.jpg) | [after](benchmarks/34-after.jpg) |
| 35 | [before](benchmarks/35-before.jpg) | [after](benchmarks/35-after.jpg) |
| 36 | [before](benchmarks/36-before.jpg) | [after](benchmarks/36-after.jpg) |
