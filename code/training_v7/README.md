# V7 最终数据补充

从 V6 最优 `final_model` 继续普通交叉熵全参数微调。输出保持653类 Top-1；规范化标题只用于去重和防泄漏，tokenizer 使用原始标题。

```powershell
cd "D:\data\model\模型训练\title_function_training_v7"
node .\run.js prepare
node .\run.js preflight
node .\run.js smoke
node .\run.js train
```

恢复中断运行：

```powershell
node .\run.js train --resume-run "D:\data\model\模型训练\title_function_training_v7\runs\被中断目录"
```

不要在挑选训练方案期间运行旧测试集。最终模型冻结后只运行一次：

```powershell
node .\run.js test --run-dir "D:\data\model\模型训练\title_function_training_v7\runs\正式运行目录"
```
