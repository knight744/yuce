# 胃肠外科术中低体温 XGBoost 在线预警计算器部署指南

## 一、本地运行（用于答辩演示与论文截图）
1. 将本压缩包全部文件与 `连续版_Step2_最终入模特征数据集.xlsx` 放在同一个文件夹下（如 `D:\hypothermia_web`）。
2. 打开 Anaconda Prompt，安装 Streamlit（若尚未安装）：
   `pip install streamlit -i https://pypi.tuna.tsinghua.edu.cn/simple`
3. 导出冻结模型（约 30 秒，仅需运行一次）：
   `python 1_训练并保存XGBoost模型.py`
4. 启动交互式网页计算器：
   `streamlit run app.py`
5. 浏览器将自动打开 `http://localhost:8501`，点击左侧快捷按钮即可一键演示高危病例（#151）与低危病例（#521）并截取高清图用于论文图 3-10。

## 二、免费公网部署（生成可扫码访问的在线网址）
1. 在 GitHub 新建一个公开仓库（Public Repository）。
2. 上传以下 5 个文件到仓库根目录：
   - `app.py`
   - `xgb_hypothermia_model.json`（由第一步脚本生成）
   - `model_meta.json`（由第一步脚本生成）
   - `requirements.txt`
   - `packages.txt`（确保云端 Linux 正常显示中文字体）
3. 登录 https://share.streamlit.io ，绑定 GitHub 账号，点击 "Create app"，选择该仓库与 `app.py`，点击 Deploy 即可在 2 分钟内获得永久免费公网链接。
