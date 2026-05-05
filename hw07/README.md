# HW07 胸部X光肺炎影像分类
## 环境安装
pip install -r requirements.txt

## 数据集放置
将数据集 chest_xray 放在同级目录下
目录结构：
chest_xray/
├─train
├─test
└─val

## 运行命令
python train.py

## 功能说明
1. 自动加载数据集并划分训练集、验证集
2. 自建CNN完成肺炎二分类识别
3. 自动生成损失精度曲线、混淆矩阵
4. 终端输出完整分类评估报告
5. 所有结果图片自动保存至figures文件夹