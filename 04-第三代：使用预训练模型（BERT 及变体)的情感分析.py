from transformers import BertTokenizer, BertForSequenceClassification
from torch.nn.functional import softmax
import torch

# 加载预训练的BERT模型和分词器
model_name = "google-bert/bert-base-chinese"  # 这里使用的是针对中文的预训练模型
model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
tokenizer = BertTokenizer.from_pretrained(model_name)

# 准备输入数据
texts = ["这场球赛真不错，非常开心！", "这场球赛很糟糕，我不喜欢。"]

# 编码文本
encoded_input = tokenizer(texts, return_tensors='pt', padding=True, truncation=True, max_length=512)

# 预测情感
with torch.no_grad():
    outputs = model(**encoded_input)
    predictions = softmax(outputs.logits, dim=1)

# 输出结果
for text, prediction in zip(texts, predictions):
    print(f"文本：{text}")
    print(f"情感倾向：{'正面' if prediction.argmax() == 1 else '负面'}，置信度：{prediction.max().item():.4f}")
