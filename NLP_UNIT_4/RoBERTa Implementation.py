import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from datasets import Dataset
import pandas as pd
from dataset import df

# Load tokenizer
tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

# Convert dataset
dataset = Dataset.from_pandas(df)

def tokenize(example):
    return tokenizer(example['text'], padding='max_length', truncation=True)

dataset = dataset.map(tokenize)

dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

# Load model
model = RobertaForSequenceClassification.from_pretrained('roberta-base')

# Training setup
optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)

# Training loop
model.train()

for epoch in range(3):
    total_loss = 0

    for batch in dataset:
        optimizer.zero_grad()

        input_ids = batch['input_ids'].unsqueeze(0)
        attention_mask = batch['attention_mask'].unsqueeze(0)
        labels = torch.tensor([batch['label']])

        outputs = model(input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels)

        loss = outputs.loss
        total_loss += loss.item()

        loss.backward()
        optimizer.step()

    print(f"RoBERTa Epoch {epoch+1}, Loss: {total_loss}")