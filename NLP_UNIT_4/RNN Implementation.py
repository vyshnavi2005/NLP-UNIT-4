import torch
import torch.nn as nn

# Dummy input (batch_size=2, sequence_length=3)
x = torch.randint(0, 10, (2, 3))

class SimpleRNN(nn.Module):
    def __init__(self):
        super(SimpleRNN, self).__init__()
        self.embedding = nn.Embedding(10, 5)
        self.rnn = nn.RNN(5, 4, batch_first=True)
        self.fc = nn.Linear(4, 1)

    def forward(self, x):
        x = self.embedding(x)
        out, _ = self.rnn(x)
        out = self.fc(out[:, -1, :])
        return out

model = SimpleRNN()

output = model(x)

print("Input:\n", x)
print("Output:\n", output)