import torch.nn as nn

class dnn_v1(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_sizes=(256,128), dropout=0.2):
        super().__init__()
        D = num_numeric + num_binary

        layers = []
        in_dim = D
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, D)
        out = self.wide(x)               # (B,1)
        return out.squeeze(1)            # (B,)

class dnn_v2(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_sizes=(256,128), dropout=0.2):
        super().__init__()
        D = num_numeric + num_binary
        self.wide = nn.Linear(D, 1)

        layers = []
        in_dim = D
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, D)
        wide_out = self.wide(x)          # (B,1)
        deep_out = self.deep(x)          # (B,1)
        out = wide_out + deep_out        # (B,1)
        return out.squeeze(1)            # (B,)

class rnn_v1(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        D = num_numeric + num_binary
        self.wide = nn.Linear(D, 1)

        self.rnn = nn.LSTM(input_size=D, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B, D)
        wide_out = self.wide(x)          # (B,1)

        x_seq = x.unsqueeze(1)           # (B,1,D)
        rnn_out, _ = self.rnn(x_seq)     # (B,1,H)
        rnn_out = rnn_out[:, -1, :]      # (B,H)
        deep_out = self.fc(rnn_out)      # (B,1)

        out = wide_out + deep_out        # (B,1)
        return out.squeeze(1)            # (B,)