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
        out = self.deep(x)               # (B,1)
        return out.squeeze(1)            # (B,)

class dnn_v1_ext(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_sizes=(512, 256, 128, 64), dropout=0.2):
        super().__init__()
        D = num_numeric + num_binary

        layers = []
        in_dim = D
        for i, h in enumerate(hidden_sizes):
            layers.append(nn.Linear(in_dim, h))
            if i > 0:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            if i > 0 or i < len(hidden_sizes) - 1:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, D)
        out = self.deep(x)               # (B,1)
        return out.squeeze(1)            # (B,)

class dnn_v1_ext_v2(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_sizes=(512, 512, 256, 256, 128, 64), dropout=None):
        super().__init__()
        D = num_numeric + num_binary
        dropouts = [0, 0.2, 0.2, 0.2, 0, 0]
        layers = []
        in_dim = D
        for i, h in enumerate(hidden_sizes):
            layers.append(nn.Linear(in_dim, h))
            if i > 0:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.GELU())
            if dropouts[i] > 0:
                layers.append(nn.Dropout(dropouts[i]))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.deep = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, D)
        out = self.deep(x)               # (B,1)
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
    def __init__(self, num_numeric, num_binary, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        D = num_numeric + num_binary

        self.rnn = nn.RNN(
            input_size=D,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="relu",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.bn = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B, D)
        x_seq = x.unsqueeze(1)             # (B, 1, D) — fake sequence
        rnn_out, _ = self.rnn(x_seq)       # (B, 1, H)
        last_out = rnn_out[:, -1, :]       # (B, H)

        out = self.bn(last_out)
        out = self.relu(out)
        out = self.drop(out)
        out = self.fc(out)
        return out.squeeze(1)

class rnn_v2(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        D = num_numeric + num_binary
        self.wide = nn.Linear(D, 1)
        self.rnn = nn.RNN(
            input_size=D,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="relu",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.bn = nn.BatchNorm1d(hidden_size)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B, D)
        wide_out = self.wide(x)          # (B,1)
        x_seq = x.unsqueeze(1)             # (B, 1, D) — fake sequence
        rnn_out, _ = self.rnn(x_seq)       # (B, 1, H)
        last_out = rnn_out[:, -1, :]       # (B, H)

        out = self.bn(last_out)
        out = self.relu(out)
        out = self.drop(out)
        out = self.fc(out)
        out = wide_out + out        # (B,1)
        return out.squeeze(1)
    
class lstm_v1(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        D = num_numeric + num_binary

        self.rnn = nn.LSTM(input_size=D, hidden_size=hidden_size, num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x: (B, D)

        x_seq = x.unsqueeze(1)           # (B,1,D)
        rnn_out, _ = self.rnn(x_seq)     # (B,1,H)
        rnn_out = rnn_out[:, -1, :]      # (B,H)
        deep_out = self.fc(rnn_out)      # (B,1)

        return deep_out.squeeze(1)            # (B,)

class lstm_v2(nn.Module):
    def __init__(self, num_numeric, num_binary, hidden_size=128, num_layers=2, dropout=0.2):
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