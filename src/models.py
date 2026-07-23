import os

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class TeacherMLP(nn.Module):
    def __init__(self, in_dim, n_tasks, hidden_dim=512, proj_dim=256, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Linear(hidden_dim, proj_dim)
        self.head = nn.Linear(hidden_dim, n_tasks)

    def forward(self, x):
        h = self.net(x)
        return self.head(h), self.proj(h)


class ChemBERTaStudent(nn.Module):
    def __init__(self, model_path, n_tasks, proj_dim=256, dropout=0.1):
        super().__init__()
        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"missing local ChemBERTa directory: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        self.encoder = AutoModel.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, proj_dim)
        self.head = nn.Linear(hidden, n_tasks)

    def encode(self, smiles_list, device):
        toks = self.tokenizer(
            smiles_list,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        toks = {k: v.to(device) for k, v in toks.items()}
        out = self.encoder(**toks)
        cls = out.last_hidden_state[:, 0]
        return cls

    def forward(self, smiles_list, device):
        h = self.encode(smiles_list, device)
        h = self.dropout(h)
        return self.head(h), self.proj(h)
