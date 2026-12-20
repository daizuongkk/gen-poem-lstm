"""Conditional next-syllable LSTM. Topic embeddings are repeated at every timestep."""
from __future__ import annotations
import torch
from torch import nn
from .data import PAD

class PoetryLSTM(nn.Module):
    def __init__(self,vocab_size,n_topics,embedding_dim,topic_dim,hidden_dim,num_layers,dropout):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=PAD)
        self.topic_embedding=nn.Embedding(n_topics,topic_dim) if topic_dim else None
        self.dropout=nn.Dropout(dropout)
        self.lstm=nn.LSTM(embedding_dim+topic_dim,hidden_dim,num_layers,batch_first=True,dropout=dropout if num_layers>1 else 0.)
        self.output=nn.Linear(hidden_dim,vocab_size)
        for name,p in self.lstm.named_parameters():
            if "weight_ih" in name:
                for g in p.chunk(4,0):nn.init.xavier_uniform_(g)
            elif "weight_hh" in name:
                for g in p.chunk(4,0):nn.init.orthogonal_(g)
            elif "bias" in name:
                nn.init.zeros_(p)
                if "bias_ih" in name:
                    with torch.no_grad():p[hidden_dim:2*hidden_dim].fill_(1)
    def forward(self,x,topic,hidden=None):
        e=self.embedding(x)
        if self.topic_embedding is not None:
            c=self.topic_embedding(topic).unsqueeze(1).expand(-1,x.shape[1],-1)
            e=torch.cat((e,c),dim=-1)
        y,state=self.lstm(self.dropout(e),hidden)
        return self.output(self.dropout(y)),state

def build_model(vocab_size,n_topics,cfg,conditional=True):
    return PoetryLSTM(vocab_size,n_topics,cfg["embedding_dim"],cfg["topic_dim"] if conditional else 0,cfg["hidden_dim"],cfg["num_layers"],cfg["dropout"])
