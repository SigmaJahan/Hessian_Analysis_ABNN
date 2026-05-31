import torch
import torch.nn as nn
import torch.nn.functional as F

class HAN(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_classes):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Word Level
        self.word_gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.word_attention = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.word_context = nn.Parameter(torch.randn(hidden_dim * 2))
        
        # Sentence Level
        self.sentence_gru = nn.GRU(hidden_dim * 2, hidden_dim, batch_first=True, bidirectional=True)
        self.sentence_attention = nn.Linear(hidden_dim * 2, hidden_dim * 2)
        self.sentence_context = nn.Parameter(torch.randn(hidden_dim * 2))
        
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        # x shape: (batch_size, num_sentences, num_words)
        batch_size, num_sentences, num_words = x.shape
        x = x.view(batch_size * num_sentences, num_words)
        
        embedded = self.embedding(x)
        word_out, _ = self.word_gru(embedded)
        
        # Word Attention
        u_iw = torch.tanh(self.word_attention(word_out))
        alpha_iw = F.softmax(torch.matmul(u_iw, self.word_context), dim=1)
        s_i = torch.sum(word_out * alpha_iw.unsqueeze(-1), dim=1)
        
        s_i = s_i.view(batch_size, num_sentences, -1)
        sent_out, _ = self.sentence_gru(s_i)
        
        # Sentence Attention
        u_is = torch.tanh(self.sentence_attention(sent_out))
        alpha_is = F.softmax(torch.matmul(u_is, self.sentence_context), dim=1)
        v = torch.sum(sent_out * alpha_is.unsqueeze(-1), dim=1)
        
        return self.classifier(v)
