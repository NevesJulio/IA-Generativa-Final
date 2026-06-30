import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================================================================
# Definindo a classe do VQ-VAE-EMA
# ================================================================================================================

class VectorQuantizerEMA(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, beta=0.25, decay=0.99, eps=1e-5):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.beta, self.decay, self.eps = beta, decay, eps
        embed = torch.randn(num_embeddings, embedding_dim)
        self.register_buffer("embedding", embed)
        self.register_buffer("cluster_size", torch.zeros(num_embeddings))
        self.register_buffer("ema_w", embed.clone())

    def forward(self, z):  
            B, C, L = z.shape
            
            # Converte para float32
            z_f = z.permute(0, 2, 1).reshape(-1, C).float()
            
            d = (z_f.pow(2).sum(1, keepdim=True)
                - 2 * z_f @ self.embedding.t()
                + self.embedding.pow(2).sum(1))
            idx = d.argmin(1)
            onehot = F.one_hot(idx, self.num_embeddings).type(z_f.dtype)
            zq = (onehot @ self.embedding).view(B, L, C).permute(0, 2, 1)

            if self.training:
                # ========================================================
                # O CORTE DO VAZAMENTO: Tira o gradiente de tudo aqui dentro
                # ========================================================
                with torch.no_grad():
                    z_detached = z_f.detach() # Solta o tensor do grafo
                    
                    n = onehot.sum(0)
                    self.cluster_size.mul_(self.decay).add_(n, alpha=1 - self.decay)
                    
                    dw = onehot.t() @ z_detached # Usa a versão detachada!
                    self.ema_w.mul_(self.decay).add_(dw, alpha=1 - self.decay)
                    
                    total = self.cluster_size.sum()
                    cluster = (self.cluster_size + self.eps) / (total + self.num_embeddings * self.eps) * total
                    self.embedding.copy_(self.ema_w / cluster.unsqueeze(1))
                    
                    dead = self.cluster_size < 1.0
                    if dead.any():
                        pick = z_detached[torch.randint(0, z_detached.size(0), (int(dead.sum()),), device=z_detached.device)]
                        self.embedding[dead] = pick
                        self.ema_w[dead] = pick
                        self.cluster_size[dead] = 1.0

            # Devolve o zq para o tipo original (float16) antes de sair
            zq = zq.to(z.dtype)
            
            loss = self.beta * F.mse_loss(zq.detach(), z)  
            zq = z + (zq - z).detach()                      
            return zq, loss, idx.view(B, L)
    




# ================================================================================================================
# Definição de classes das camadas do modelo
# ================================================================================================================

class Encoder1D(nn.Module):
    def __init__(self, in_ch=1, hidden=64, emb=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, hidden, 4, 2, 1), nn.ReLU(),   # WIN -> WIN/2
            nn.Conv1d(hidden, hidden, 4, 2, 1), nn.ReLU(),  # WIN/2 -> WIN/4
            nn.Conv1d(hidden, emb, 3, 1, 1),
        )
    def forward(self, x): return self.net(x)

class Decoder1D(nn.Module):
    def __init__(self, emb=32, hidden=64, out_ch=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(emb, hidden, 3, 1, 1), nn.ReLU(),
            nn.ConvTranspose1d(hidden, hidden, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose1d(hidden, out_ch, 4, 2, 1),
        )
    def forward(self, z): return self.net(z)

class VQVAE1D(nn.Module):
    def __init__(self, in_ch=1, hidden=64, emb=32, num_emb=256, beta=0.25):
        super().__init__()
        self.encoder = Encoder1D(in_ch, hidden, emb)
        self.quantizer = VectorQuantizerEMA(num_emb, emb, beta)
        self.decoder = Decoder1D(emb, hidden, in_ch)
    def forward(self, x):
        z = self.encoder(x)
        zq, vq_loss, idx = self.quantizer(z)
        xr = self.decoder(zq)
        recon = F.mse_loss(xr, x)
        return {"recon_x": xr, "loss": recon + vq_loss, "recon_loss": recon, "vq_loss": vq_loss, "idx": idx}
    




# ================================================================================================================
# Loop de treinamento do modelo
# ================================================================================================================

def run_vqvae_epoch(model, dl, opt=None):
    train = opt is not None
    model.train(train)
    tot = {"loss": 0, "recon_loss": 0, "vq_loss": 0}
    
    for x, _ in dl:
        x = x.to(device)
        
        # O autocast corta o uso de memória pela metade
        with torch.amp.autocast('cuda'):
            out = model(x)
            
        if train:
            opt.zero_grad()
            # Usa o scaler para aplicar o backward e o step
            scaler.scale(out["loss"]).backward()
            scaler.step(opt)
            scaler.update()
            
        for k in tot: tot[k] += out[k].item()
            
    return {k: v / len(dl) for k, v in tot.items()}


# ================================================================================================================
# Bert para classificação do modelo com VQ-VAE EMA
# ================================================================================================================


class ECGTransformerClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes, tokens_per_lead, d_model=128, nhead=4, layers=3):
        super().__init__()
        
        self.tokens_per_lead = tokens_per_lead # Ex: 8 janelas * 64 tokens = 512
        self.d_model = d_model
        
        # 1. Converte o token discreto para um vetor contínuo
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # 2. Posição na sequência
        self.pos_emb = nn.Parameter(torch.randn(1, tokens_per_lead, d_model) * 0.02)
        
        # 3. Identificador de qual derivação é essa (0 a 11)
        self.lead_emb = nn.Embedding(12, d_model)
        
        # 4. O Coração do BERT
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        
        # 5. Classificador final
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, x):
        # x shape: [Batch, 12, tokens_per_lead]
        B = x.size(0)
        
        # Cria índices das 12 derivações para o Lead Embedding
        lead_idx = torch.arange(12, device=x.device).unsqueeze(0).unsqueeze(-1).expand(B, 12, self.tokens_per_lead)
        
        # Junta o Embedding da palavra + Posição + Derivação
        h = self.embedding(x) + self.pos_emb + self.lead_emb(lead_idx)
        
        # Achata para passar no Transformer de forma eficiente: [B*12, tokens_per_lead, d_model]
        h = h.view(B * 12, self.tokens_per_lead, self.d_model)
        
        # Passa pelo Transformer
        h = self.transformer(h)
        
        # Média dos tokens (Mean Pooling da sequência): [B*12, d_model]
        h = h.mean(dim=1)
        
        # Desachata de volta para [B, 12, d_model]
        h = h.view(B, 12, self.d_model)
        
        # Média das 12 derivações: [B, d_model]
        h = h.mean(dim=1)
        
        # Retorna os logits brutos (sem sigmoid, a loss cuida disso)
        logits = self.classifier(h)
        return logits
    



# ================================================================================================================
# Loop de treinamento do calssifier
# ================================================================================================================


def train_classifier_epoch(model, dl, optimizer=None):
    is_train = optimizer is not None
    model.train(is_train)
    
    total_loss = 0
    
    # O PyTorch lida com BCE, nós usamos Sigmoid > 0.5 para ver se acertou na tela
    total_hits = 0 
    total_elements = 0
    
    for x, y in dl:
        x, y = x.to(device), y.to(device)
        B = x.size(0)
        
        # 1. Extração dos tokens pelo VQ-VAE (on the fly)
        with torch.no_grad():
            tokens, labels = augment_latent_batch(
                vqvae,
                x,
                y,
                fatores=fatores,
                augment=is_train,
                sigma=0.03,
            )
            
        # 2. Forward no Classificador
        logits = model(tokens)
        loss = criterion(logits, labels)
        
        # 3. Backward
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
        total_loss += loss.item()
        
        # 4. Cálculo simples de "Acurácia por elemento" (Threshold 0.5)
        preds = torch.sigmoid(logits) > 0.5
        total_hits += (preds == labels).sum().item()
        total_elements += labels.numel()
        
    return total_loss / len(dl), total_hits / total_elements




#----------------------------------------------------------------------------------------------------------------------------------------------------------
#Data augmentation por perturbação do espaço latente produzindo ECGs sintéticos.
#----------------------------------------------------------------------------------------------------------------------------------------------------------


def augment_latent_batch(vqvae, x, y, fatores, augment=True, sigma=0.03):
    """
    x: [B, 12, 8, 256]
    y: [B, num_classes]

    Retorna:
        tokens : [B_novo, 12, TOKENS_PER_LEAD]
        labels : [B_novo, num_classes]
    """

    B = x.size(0)


    # Encoder
    x_flat = x.view(-1, 1, 256)
    z = vqvae.encoder(x_flat)

    C = z.shape[1]
    L = z.shape[2]

    # [B, 96, C, L]
    z = z.view(B, 12 * TOKENS_PER_LEAD, C, L)

    if augment:

        lista_z = [z]
        lista_y = [y]

        for i in range(B):

            classes_pos = torch.where(y[i] == 1)[0]

            if len(classes_pos) == 0:
                continue

            fator = fatores[classes_pos].max().item()

            for _ in range(fator - 1):
                sigma = torch.empty(1).uniform_(0.02, 0.08).item()
                ruido = sigma * torch.randn_like(z[i:i+1])
                lista_z.append(z[i:i+1] + ruido)
                lista_y.append(y[i:i+1])

        z = torch.cat(lista_z, dim=0)
        y = torch.cat(lista_y, dim=0)

    B_final = z.size(0)

    # Volta para o formato esperado pelo quantizer
    z = z.view(-1, C, L)

    _, _, idx = vqvae.quantizer(z)

    tokens = idx.view(B_final, 12, TOKENS_PER_LEAD)

    return tokens, y