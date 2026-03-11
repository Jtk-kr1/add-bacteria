"""
Updated on 2026-01-13
High-Performance Spectral Transformer Backbone (Standard Capacity)
Designed to reproduce and surpass CNN accuracy.
"""
import torch
import torch.nn as nn
import numpy as np
import math
import torch.nn.init as init

# -----------------------------------------------------------------------------
# 1. Positional Encoding
# -----------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        # GPU 메모리 효율을 위해 register_buffer 사용
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [Batch, Seq_len, D_model]
        # 입력 시퀀스 길이에 맞춰 위치 인코딩을 잘라서 더함
        x = x + self.pe[:, :x.size(1), :]
        return x

# -----------------------------------------------------------------------------
# 2. Spectral Transformer 
# -----------------------------------------------------------------------------
class SpectralTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=128, nhead=8, num_layers=6, dropout=0.1):
        super(SpectralTransformer, self).__init__()
        
        # [Input Projection] 1D 스펙트럼 -> 고차원 특징 공간 
        self.input_projection = nn.Conv1d(input_dim, d_model, kernel_size=7, padding=3)
        
        # [Pre-pooling] 트랜스포머 이전에 차원 압축하여 Attention 집중도 향상
        self.pre_pool = nn.MaxPool1d(kernel_size=2, stride=2)
        
        self.pos_encoder = PositionalEncoding(d_model)
        
        # [Transformer Encoder Options]
        # - num_layers=6: BERT-Base 절반 수준의 깊이
        # - nhead=8
        # - dim_feedforward: d_model * 4 (표준 설정)
        # - norm_first=True
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, 
                                                   nhead=nhead, 
                                                   dim_feedforward=d_model * 4, 
                                                   dropout=dropout, 
                                                   batch_first=True,
                                                   norm_first=True)
                                                   
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        # x Input: [Batch, 1, Wavenumber]
        
        # 1. Embedding
        x = self.input_projection(x)      # [Batch, 128, W]
        
        # 2. Reshape for Transformer
        x = x.permute(0, 2, 1)            # [Batch, W, 128]
        
        # 3. Add Positional Info
        x = self.pos_encoder(x)
        
        # 4. Self-Attention (Deep Layers)
        x = self.transformer_encoder(x)   # [Batch, W, 128]
        
        # 5. Reshape back
        x = x.permute(0, 2, 1)            # [Batch, 128, W]
        
        return x

# -----------------------------------------------------------------------------
# 3. Siamese Network Wrapper
# -----------------------------------------------------------------------------
class Siamese(nn.Module):
    def __init__(self, wavenumber, aggregate, stem_kernel=21,
                 depth=128, stem_max_dim=64, dropout=False,
                 within_dropout=False, separable_act=False):
        super(Siamese, self).__init__()
        self.aggregate = aggregate
        self.wavenumber = wavenumber
        self.depth = depth
        self.dropout = dropout
        
        # 파동 차원 계산 (기존 로직 유지)
        wave_dimension_dim = self.wavenumber // 2
        
        import torch.nn.functional as F
        self.F = F
        
        if self.aggregate != "wave_channel_dot_L1":
            wave_aggregate = wave_dimension_dim
        else:
            # dot, L1, 그리고 코사인 유사도(Cosine)를 합치므로 3배
            wave_aggregate = wave_dimension_dim * 3 
        
        self.channel_aggregate = depth
        self.wave_aggregate = wave_aggregate

        # ▼ [핵심 변경] High-Performance Transformer 적용
        # depth=128 (d_model), nhead=8, num_layers=2
        self.extractor = SpectralTransformer(input_dim=1, 
                                             d_model=depth, 
                                             nhead=8, 
                                             num_layers=2, 
                                             dropout=0.4) # Dropout 대폭 상향 (일반화 성능 증가)
        
        # 파라미터 수 확인용 출력
        calc_num_param(self.extractor)

        self.feature_dim = wavenumber // 2 * self.depth
        self.aggregate_channel_dot = nn.Conv1d(self.channel_aggregate, 1, 1)
        self.aggregate_channel_L1 = nn.Conv1d(self.channel_aggregate, 1, 1)
        self.aggregate_wave = nn.Linear(self.wave_aggregate, 1)

    def forward(self, x):
        features = self.extractor(x)
        
        # --- 기존 Siamese 거리 계산 로직 (수정 없음) ---
        num_pair_sample = len(features)
        feature_original = features[:num_pair_sample // 2]
        feature_paired = features[num_pair_sample // 2:]
        feature_diff_l1 = (feature_original - feature_paired).abs()
        feature_diff_dot = feature_original * feature_paired
        
        # [신규 추가] Cosine Similarity를 채널(dim=1) 기준으로 계산하여 방향성 유사도 반영
        feature_diff_cos = self.F.cosine_similarity(feature_original, feature_paired, dim=1)
        
        if self.dropout:
            feature_diff_l1 = nn.Dropout(inplace=True)(feature_diff_l1)
            feature_diff_dot = nn.Dropout(inplace=True)(feature_diff_dot)
            feature_diff_cos = nn.Dropout(inplace=True)(feature_diff_cos)
            
        distance_wave_dot = self.aggregate_channel_dot(feature_diff_dot).squeeze(1)
        distance_wave_l1 = self.aggregate_channel_L1(feature_diff_l1).squeeze(1)
        
        # L1, Dot Product와 함께 Cosine Similarity를 Concatenate
        distance = self.aggregate_wave(torch.cat([distance_wave_l1, distance_wave_dot, feature_diff_cos], dim=1))
        return distance

    def forward_test(self, x, unuse):
        batch_size = 80
        num_sample = int(np.ceil(len(x) / batch_size))
        features = []
        with torch.no_grad():
            for i in range(num_sample):
                if i != num_sample - 1:
                    _features = self.extractor(x[i * batch_size: (i + 1) * batch_size])
                else:
                    _features = self.extractor(x[i * batch_size:])
                features.append(_features)
        features = torch.cat(features, dim=0)
        return features

    def forward_test_batch(self, x, features, num_dropout_sample=0):
        if x.shape[1] == 1:
            features_test = self.extractor(x)
        else:
            features_test = x
        distance = []
        for v in features_test:
            _feature_l1 = (v - features).abs()
            _feature_dot = v * features
            
            # [신규 추가] Cosine Similarity 추가 (테스트 배치 연산)
            _feature_cos = self.F.cosine_similarity(v.unsqueeze(0), features, dim=1)
            
            _distance_l1 = self.aggregate_channel_L1(_feature_l1).squeeze(1)
            _distance_dot = self.aggregate_channel_dot(_feature_dot).squeeze(1)
            _distance = self.aggregate_wave(torch.cat([_distance_l1, _distance_dot, _feature_cos], dim=1))
            distance.append(_distance.permute(1, 0))
        distance_prediction = torch.cat(distance)
        return distance_prediction


def calc_num_param(model):
    num_param = 0.0
    for name, p in model.named_parameters():
        _num = np.prod(p.shape)
        num_param += _num
    print("Transformer Backbone Parameters: %.2f million" % (num_param / 1e+6))

# 초기화 함수들
def normal_init(m):
    if isinstance(m, (nn.Linear, nn.Conv2d, nn.Conv1d)):
        init.normal_(m.weight, 0, 0.05)
        if m.bias is not None:
            m.bias.data.fill_(0)

def kaiming_init(m):
    if isinstance(m, (nn.Conv2d, nn.Linear, nn.Conv1d)):
        init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity="relu")