import torch
import torch.nn as nn
import torch.nn.functional as F

import dgl

"""
    Graph Transformer for PATTERN, CLUSTER
    
"""
from layers.graph_transformer_layer import GraphTransformerLayer
from layers.mlp_readout_layer import MLPReadout


class GraphTransformerNet(nn.Module):

    def __init__(self, net_params):
        super().__init__()

        in_dim_node = net_params['in_dim'] # node_dim (feat is an integer)
        hidden_dim = net_params['hidden_dim']
        out_dim = net_params['out_dim']
        n_classes = net_params['n_classes']
        num_heads = net_params['n_heads']
        in_feat_dropout = net_params['in_feat_dropout']
        dropout = net_params['dropout']
        n_layers = net_params['L']

        self.readout = net_params['readout']
        self.layer_norm = net_params['layer_norm']
        self.batch_norm = net_params['batch_norm']
        self.residual = net_params['residual']
        self.dropout = dropout
        self.n_layers = n_layers
        self.n_classes = n_classes
        self.device = net_params['device']
        self.lap_pos_enc = net_params['lap_pos_enc']
        self.wl_pos_enc = net_params['wl_pos_enc']
        self.pos_enc_dim = net_params['pos_enc_dim']
        self.c = net_params['c']
        self.act = net_params['act']
        self.pe_layers = net_params['pe_layers']
        self.manifold = net_params['manifold']
        self.model = net_params['model']

        # Layer-wise injection (lwi): the PE (LapPE / RWPE) is first transformed to the
        # hidden dimension, P = embedding_p(pos_enc). It is NOT added to the input node
        # features; instead P is added directly to Q, K and V (after their learnable
        # projections) in every self-attention layer:
        #     h^0 = emb(x),   Q^l = W_Q h^{l-1} + P,  K^l = W_K h^{l-1} + P,  V^l = W_V h^{l-1} + P
        self.lwi = bool(net_params.get('lwi', False))
        if self.lwi:
            assert hidden_dim == out_dim, \
                "lwi=True needs hidden_dim == out_dim (got {}, {})".format(hidden_dim, out_dim)

        # Layer-output PE injection (pe_out): the projected PE P = embedding_p(pos_enc) is added to
        # the input node features and, layer-normalized, to the output of every Transformer layer
        # except the last one (the last layer's output goes to the readout unchanged):
        #     h^0 = emb(x) + P,   h^l = GTLayer_l(h^{l-1}) + LN(P)  for l < L,   h^L = GTLayer_L(h^{L-1})
        # LN(P) puts the PE on the same scale as the (BN/LN-normalized) layer outputs.
        self.pe_out = bool(net_params.get('pe_out', False))
        if self.pe_out:
            assert hidden_dim == out_dim, \
                "pe_out=True needs hidden_dim == out_dim (got {}, {})".format(hidden_dim, out_dim)
            assert not self.lwi, "pe_out and lwi are alternative PE injections: set only one"
            self.pe_out_norm = nn.LayerNorm(hidden_dim)
        max_wl_role_index = 100 

        # Effective-resistance attention bias: subtract R(i, j) from the attention logits.
        # Only for the Graph Transformer with Laplacian PE.
        self.er = bool(net_params.get('er', False))
        self.use_er = self.er and bool(self.lap_pos_enc)
        if self.er and not self.use_er:
            print("[!] er=True ignored: the ER bias is only used with LapPE (lap_pos_enc=True)")

        
        if self.lap_pos_enc:
            pos_enc_dim = net_params['pos_enc_dim']
            self.embedding_lap_pos_enc = nn.Linear(pos_enc_dim, hidden_dim)
        if self.wl_pos_enc:
            self.embedding_wl_pos_enc = nn.Embedding(max_wl_role_index, hidden_dim)    
        
        self.embedding_h = nn.Embedding(in_dim_node, hidden_dim) # node feat is an integer
        self.embedding_p = nn.Linear(self.pos_enc_dim, hidden_dim)

        # self.embedding_e = nn.Linear(1, hidden_dim)
        
        self.in_feat_dropout = nn.Dropout(in_feat_dropout)
        
        self.layers = nn.ModuleList([GraphTransformerLayer(hidden_dim, hidden_dim, num_heads,
                                              dropout, self.layer_norm, self.batch_norm, self.residual) for _ in range(n_layers-1)])
        self.layers.append(GraphTransformerLayer(hidden_dim, out_dim, num_heads, dropout, self.layer_norm, self.batch_norm,  self.residual))
        self.MLP_layer = MLPReadout(out_dim, n_classes)


    def forward(self, g, h, e, pos_enc, return_attn=False):

        # input embedding
        h = self.embedding_h(h)
        h = self.in_feat_dropout(h)
        # e = self.embedding_e(e) 
        
        # addition of positional encodings to the node features
        pos_enc = self.embedding_p(pos_enc)
        # input-level PE only when lwi is off; with lwi the PE goes into Q, K, V of every layer
        if not self.lwi:
            h = h + pos_enc

        # pairwise effective resistance of every (src, dst) edge, stored by
        # data/SBMs.py: compute_effective_resistance / make_full_graph
        er = None
        if self.use_er:
            if 'ER' not in g.edata:
                raise KeyError("er=True but g.edata['ER'] is missing: compute ER with "
                               "dataset._add_effective_resistance() before _make_full_graph()")
            er = g.edata['ER']

        # GraphTransformer Layers
        attn_per_layer = []   # list of [E, n_heads] normalized attention, one per layer
        if self.pe_out:
            pos_enc_out = self.pe_out_norm(pos_enc)   # normalized PE for the hidden layers
        for i, conv in enumerate(self.layers):
            h, attn_scores = conv(g, h, pos_enc, lwi=self.lwi, er=er)
            if self.pe_out and i < len(self.layers) - 1:   # not after the last layer (before readout)
                h = h + pos_enc_out
            attn_per_layer.append(attn_scores)
            
        # output
        h_out = self.MLP_layer(h)

        if return_attn:
            return h_out, attn_per_layer
        return h_out
    
    
    def loss(self, pred, label):

        # calculating label weights for weighted loss computation
        V = label.size(0)
        label_count = torch.bincount(label)
        label_count = label_count[label_count.nonzero()].squeeze()
        cluster_sizes = torch.zeros(self.n_classes).long().to(self.device)
        cluster_sizes[torch.unique(label)] = label_count
        weight = (V - cluster_sizes).float() / V
        weight *= (cluster_sizes>0).float()
        
        # weighted cross-entropy for unbalanced classes
        criterion = nn.CrossEntropyLoss(weight=weight)
        loss = criterion(pred, label)

        return loss
