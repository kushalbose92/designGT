import torch
import torch.nn as nn
import torch.nn.functional as F

import dgl

"""
    Graph Transformer for PASCALVOC, COCO
"""
from layers.graph_transformer_edge_layer import GraphTransformerLayer
from layers.mlp_readout_layer import MLPReadout

from hyp_pos_enc import PositionalEncoding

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

        # [disabled] Layer-wise injection (lwi): instead of adding the projected PE (LapPE / RWPE)
        # to the input node features once, add it to Q and K (after their learnable
        # projections) in every Transformer layer.
        # self.lwi = bool(net_params.get('lwi', False))
        # if self.lwi:
        #     assert hidden_dim == out_dim, \
        #         "lwi=True needs hidden_dim == out_dim (got {}, {})".format(hidden_dim, out_dim)
        
        if self.lap_pos_enc:
            pos_enc_dim = net_params['pos_enc_dim']
            self.embedding_lap_pos_enc = nn.Linear(pos_enc_dim, hidden_dim)

        self.pos_enc_model = PositionalEncoding(self.c, self.act, self.pe_layers, self.manifold, self.model, hidden_dim, dropout, self.device)
        self.pos_enc_model.to(self.device)    
        
        self.embedding_h = nn.Linear(in_dim_node, hidden_dim) # node feat is an integer
        self.embedding_p = nn.Linear(self.pos_enc_dim, hidden_dim)

        self.embedding_e = nn.Linear(2, hidden_dim)
        
        self.in_feat_dropout = nn.Dropout(in_feat_dropout)
        
        self.layers = nn.ModuleList([GraphTransformerLayer(hidden_dim, hidden_dim, num_heads,
                                              dropout, self.layer_norm, self.batch_norm, self.residual) for _ in range(n_layers-1)])
        self.layers.append(GraphTransformerLayer(hidden_dim, out_dim, num_heads, dropout, self.layer_norm, self.batch_norm,  self.residual))
        self.MLP_layer = MLPReadout(out_dim, n_classes)


    def forward(self, g, h, e, pos_enc):

        # input embedding
        h = self.embedding_h(h)
        h = self.in_feat_dropout(h)
        e = self.embedding_e(e) 

        # h = self.add_hyp_pe(g, h, self.pos_enc_model, pos_enc, self.c)
        p = self.embedding_p(pos_enc)
        h = h + p   # input-level PE: add the projected PE to the node features
        # [disabled] lwi: input-level addition was skipped and the PE was added to Q, K in every layer
        # if not self.lwi:
        #     h = h + p

        # GraphTransformer Layers
        for conv in self.layers:
            # h, e, _ = conv(g, h, e, p, lwi=self.lwi)  # layer also returns attention scores   # [disabled] lwi
            h, e, _ = conv(g, h, e, p)  # layer also returns attention scores
            
        # output
        h_out = self.MLP_layer(h)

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
        # criterion = nn.CrossEntropyLoss()
        loss = criterion(pred, label)

        return loss

    def hyp_positional_encodings(self, g, pe_init, pos_enc_model):

        pos_feat = self.embedding_p(pe_init)
        # adj = g.adj().to(self.device)
        adj = g.adj_external().to(self.device)
        hyp_pos_feat = pos_enc_model.encode(pos_feat, adj)

        if self.pe_layers == 1 and self.manifold == 'Hyperboloid':
            hyp_pos_feat = hyp_pos_feat[:, 1:]

        g.ndata['pos_enc'] = hyp_pos_feat

        return g.ndata['pos_enc']

    # HyPE-GTv1
    def add_hyp_pe(self, g, h, pos_enc_model, pos_enc, c):

        # generation of hyperbolic positional encodings
        p = self.hyp_positional_encodings(g, pos_enc, pos_enc_model)  

        # map h to hyperbolic space
        h_hyp = pos_enc_model.map_euc_feat_to_hyp(h)

        # add with PE
        h_hyp = pos_enc_model.mobius_add_with_pe(h_hyp, p, c)

        # revert back h to euclidean space
        h = pos_enc_model.map_hyp_feat_to_euc(h_hyp)

        return h
 











        
